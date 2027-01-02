#pragma once
// Keeps the text of a batch only once.
//
// The preprocessor describes each file as a list of chunks, pieces of text that lie in the files or in its cache. Most
// chunks are in many files of a batch: thousands of files with the same headers have hundreds of times as much text as
// there is different text. So the files share it: all steps after this one see each piece once, and a file is a list of
// pieces.
//
// A piece has to be some whole declarations, which can have directives inside and so more than one chunk. Such a run of
// chunks is a segment. It begins where no brace is open and a declaration has just ended. The text of all different
// segments, each with a zero at its end, is what the lexer gets.
//
// A segment that is in a file twice counts as two different ones: a place in the text then has one place in the file, see
// tu_place_in_file().
//
// Included by gpu_preprocess.hpp.

struct StSources { const char* vfs; const char* tmpl; const char* hcache; const char* stage; const char* counted; };

// Where the text of a chunk is, and how much of it. A raw chunk gets a line end that isn't there.
__device__ __forceinline__ const char* st_text(const StSources& src, uint64_t stage, uint32_t len, uint32_t& there) {
    const uint32_t tag = (uint32_t)(stage >> 32), off = (uint32_t)stage;
    there = len;
    if (tag == STAGE_TAG_VFS) { there = len ? len - 1u : 0u; return src.vfs + off; }
    return tag == STAGE_TAG_TMPL ? src.tmpl : tag == STAGE_TAG_HCACHE ? src.hcache + off : tag == STAGE_TAG_COUNTED ? src.counted + off : src.stage + stage;
}

// Finds the slot of a key, which isn't 0, or takes an empty one. The table is never full.
__device__ __forceinline__ uint32_t st_slot(uint64_t* keys, uint32_t mask, uint64_t key) {
    uint32_t s = (uint32_t)st_mix(0u, key) & mask;
    while (true) {
        uint64_t k = keys[s];
        if (k == 0u) k = atomicCAS((unsigned long long*)&keys[s], 0ull, (unsigned long long)key);
        if (k == 0u || k == key) return s;
        s = (s + 1u) & mask;
    }
}

// Equal chunks: first those with the same place and length. After k_st_read() also those with the same text, since what
// macros expand to is often made anew for each file. d_same gets the first chunk with the same text, UINT32_MAX for one without text.
__global__ void k_st_enter(const PpChunk* __restrict__ d_chunks, const uint32_t* __restrict__ d_len, const uint64_t* __restrict__ d_stage, uint32_t n,
                           uint64_t* __restrict__ d_keys, uint32_t* __restrict__ d_first, uint32_t mask, uint32_t* __restrict__ d_same) {
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) {
        const uint32_t len = d_len[c];
        if (!len || (d_chunks[c].flags & CHK_TU_END)) { d_same[c] = UINT32_MAX; continue; }
        const uint64_t stage = d_stage[c];
        const uint32_t s = st_slot(d_keys, mask, (stage >> 61) << 61 | (uint64_t)len << 32 | (uint32_t)stage);
        atomicMin(&d_first[s], c);
        d_same[c] = s;
    }
}
__global__ void k_st_same(const uint32_t* __restrict__ d_first, uint32_t* __restrict__ d_same, uint32_t n, uint32_t* __restrict__ d_list, uint32_t* __restrict__ d_num) {
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) {
        if (d_same[c] == UINT32_MAX) continue;
        d_same[c] = d_first[d_same[c]];
        if (d_same[c] == c) d_list[atomicAdd(d_num, 1u)] = c;
    }
}

__global__ void k_st_enter_text(const uint32_t* __restrict__ d_list, uint32_t n, const StChunk* __restrict__ d_info, uint64_t* __restrict__ d_keys, uint32_t* __restrict__ d_first, uint32_t mask, uint32_t* __restrict__ d_slot) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const uint64_t h = d_info[d_list[i]].hash[0];
        const uint32_t s = st_slot(d_keys, mask, h ? h : 1u);
        atomicMin(&d_first[s], d_list[i]);
        d_slot[d_list[i]] = s;
    }
}
__global__ void k_st_same_text(const uint32_t* __restrict__ d_slot, const StChunk* __restrict__ d_info, const uint32_t* __restrict__ d_first, uint32_t* __restrict__ d_same, uint32_t n) {
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) {
        if (d_same[c] == UINT32_MAX) continue;
        const uint32_t first = d_first[d_slot[d_same[c]]];
        if (d_info[first].hash[1] == d_info[d_same[c]].hash[1]) d_same[c] = first; // 128 bits that are equal by chance don't happen
    }
}

// Reads each different chunk once. Lanes take the next one when they are done, since the lengths differ.
__global__ void k_st_read(StSources src, const uint32_t* __restrict__ d_len, const uint64_t* __restrict__ d_stage, const uint32_t* __restrict__ d_list, uint32_t n,
                          uint32_t* __restrict__ d_next, StChunk* __restrict__ d_info) {
    while (true) {
        const uint32_t i = atomicAdd(d_next, 1u);
        if (i >= n) return;
        const uint32_t c = d_list[i], tag = (uint32_t)(d_stage[c] >> 32);
        uint32_t end;
        const char* s = st_text(src, d_stage[c], d_len[c], end);
        StNote* const note = tag == STAGE_TAG_VFS || tag == STAGE_TAG_TMPL ? nullptr : (StNote*)(s - ST_NOTE);
        if (note && note->key == st_note_key(d_len[c])) { d_info[c] = note->info; continue; }
        const StChunk r = st_describe(s, end, d_len[c]);
        d_info[c] = r;
        if (note) { note->info = r; __threadfence(); note->key = st_note_key(d_len[c]); }
    }
}

// Lists the chunks that have something in them, file by file. d_at: how many come before each
__global__ void k_st_mark(const uint32_t* __restrict__ d_same, const StChunk* __restrict__ d_info, uint32_t n, uint32_t* __restrict__ d_mark) {
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c <= n; c += gridDim.x * blockDim.x) d_mark[c] = c < n && d_same[c] != UINT32_MAX && d_info[d_same[c]].first != STF_NONE;
}
__global__ void k_st_list(const uint32_t* __restrict__ d_same, const StChunk* __restrict__ d_info, const uint32_t* __restrict__ d_mark, const uint32_t* __restrict__ d_at, uint32_t n,
                          uint32_t* __restrict__ d_cids, int32_t* __restrict__ d_depth) {
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) {
        if (!d_mark[c]) continue;
        d_cids[d_at[c]] = c;
        d_depth[d_at[c]] = d_info[d_same[c]].depth;
    }
}

// Notes the files with functions in the old style, outside of which a declaration can end in front of any name.
__global__ void k_st_old_style(const PpChunk* __restrict__ d_chunks, const uint32_t* __restrict__ d_same, const StChunk* __restrict__ d_info, const uint32_t* __restrict__ d_cids, const int32_t* __restrict__ d_before, uint32_t n,
                               const uint32_t* __restrict__ d_tu_chunks, const uint32_t* __restrict__ d_at, uint32_t* __restrict__ d_strict) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const uint32_t tu = d_chunks[d_cids[i]].tu_id;
        if (d_info[d_same[d_cids[i]]].old_style && d_before[i] == d_before[d_at[d_tu_chunks[tu]]]) d_strict[tu] = 1u;
    }
}

// Where a segment begins. d_before: the braces that are open in front of each chunk, counted from the first chunk of all
__global__ void k_st_cut(const PpChunk* __restrict__ d_chunks, const uint32_t* __restrict__ d_same, const StChunk* __restrict__ d_info, const uint32_t* __restrict__ d_cids, const int32_t* __restrict__ d_before, uint32_t n,
                         const uint32_t* __restrict__ d_tu_chunks, const uint32_t* __restrict__ d_at, const uint32_t* __restrict__ d_strict, uint32_t* __restrict__ d_cut) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i <= n; i += gridDim.x * blockDim.x) {
        if (i == n) { d_cut[i] = 0u; continue; }
        const uint32_t tu = d_chunks[d_cids[i]].tu_id, first = d_at[d_tu_chunks[tu]];
        if (i == first) { d_cut[i] = 1u; continue; }
        const StChunk a = d_info[d_same[d_cids[i - 1u]]], b = d_info[d_same[d_cids[i]]];
        d_cut[i] = d_before[i] == d_before[first] && (a.last == ';' ? b.first >= STF_DECL || (b.first != STF_BRACE && !d_strict[tu]) : a.last == '}' && b.first >= STF_TYPE);
    }
}

// The segments of all files, one after the other: d_first gets their first chunk in d_cids, and how many there are in all
// comes from the sums d_num. Then their hashes.
__global__ void k_st_first(const uint32_t* __restrict__ d_cut, const uint32_t* __restrict__ d_num, uint32_t n, uint32_t* __restrict__ d_first) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i <= n; i += gridDim.x * blockDim.x) if (i == n || d_cut[i]) d_first[d_num[i]] = i;
}
__global__ void k_st_files(const uint32_t* __restrict__ d_tu_chunks, const uint32_t* __restrict__ d_at, const uint32_t* __restrict__ d_num, uint32_t num_tus, uint32_t* __restrict__ d_tu_segs) {
    for (uint32_t t = blockIdx.x * blockDim.x + threadIdx.x; t <= num_tus; t += gridDim.x * blockDim.x) d_tu_segs[t] = d_num[d_at[d_tu_chunks[t]]];
}
__global__ void k_st_hash(const PpChunk* __restrict__ d_chunks, const uint32_t* __restrict__ d_same, const uint32_t* __restrict__ d_cids, const uint32_t* __restrict__ d_first, uint32_t n,
                          uint64_t* __restrict__ d_hash, uint64_t* __restrict__ d_keys, uint32_t* __restrict__ d_slots, uint32_t mask) {
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) {
        uint64_t h = 0u;
        const uint32_t end = d_first[k + 1u];
        for (uint32_t i = d_first[k]; i < end; i++) h = st_mix(h, d_same[d_cids[i]] + 1ull);
        d_hash[k] = h;
        const uint64_t in_file = st_mix(h, ~(uint64_t)d_chunks[d_cids[d_first[k]]].tu_id);
        atomicMin(&d_slots[st_slot(d_keys, mask, in_file ? in_file : 1u)], k);
    }
}
// d_rep: the first segment with the same chunks. One that is in its file already stays by itself.
__global__ void k_st_unique(const PpChunk* __restrict__ d_chunks, const uint32_t* __restrict__ d_cids, const uint32_t* __restrict__ d_first, uint32_t n, const uint64_t* __restrict__ d_hash,
                            uint64_t* __restrict__ d_keys, uint32_t* __restrict__ d_slots, uint32_t mask, uint64_t* __restrict__ d_keys2, uint32_t* __restrict__ d_slots2, uint32_t* __restrict__ d_rep) {
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) {
        const uint64_t h = d_hash[k], in_file = st_mix(h, ~(uint64_t)d_chunks[d_cids[d_first[k]]].tu_id);
        if (d_slots[st_slot(d_keys, mask, in_file ? in_file : 1u)] != k) { d_rep[k] = UINT32_MAX; continue; }
        const uint32_t s = st_slot(d_keys2, mask, h ? h : 1u);
        atomicMin(&d_slots2[s], k);
        d_rep[k] = s;
    }
}
__global__ void k_st_check(const uint32_t* __restrict__ d_same, const uint32_t* __restrict__ d_cids, const uint32_t* __restrict__ d_first, uint32_t n, const uint32_t* __restrict__ d_slots2,
                           uint32_t* __restrict__ d_rep, uint32_t* __restrict__ d_mark) {
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k <= n; k += gridDim.x * blockDim.x) {
        if (k == n) { d_mark[k] = 0u; continue; }
        uint32_t rep = d_rep[k] == UINT32_MAX ? k : d_slots2[d_rep[k]];
        const uint32_t a = d_first[k], b = d_first[rep], len = d_first[k + 1u] - a;
        bool same = rep == k || d_first[rep + 1u] - b == len; // not only the same hash
        for (uint32_t i = 0u; rep != k && i < len && same; i++) same = d_same[d_cids[a + i]] == d_same[d_cids[b + i]];
        if (!same) rep = k;
        d_rep[k] = rep;
        d_mark[k] = rep == k;
    }
}

// The room of each chunk of the different segments, and 0 for all others. The last one of a segment has one more, for the zero.
__global__ void k_st_select(const uint32_t* __restrict__ d_cids, const uint32_t* __restrict__ d_first, const uint32_t* __restrict__ d_rep, const uint32_t* __restrict__ d_id, uint32_t n, const uint32_t* __restrict__ d_len,
                            uint32_t* __restrict__ d_kept, uint32_t* __restrict__ d_segs, uint32_t* __restrict__ d_seg_chunk) {
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) {
        const uint32_t rep = d_rep[k], end = d_first[k + 1u];
        d_segs[k] = d_id[rep];
        if (rep != k) continue;
        d_seg_chunk[d_id[k]] = d_cids[d_first[k]];
        for (uint32_t i = d_first[k]; i < end; i++) d_kept[d_cids[i]] = d_len[d_cids[i]] + (i + 1u == end ? 1u : 0u);
    }
}

// SharedText::d_names
__global__ void k_st_name(const uint32_t* __restrict__ d_same, const StChunk* __restrict__ d_info, const uint32_t* __restrict__ d_cids, const uint32_t* __restrict__ d_first, const uint32_t* __restrict__ d_rep,
                          const uint32_t* __restrict__ d_id, uint32_t n, uint64_t* __restrict__ d_names) {
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) {
        if (d_rep[k] != k) continue;
        uint64_t h[2] = {1u, 2u};
        for (uint32_t i = d_first[k]; i < d_first[k + 1u]; i++) for (uint32_t j = 0u; j < 2u; j++) h[j] = st_mix(h[j], d_info[d_same[d_cids[i]]].hash[j]);
        d_names[d_id[k] * 2u] = h[0]; d_names[d_id[k] * 2u + 1u] = h[1];
    }
}

__global__ void k_st_keep(const uint32_t* __restrict__ d_kept, uint32_t n, uint32_t* __restrict__ d_len) {
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) if (!d_kept[c]) d_len[c] = 0u;
}

// d_text: where each segment begins, with the end of the last one. d_at: the segment of the first byte of each part of
// ST_PART bytes. The zeros behind the segments are written here.
__global__ void k_st_places(const uint32_t* __restrict__ d_seg_chunk, const uint32_t* __restrict__ d_off, uint32_t n_segs, uint32_t size, uint32_t* __restrict__ d_text) {
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s <= n_segs; s += gridDim.x * blockDim.x) d_text[s] = s < n_segs ? d_off[d_seg_chunk[s]] : size;
}
__global__ void k_st_parts(const uint32_t* __restrict__ d_text, uint32_t n_segs, char* __restrict__ d_src, uint32_t* __restrict__ d_part) {
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < n_segs; s += gridDim.x * blockDim.x) {
        const uint32_t a = d_text[s], b = d_text[s + 1u];
        d_src[b - 1u] = '\0';
        for (uint32_t p = (a + ST_PART - 1u) / ST_PART; p * ST_PART < b; p++) d_part[p] = s;
    }
}
// d_base[file * n_segs + segment]: where the segment begins in the text that the file would have by itself
__global__ void k_st_bases(const uint32_t* __restrict__ d_tu_segs, const uint32_t* __restrict__ d_segs, const uint32_t* __restrict__ d_text, uint32_t num_tus, uint32_t n_segs, uint32_t* __restrict__ d_base) {
    for (uint32_t t = blockIdx.x; t < num_tus; t += gridDim.x) {
        // 256 lanes sum up 256 lengths at a time
        __shared__ uint32_t s_sum[256];
        const uint32_t lane = threadIdx.x, end = d_tu_segs[t + 1u];
        uint32_t before = 0u;
        for (uint32_t k0 = d_tu_segs[t]; k0 < end; k0 += 256u) {
            const uint32_t k = k0 + lane, s = k < end ? d_segs[k] : 0u, len = k < end ? d_text[s + 1u] - d_text[s] : 0u;
            uint32_t sum = len;
            #pragma unroll
            for (uint32_t d = 1u; d < 32u; d *= 2u) { const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, sum, d); if (lane % 32u >= d) sum += up; }
            if (lane % 32u == 31u) s_sum[lane / 32u] = sum;
            __syncthreads();
            uint32_t warps = 0u, all = 0u;
            for (uint32_t w = 0u; w < 8u; w++) { if (w < lane / 32u) warps += s_sum[w]; all += s_sum[w]; }
            if (k < end) d_base[(size_t)t * n_segs + s] = before + warps + sum - len;
            before += all;
            __syncthreads();
        }
    }
}

struct StBufs {
    PpDevBuf keys, first, same, list, info, mark, at, cids, depth, before, strict, cut, num, seg_first, tu_segs, hash, slots, keys2, slots2, rep, ids, segs, seg_chunk, kept, text, part, base, desc, counts, names;
    void release() { for (PpDevBuf* b : {&keys, &first, &same, &list, &info, &mark, &at, &cids, &depth, &before, &strict, &cut, &num, &seg_first, &tu_segs, &hash, &slots, &keys2, &slots2, &rep, &ids, &segs, &seg_chunk, &kept, &text, &part, &base, &desc, &counts, &names}) b->release(); }
};

template <class T>
static void st_sums(PpDevBuf& tmp, const T* in, T* out, uint32_t n) {
    size_t bytes = 0;
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, bytes, in, out, n));
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(tmp.ensure<uint8_t>(bytes + 16), bytes, in, out, n));
}
static uint32_t st_table(uint32_t n) { uint32_t cap = 1024u; while (cap < n + n / 2u) cap *= 2u; return cap; }
static uint32_t st_get(const uint32_t* d) { uint32_t v; HIP_CHECK(hipMemcpy(&v, d, sizeof(v), hipMemcpyDeviceToHost)); return v; }

// Finds the different segments of a batch. Afterwards d_len has the lengths of the chunks whose text is still needed and 0
// for all others, and d_off their places. Returns the size of all text. src: where the texts are
static uint32_t share_text(StBufs& B, PpDevBuf& tmp, const StSources& src, const PpChunk* d_chunks, uint32_t n, uint32_t* d_len, uint32_t* d_off, const uint64_t* d_stage,
                           const uint32_t* d_tu_chunks, uint32_t num_tus, SharedText& out) {
    const uint32_t cores = (uint32_t)gpu_dev_info().sm_count;
    auto groups = [&](uint32_t count) { return std::max(1u, std::min(cores * 16u, (count + 255u) / 256u)); };
    out = SharedText{};
    uint32_t* d_counts = B.counts.ensure<uint32_t>(4);
    HIP_CHECK(hipMemsetAsync(d_counts, 0, 16));
    uint32_t cap = st_table(n);
    uint64_t* d_keys = B.keys.ensure<uint64_t>(cap);
    uint32_t* d_firsts = B.first.ensure<uint32_t>(cap);
    HIP_CHECK(hipMemsetAsync(d_keys, 0, sizeof(uint64_t) * cap));
    HIP_CHECK(hipMemsetAsync(d_firsts, 0xFF, sizeof(uint32_t) * cap));
    uint32_t* d_same = B.same.ensure<uint32_t>(n + 1u);
    uint32_t* d_list = B.list.ensure<uint32_t>(n + 1u);
    StChunk* d_info = B.info.ensure<StChunk>(n + 1u);
    k_st_enter<<<groups(n), 256>>>(d_chunks, d_len, d_stage, n, d_keys, d_firsts, cap - 1u, d_same);
    k_st_same<<<groups(n), 256>>>(d_firsts, d_same, n, d_list, d_counts);
    const uint32_t different = st_get(d_counts);
    if (different) {
        k_st_read<<<std::min(cores * 16u, (different + 63u) / 64u), 64>>>(src, d_len, d_stage, d_list, different, d_counts + 1, d_info);
        HIP_CHECK(hipMemsetAsync(d_keys, 0, sizeof(uint64_t) * cap));
        HIP_CHECK(hipMemsetAsync(d_firsts, 0xFF, sizeof(uint32_t) * cap));
        uint32_t* d_slot = B.mark.ensure<uint32_t>(n + 1u); // needed only here
        k_st_enter_text<<<groups(different), 256>>>(d_list, different, d_info, d_keys, d_firsts, cap - 1u, d_slot);
        k_st_same_text<<<groups(n), 256>>>(d_slot, d_info, d_firsts, d_same, n);
    }

    uint32_t* d_mark = B.mark.ensure<uint32_t>(n + 1u);
    uint32_t* d_at = B.at.ensure<uint32_t>(n + 1u);
    k_st_mark<<<groups(n + 1u), 256>>>(d_same, d_info, n, d_mark);
    st_sums(tmp, d_mark, d_at, n + 1u);
    const uint32_t used = st_get(d_at + n);
    uint32_t* d_cids = B.cids.ensure<uint32_t>(used + 1u);
    int32_t* d_depth = B.depth.ensure<int32_t>(used + 1u);
    int32_t* d_before = B.before.ensure<int32_t>(used + 1u);
    uint32_t* d_strict = B.strict.ensure<uint32_t>(num_tus);
    HIP_CHECK(hipMemsetAsync(d_strict, 0, sizeof(uint32_t) * num_tus));
    HIP_CHECK(hipMemsetAsync(d_depth + used, 0, sizeof(int32_t)));
    if (n) k_st_list<<<groups(n), 256>>>(d_same, d_info, d_mark, d_at, n, d_cids, d_depth);
    st_sums(tmp, d_depth, d_before, used + 1u);
    uint32_t* d_cut = B.cut.ensure<uint32_t>(used + 1u);
    uint32_t* d_num = B.num.ensure<uint32_t>(used + 1u);
    if (used) k_st_old_style<<<groups(used), 256>>>(d_chunks, d_same, d_info, d_cids, d_before, used, d_tu_chunks, d_at, d_strict);
    k_st_cut<<<groups(used + 1u), 256>>>(d_chunks, d_same, d_info, d_cids, d_before, used, d_tu_chunks, d_at, d_strict, d_cut);
    st_sums(tmp, d_cut, d_num, used + 1u);
    const uint32_t uses = out.n_uses = st_get(d_num + used);
    uint32_t* d_first = B.seg_first.ensure<uint32_t>(uses + 1u);
    k_st_first<<<groups(used + 1u), 256>>>(d_cut, d_num, used, d_first);
    uint32_t* d_tu_segs = out.d_tu_segs = B.tu_segs.ensure<uint32_t>(num_tus + 1u);
    k_st_files<<<groups(num_tus + 1u), 256>>>(d_tu_chunks, d_at, d_num, num_tus, d_tu_segs);

    cap = st_table(uses);
    uint64_t* d_hash = B.hash.ensure<uint64_t>(uses + 1u);
    uint64_t* d_keys2 = B.keys2.ensure<uint64_t>(cap);
    uint32_t* d_slots = B.slots.ensure<uint32_t>(cap);
    uint32_t* d_slots2 = B.slots2.ensure<uint32_t>(cap);
    d_keys = B.keys.ensure<uint64_t>(cap);
    HIP_CHECK(hipMemsetAsync(d_keys, 0, sizeof(uint64_t) * cap));
    HIP_CHECK(hipMemsetAsync(d_keys2, 0, sizeof(uint64_t) * cap));
    HIP_CHECK(hipMemsetAsync(d_slots, 0xFF, sizeof(uint32_t) * cap));
    HIP_CHECK(hipMemsetAsync(d_slots2, 0xFF, sizeof(uint32_t) * cap));
    uint32_t* d_rep = B.rep.ensure<uint32_t>(uses + 1u);
    uint32_t* d_marks = B.mark.ensure<uint32_t>(std::max(n, uses) + 1u);
    uint32_t* d_ids = B.ids.ensure<uint32_t>(uses + 1u);
    if (uses) {
        k_st_hash<<<groups(uses), 256>>>(d_chunks, d_same, d_cids, d_first, uses, d_hash, d_keys, d_slots, cap - 1u);
        k_st_unique<<<groups(uses), 256>>>(d_chunks, d_cids, d_first, uses, d_hash, d_keys, d_slots, cap - 1u, d_keys2, d_slots2, d_rep);
    }
    k_st_check<<<groups(uses + 1u), 256>>>(d_same, d_cids, d_first, uses, d_slots2, d_rep, d_marks);
    st_sums(tmp, d_marks, d_ids, uses + 1u);
    const uint32_t segs = out.n_segs = st_get(d_ids + uses);
    uint32_t* d_kept = B.kept.ensure<uint32_t>(n + 1u);
    uint32_t* d_seg_chunk = B.seg_chunk.ensure<uint32_t>(segs + 1u);
    out.d_segs = B.segs.ensure<uint32_t>(uses + 1u);
    HIP_CHECK(hipMemsetAsync(d_kept, 0, sizeof(uint32_t) * (n + 1u)));
    if (uses) k_st_select<<<groups(uses), 256>>>(d_cids, d_first, d_rep, d_ids, uses, d_len, d_kept, out.d_segs, d_seg_chunk);
    out.d_names = B.names.ensure<uint64_t>(segs * 2u + 2u);
    if (uses) k_st_name<<<groups(uses), 256>>>(d_same, d_info, d_cids, d_first, d_rep, d_ids, uses, out.d_names);
    st_sums(tmp, d_kept, d_off, n + 1u);
    if (n) k_st_keep<<<groups(n), 256>>>(d_kept, n, d_len);
    const uint32_t size = st_get(d_off + n);
    out.d_text = B.text.ensure<uint32_t>(segs + 1u);
    k_st_places<<<groups(segs + 1u), 256>>>(d_seg_chunk, d_off, segs, size, out.d_text);
    return size;
}
// The chunk of a file that has the place `off` of the text, and the place in the chunk. The files can have the same text in
// different places. False if there is none.
struct StPlaces {
    std::vector<uint32_t> text, segs, tu_segs, first, cids, off;
    void read(const StBufs& B, const SharedText& st, const uint32_t* d_off, uint32_t n, uint32_t num_tus) {
        auto get = [](std::vector<uint32_t>& v, const void* d, size_t k) { v.resize(k); if (k) HIP_CHECK(hipMemcpy(v.data(), d, sizeof(uint32_t) * k, hipMemcpyDeviceToHost)); };
        get(text, st.d_text, st.n_segs + 1u); get(segs, st.d_segs, st.n_uses); get(tu_segs, st.d_tu_segs, num_tus + 1u);
        get(first, B.seg_first.ptr, st.n_uses + 1u); get(cids, B.cids.ptr, first.back()); get(off, d_off, n + 1u);
    }
    uint32_t segment(uint32_t at) const { return (uint32_t)(std::upper_bound(text.begin(), text.end(), at) - text.begin()) - 1u; }
    bool find(uint32_t tu, uint32_t at, uint32_t& chunk, uint32_t& in_chunk) const {
        if (segs.empty() || tu + 1u >= tu_segs.size() || at >= text.back()) return false;
        const uint32_t s = segment(at);
        const auto mine = std::find(segs.begin() + tu_segs[tu], segs.begin() + tu_segs[tu + 1u], s);
        if (mine == segs.begin() + tu_segs[tu + 1u]) return false;
        // The text was taken from the first use of the segment, whose chunks still have their places
        const uint32_t k0 = (uint32_t)(std::find(segs.begin(), segs.end(), s) - segs.begin()), k = (uint32_t)(mine - segs.begin());
        uint32_t i = first[k0];
        while (i + 1u < first[k0 + 1u] && off[cids[i + 1u]] <= at) i++;
        chunk = cids[first[k] + i - first[k0]];
        in_chunk = at - off[cids[i]];
        return true;
    }
};

// The rest, once the text is there.
static void finish_shared_text(StBufs& B, char* d_src, uint32_t size, uint32_t num_tus, SharedText& st) {
    const uint32_t cores = (uint32_t)gpu_dev_info().sm_count;
    st.d_part = B.part.ensure<uint32_t>(size / ST_PART + 2u);
    st.d_base = B.base.ensure<uint32_t>((size_t)num_tus * std::max(st.n_segs, 1u));
    st.d_desc = B.desc.ensure<TuDesc>(st.n_segs + 1u);
    if (!st.n_segs) return;
    k_st_parts<<<std::max(1u, std::min(cores * 16u, (st.n_segs + 255u) / 256u)), 256>>>(st.d_text, st.n_segs, d_src, st.d_part);
    k_st_bases<<<std::min(num_tus, cores * 8u), 256>>>(st.d_tu_segs, st.d_segs, st.d_text, num_tus, st.n_segs, st.d_base);
}
