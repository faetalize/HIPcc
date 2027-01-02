#pragma once
// Declares most names of a file with many workers at the same time, in any order.
//
// One worker that goes through the declarations in order always knows what a name means. Here, a table of all names comes
// first, each with its position in the file, and then everything is declared whose parts are known, in rounds. A correct
// program looks the same from every place, apart from names that aren't declared yet: see tu_declared_later().
//
// What isn't as simple as that stays in the list of the file, and k_decl_pass does it in order afterwards. That is
// everything that is declared more than once and could change with it, and all kinds that aren't handled here. Such a
// declaration finds all names that are done here, so for these the order must not matter:
//   - a tag or a typedef: the first one counts, others say the same again
//   - a function: the one with the body counts, or else the first; all together say what it is like
//   - a variable: the one with a value counts, or else the first that isn't extern. All others with this name have to be
//     variables that say nothing else about it
//
// The steps: k_ao_enter, k_ao_classify, k_ao_offsets, k_ao_tags, k_ao_round (several times), k_ao_rest, k_ao_finish.
// Included by backend.hip after gpu_decl_pass.hpp.

static constexpr uint32_t AO_HEADS = 16384u, AO_BLOOM_WORDS = 8192u, AO_PACKS = 63u, AO_MAX_ROUNDS = 12u;
static constexpr uint32_t AO_NONE = UINT32_MAX;

enum AoFlags : uint32_t {
    AO_TAG  = 1u, // this declares its tag first
    AO_NAME = 2u, // its other name is declared here
    AO_TRY  = 4u, // to be done in a round
    AO_DONE = 8u, // nothing is left to do for k_decl_pass
    AO_REST = 16u // to be done by k_ao_rest(): takes a whole worker
};
struct AoItem {
    uint32_t sid, tid; // its first symbol and type; until k_ao_offsets(), counted from the first of its chunk
    uint32_t job;      // function: like sid; enum: how many constants are done
    uint32_t flags;    // AoFlags, and << 8 the number of constants of an enum or the flags of all declarations of a function
};
struct AoName { uint32_t tok; int32_t next; uint32_t what; }; // two for each item: its tag, its other name. next: the one before in the same list
enum AoWhat : uint32_t { AO_KIND = 0xFFu, AO_VALUE = 0x100u, AO_SPECIAL = 0x200u }; // AoName::what: PreDeclKind; has a value or a body; has attributes that change the variable. For a function, its flags << 16
struct AoCounts { uint32_t syms, types, jobs, pad; };
struct AoPacks { uint32_t n, start; struct { uint32_t item, align; } at[AO_PACKS]; }; // the `#pragma pack`s of a file. n: AO_PACKS + 1 if there are more

struct AoRun {
    TokenStreamSoA ts;
    uint32_t n_files, n_chunks;  // a chunk is up to PRE_WINDOW declarations of one file
    PreDeclItem* items;          // of all files
    const uint32_t* base;        // of each chunk: its first item,
    uint32_t* cnts;              // how many it has,
    const uint32_t* file_of;     // and its file
    const uint32_t* file_chunks; // [n_files + 1]: the first chunk of each file
    TuEnv* envs;
    AoItem* info; AoName* names; int32_t* heads; uint32_t* bloom; AoCounts* counts; AoPacks* packs;
    FuncJob* jobs; uint32_t* num_jobs;
    DeferredFuncDecl* funcs; uint32_t* num_funcs; uint32_t max_funcs;
    DeferredStructDef* structs; uint32_t* num_structs; uint32_t max_structs;
    DeferredGlobalInit* inits; uint32_t* num_inits; uint32_t max_inits;
    uint32_t* rest;     // for k_ao_rest(): chunk << 8 | number of the item
    uint32_t* progress; // [0]: left to try, [1]: done in this round, [2]: entries in rest, [3]: the next of them
};

__device__ __forceinline__ bool ao_same_name(const TokenStreamSoA& ts, uint32_t a, uint32_t b) {
    if (__ldg(ts.d_val + a) != __ldg(ts.d_val + b)) return false;
    const uint32_t n = __ldg(ts.d_len + a);
    return n == __ldg(ts.d_len + b) && dev_streq(ts.d_src + __ldg(ts.d_off + a), n, ts.d_src + __ldg(ts.d_off + b), n);
}

// Do these declare the same, word by word?
__device__ __forceinline__ bool ao_same_tokens(const TokenStreamSoA& ts, const PreDeclItem& a, const PreDeclItem& b) {
    const uint32_t n = a.end_pos - a.start_pos;
    if (b.end_pos - b.start_pos != n || a.aux0 || b.aux0) return false; // one of a list: no
    for (uint32_t i = 0u; i < n; i++) {
        const uint8_t k = __ldg(ts.d_kind + a.start_pos + i);
        if (k != __ldg(ts.d_kind + b.start_pos + i)) return false;
        if ((k == TK_IDENT || k == TK_INT || k == TK_STR || k == TK_CHAR) && !ao_same_name(ts, a.start_pos + i, b.start_pos + i)) return false; // others have no value
    }
    return true;
}

// The keyword and name tokens of an item. AO_NONE: it has no such name
__device__ inline void ao_name_tokens(const TokenStreamSoA& ts, const PreDeclItem& it, uint32_t& tag, uint32_t& name) {
    const uint32_t kind = it.meta >> 24, sub = it.meta >> 16 & 0xFFu;
    const uint8_t* kinds = ts.d_kind;
    tag = name = AO_NONE;
    if (kind == PRE_FWD_TAG) tag = it.aux0;
    else if (kind == PRE_ENUM) { tag = it.aux0; if (it.meta >> 18 & 1u) name = it.aux1; }
    else if (kind == PRE_FUNC || kind == PRE_VAR) name = it.aux0;
    else if (kind == PRE_ADDRESSABLE) name = it.start_pos;
    else if (kind == PRE_EXTERN_TYPEOF) {
        if (!ao_same_name(ts, it.aux0, it.aux0 + 2u)) name = it.aux0 + 2u; // `extern typeof(x) x;` is about another declaration
    }
    else if (kind == PRE_STRUCT) {
        if (sub & 2u) tag = sub & 4u ? it.extra : it.aux1;
        if (sub & 4u) name = it.aux1;
    } else if (kind == PRE_TYPEDEF) {
        const uint8_t last = __ldg(kinds + it.end_pos - 1u); // never an attribute
        if (last == TK_IDENT) { name = it.end_pos - 1u; return; }
        if (last == TK_RBRACK) { // `name[...]`
            uint32_t p = it.start_pos;
            while (p < it.end_pos && __ldg(kinds + p) != TK_LBRACK) p++;
            if (__ldg(kinds + p - 1u) == TK_IDENT) name = p - 1u;
            return;
        }
        for (uint32_t p = it.start_pos; p + 2u < it.end_pos; p++) { // `(*name)(...)`
            if (__ldg(kinds + p) != TK_LPAREN || __ldg(kinds + p + 1u) != TK_STAR) continue;
            for (p += 2u; p < it.end_pos && __ldg(kinds + p) != TK_RPAREN; p++) if (__ldg(kinds + p) == TK_IDENT) { name = p; return; }
            return;
        }
        for (uint32_t p = it.start_pos + 2u; p + 1u < it.end_pos; p++) { // `type name(...)`, `type (name)(...)`
            if (__ldg(kinds + p) != TK_LPAREN) continue;
            const uint8_t before = __ldg(kinds + p - 2u);
            if (p + 3u < it.end_pos && __ldg(kinds + p + 1u) == TK_IDENT && __ldg(kinds + p + 2u) == TK_RPAREN && __ldg(kinds + p + 3u) == TK_LPAREN) name = p + 1u;
            else if (__ldg(kinds + p - 1u) == TK_IDENT && before != TK_TYPEDEF && before != TK_EXTENSION && before != TK_CONST && before != TK_VOLATILE && before != TK_STRUCT && before != TK_UNION && before != TK_ENUM) name = p - 1u;
            return;
        }
    } else if (kind == PRE_EXTERN_VAR) {
        if (it.aux0 || (it.meta & PRE_FN_POINTER)) { name = it.aux0 ? it.aux0 : it.aux1; return; }
        int depth = 0;
        for (uint32_t p = it.start_pos; p < it.end_pos; p++) { // the last name outside of brackets
            const uint8_t k = __ldg(kinds + p);
            if (k == TK_LPAREN || k == TK_LBRACK) depth++;
            else if (k == TK_RPAREN || k == TK_RBRACK) depth--;
            else if (k == TK_IDENT && depth == 0) name = p;
        }
    }
}

__device__ __forceinline__ uint32_t ao_bloom_bit(uint64_t h) { return (uint32_t)(h >> 20) % (AO_BLOOM_WORDS * 32u); }

// Calls f(lane's item, number of the item in its chunk) for all items of the chunk of this block, 32 at a time. idle(mask of the
// lanes without one) runs in between. The arrays of AoRun are indexed with base[chunk] + number.
#define AO_FOR_ITEMS(r, chunk, i, lane) \
    for (uint32_t i##_0 = 0u, i##_n = __ldg((r).cnts + chunk), i = lane; i##_0 < i##_n; i##_0 += 32u, i = i##_0 + lane)

// Puts all names into lists by their hash, and notes the names that are declared where only k_decl_pass understands it.
__global__ __launch_bounds__(32) void k_ao_enter(AoRun r) {
    const uint32_t chunk = blockIdx.x, lane = threadIdx.x;
    if (chunk >= r.n_chunks) return;
    const uint32_t g = r.file_of[chunk];
    const TokenStreamSoA& ts = r.ts;
    int32_t* heads = r.heads + (size_t)g * 2u * AO_HEADS;
    uint32_t* bloom = r.bloom + (size_t)g * AO_BLOOM_WORDS;
    AO_FOR_ITEMS(r, chunk, i, lane) {
        if (i >= i_n) continue;
        const PreDeclItem it = r.items[r.base[chunk] + i];
        const uint32_t n = r.base[chunk] + i, kind = it.meta >> 24;
        uint32_t tok[2];
        ao_name_tokens(ts, it, tok[0], tok[1]);
        for (uint32_t k = 0u; k < 2u; k++) {
            AoName& name = r.names[(size_t)n * 2u + k];
            name = {tok[k], -1, kind | (kind == PRE_VAR && it.aux1 ? AO_VALUE : 0u) | (kind == PRE_FUNC ? (it.meta & 0xFFFFu) << 16 | ((it.meta >> 16 & 0xFFu) == 2u ? AO_VALUE : 0u) : 0u)};
            if (k == 1u && (kind == PRE_VAR || kind == PRE_EXTERN_VAR)) for (uint32_t p = it.start_pos; p < (kind == PRE_VAR && it.aux1 ? it.aux1 : it.end_pos); p++) {
                if (__ldg(ts.d_kind + p) != TK_IDENT) continue;
                const uint64_t h = __ldg(ts.d_val + p);
                if (h == decl_fnv1a_cstr("used") || h == decl_fnv1a_cstr("__used__") || h == decl_fnv1a_cstr("weak") || h == decl_fnv1a_cstr("__weak__") || h == decl_fnv1a_cstr("alias") || h == decl_fnv1a_cstr("__alias__") ||
                    (kind == PRE_VAR && (h == decl_fnv1a_cstr("section") || h == decl_fnv1a_cstr("__section__") || h == decl_fnv1a_cstr("aligned") || h == decl_fnv1a_cstr("__aligned__")))) name.what |= AO_SPECIAL;
            }
            if (tok[k] != AO_NONE) name.next = atomicExch(&heads[k * AO_HEADS + (uint32_t)(__ldg(ts.d_val + tok[k]) & (AO_HEADS - 1u))], (int32_t)(n * 2u + k));
        }
        if (kind != PRE_SERIAL && kind != PRE_TOP_ASM) continue;
        // `TYPE NAME`, `TYPE NAME(...)`, `TYPE (*NAME)(...)`, but not what is in parameters, values and bodies
        int depth = 0;
        bool value = false;
        for (uint32_t p = it.start_pos; p < it.end_pos; p++) {
            const uint8_t k = __ldg(ts.d_kind + p);
            if (k == TK_LBRACE && ts.d_match && __ldg(ts.d_match + p) < it.end_pos) { p = __ldg(ts.d_match + p); value = false; continue; }
            if (k == TK_LPAREN || k == TK_LBRACK) depth++;
            else if (k == TK_RPAREN || k == TK_RBRACK) depth--;
            else if (depth == 0 && k == TK_ASSIGN) value = true;
            else if (depth == 0 && (k == TK_COMMA || k == TK_SEMI)) value = false;
            if (k != TK_IDENT || value) continue;
            const uint8_t before = p > it.start_pos ? __ldg(ts.d_kind + p - 1u) : (uint8_t)TK_EOF;
            if (depth > 1 || (depth == 1 && before != TK_STAR && before != TK_LPAREN)) continue;
            const uint32_t b = ao_bloom_bit(__ldg(ts.d_val + p));
            atomicOr(&bloom[b / 32u], 1u << (b % 32u));
        }
    }
}

// Decides what can be declared in any order, and counts what it needs.
__global__ __launch_bounds__(32) void k_ao_classify(AoRun r) {
    const uint32_t chunk = blockIdx.x, lane = threadIdx.x;
    if (chunk >= r.n_chunks) return;
    const uint32_t g = r.file_of[chunk];
    const TokenStreamSoA& ts = r.ts;
    const TuEnv& env = r.envs[g];
    const int32_t* heads = r.heads + (size_t)g * 2u * AO_HEADS;
    const uint32_t* bloom = r.bloom + (size_t)g * AO_BLOOM_WORDS;
    uint32_t total[3] = {};
    AO_FOR_ITEMS(r, chunk, i, lane) {
        uint32_t need[3] = {}, flags = 0u;
        const uint32_t n = r.base[chunk] + i;
        if (i < i_n) {
            const PreDeclItem it = r.items[r.base[chunk] + i];
            const uint32_t kind = it.meta >> 24, sub = it.meta >> 16 & 0xFFu;
            // Calls f(number, what) for each other declaration of the name k of this item. False if the file has it from a set, see gpu_decl_sets.hpp.
            auto others = [&](uint32_t k, auto&& f) {
                const uint32_t me = n * 2u + k, tok = r.names[me].tok;
                const uint64_t h = __ldg(ts.d_val + tok);
                if (tu_find_sym_ro(env, ts.d_src, k ? env.sym_hash : env.tag_hash, h, ts.d_src + __ldg(ts.d_off + tok), __ldg(ts.d_len + tok)) != -1) return false;
                for (int32_t e = heads[k * AO_HEADS + (uint32_t)(h & (AO_HEADS - 1u))]; e >= 0; e = r.names[e].next)
                    if ((uint32_t)e != me && ao_same_name(ts, r.names[e].tok, tok)) f((uint32_t)e, r.names[e].what);
                return true;
            };
            if (r.names[(size_t)n * 2u].tok != AO_NONE) {
                bool first = true;
                if (others(0u, [&](uint32_t e, uint32_t) { first &= e > n * 2u; }) && first) flags |= AO_TAG;
            }
            if (kind == PRE_FWD_TAG) flags |= AO_DONE;
            if (kind == PRE_ASSERT) { queue_assert(r.inits, r.num_inits, r.max_inits, g, it.start_pos + 1u, it.end_pos); flags |= AO_DONE; }
            const uint32_t name = r.names[(size_t)n * 2u + 1u].tok, me = n * 2u + 1u;
            if (name != AO_NONE) {
                const uint32_t b = ao_bloom_bit(__ldg(ts.d_val + name));
                const bool elsewhere = __ldg(bloom + b / 32u) >> (b % 32u) & 1u;
                bool good = false, mine = true; // can be done in any order; this is the one that counts
                if (kind == PRE_TYPEDEF) good = others(1u, [&](uint32_t e, uint32_t) { mine &= e > me; }); // any others say the same
                else if (kind == PRE_STRUCT || kind == PRE_ENUM) good = others(1u, [&](uint32_t e, uint32_t) { mine &= e > me; }) && mine;
                else if (kind == PRE_FUNC) {
                    const uint32_t own = r.names[me].what;
                    uint32_t bodies = (own & AO_VALUE) != 0u, all = own >> 16;
                    bool same = true, first = true;
                    good = !elsewhere && others(1u, [&](uint32_t e, uint32_t w) { same &= (w & AO_KIND) == PRE_FUNC; bodies += (w & AO_VALUE) != 0u; first &= e > me; all |= w >> 16; }) && same && bodies <= 1u;
                    mine = bodies ? (own & AO_VALUE) != 0u : first;
                    if (good && mine) flags |= (all & 0xFFFFu) << 8;
                }
                else if (kind == PRE_EXTERN_TYPEOF) {
                    bool same = true;
                    good = !elsewhere && others(1u, [&](uint32_t e, uint32_t w) { same &= (w & AO_KIND) == PRE_EXTERN_TYPEOF; mine &= e > me; }) && same;
                } else if (kind == PRE_VAR || kind == PRE_EXTERN_VAR) {
                    // Which one counts: rank 0 has a value, 1 isn't extern, 2 is; then the first
                    auto rank = [](uint32_t w) { return w & AO_VALUE ? 0u : (w & AO_KIND) == PRE_VAR ? 1u : 2u; };
                    uint32_t best = me, best_what = r.names[me].what, values = rank(best_what) == 0u, special = (best_what & AO_SPECIAL) != 0u, externs = kind == PRE_EXTERN_VAR;
                    bool same = true, alike = true; // alike: all say it with the same words
                    good = !elsewhere && others(1u, [&](uint32_t e, uint32_t w) {
                        alike = alike && (w & AO_KIND) == kind && ao_same_tokens(ts, it, r.items[e / 2u]);
                        same &= (w & AO_KIND) == PRE_VAR || (w & AO_KIND) == PRE_EXTERN_VAR;
                        values += rank(w) == 0u; special += (w & AO_SPECIAL) != 0u; externs += (w & AO_KIND) == PRE_EXTERN_VAR;
                        if (rank(w) < rank(best_what) || (rank(w) == rank(best_what) && e < best)) { best = e; best_what = w; }
                    }) && same && values <= 1u && special == ((best_what & AO_SPECIAL) != 0u) && (rank(best_what) < 2u || externs == 1u || alike);
                    mine = best == me;
                }
                if (!good && env.num_syms && (kind == PRE_TYPEDEF || kind == PRE_STRUCT || kind == PRE_ENUM)) { // from a set, whose own declaration can come later
                    const uint64_t h = __ldg(ts.d_val + name);
                    const uint32_t off = __ldg(ts.d_off + name), len = __ldg(ts.d_len + name);
                    int32_t s = env.sym_hash[(uint32_t)(h & (TU_SYM_HASH_CAP - 1u))];
                    while (s >= 0 && !(env.syms[s].name_hash == h && env.syms[s].name_len == len && dev_streq(tu_str_ptr(env, ts.d_src, env.syms[s].name_off), len, ts.d_src + off, len))) s = env.syms[s].next_hash;
                    if (s >= 0 && env.syms[s].kind == SYM_TYPEDEF) tu_note_place(r.envs[g], (uint32_t)s, off);
                }
                if (good && kind == PRE_ENUM) flags |= AO_NAME;
                else if (good) flags |= !mine ? AO_DONE : kind == PRE_VAR ? AO_NAME | AO_REST : AO_NAME | AO_TRY;
            }
            if (kind == PRE_STRUCT && !(sub & 4u)) flags |= AO_TRY;
            if (kind == PRE_ENUM) {
                uint32_t constants = 0u;
                int depth = 0;
                for (uint32_t p = it.start_pos + 1u, first = 1u; p < it.end_pos; p++) {
                    const uint8_t k = __ldg(ts.d_kind + p);
                    if (first && k == TK_IDENT) constants++;
                    first = depth == 0 && k == TK_COMMA;
                    depth += (k == TK_LPAREN) - (k == TK_RPAREN);
                }
                if (name == AO_NONE || (flags & AO_NAME)) flags |= AO_TRY;
                flags |= constants << 8;
                need[0] = constants;
            }
            need[0] += (flags & AO_TAG ? 1u : 0u) + (flags & AO_NAME ? 1u : 0u);
            need[1] = (flags & AO_TAG) || ((kind == PRE_STRUCT ? !(sub & 2u) : kind == PRE_ENUM && it.aux0 == AO_NONE) && (flags & AO_NAME)) ? 1u : 0u;
            need[2] = kind == PRE_FUNC && (flags & AO_NAME) && sub == 2u && it.aux1 > it.end_pos ? 1u : 0u;
        }
        uint32_t before[3];
        for (uint32_t k = 0u; k < 3u; k++) {
            uint32_t sum = need[k];
            for (uint32_t d = 1u; d < 32u; d *= 2u) { const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, sum, d); if (lane >= d) sum += up; }
            before[k] = total[k] + sum - need[k];
            total[k] += __shfl_sync(0xFFFFFFFFu, sum, 31);
        }
        if (i < i_n) r.info[n] = {before[0], before[1], before[2], flags};
    }
    if (lane == 0) r.counts[chunk] = {total[0], total[1], total[2], 0u};
}

struct AoPackState { uint8_t pack_align, pack_sp, pack_stk[8]; };

// Gives each chunk its part of the tables, and finds out where `#pragma pack` changes.
__global__ __launch_bounds__(32) void k_ao_offsets(AoRun r) {
    const uint32_t g = blockIdx.x, lane = threadIdx.x;
    if (g >= r.n_files) return;
    TuEnv& env = r.envs[g];
    AoPacks& packs = r.packs[g];
    AoPackState state{};
    if (lane == 0) {
        if (env.num_types < TID_FIRST_CUSTOM) tu_init_builtin_types(env);
        AoCounts at = {env.num_syms, env.num_types, r.num_jobs[g], 0u};
        for (uint32_t c = r.file_chunks[g]; c < r.file_chunks[g + 1u]; c++) {
            const AoCounts n = r.counts[c];
            r.counts[c] = at;
            at.syms += n.syms; at.types += n.types; at.jobs += n.jobs;
        }
        env.num_syms = at.syms; env.num_types = at.types; // past the end, the batch is compiled again with larger tables
        if (at.jobs > env.max_jobs) { env.overflow |= 1u << TBL_JOBS; at.jobs = env.max_jobs; }
        r.num_jobs[g] = at.jobs;
        env.any_order       = 1u;
        env.single_threaded = 0u;
        env.sym_hash_ro     = 0u;
        env.settled_syms    = env.settled_types = 0u;
        packs.n = 0u; packs.start = env.pack_align;
        state.pack_align = env.pack_align; state.pack_sp = env.pack_sp;
        for (int k = 0; k < 8; k++) state.pack_stk[k] = env.pack_stk[k];
    }
    __syncwarp();
    for (uint32_t c = r.file_chunks[g]; c < r.file_chunks[g + 1u]; c++) {
        const PreDeclItem* items = r.items + r.base[c];
        for (uint32_t i0 = 0u, n = __ldg(r.cnts + c); i0 < n; i0 += 32u) {
            uint32_t found = __ballot_sync(0xFFFFFFFFu, i0 + lane < n && __ldg(&items[i0 + lane].meta) >> 24 == PRE_PRAGMA);
            if (lane != 0) continue;
            for (; found; found &= found - 1u) {
                const uint32_t i = i0 + (uint32_t)__ffs((int)found) - 1u;
                TokCursor cur{&r.ts, items[i].start_pos, items[i].end_pos, nullptr};
                try_parse_pragma_pack(cur, state);
                if (packs.n >= AO_PACKS) { packs.n = AO_PACKS + 1u; continue; }
                packs.at[packs.n].item = r.base[c] + i;
                packs.at[packs.n++].align = state.pack_align;
            }
        }
    }
}

// Creates all tags, so that whatever comes next can refer to them.
__global__ __launch_bounds__(32) void k_ao_tags(AoRun r) {
    const uint32_t chunk = blockIdx.x, lane = threadIdx.x;
    if (chunk >= r.n_chunks) return;
    const uint32_t g = r.file_of[chunk];
    const TokenStreamSoA& ts = r.ts;
    TuEnv& env = r.envs[g];
    const AoCounts at = r.counts[chunk];
    AO_FOR_ITEMS(r, chunk, i, lane) {
        if (i >= i_n) continue;
        AoItem& info = r.info[r.base[chunk] + i];
        info.sid += at.syms; info.tid += at.types; info.job += at.jobs;
        const PreDeclItem it = r.items[r.base[chunk] + i];
        const uint32_t kind = it.meta >> 24, sub = it.meta >> 16 & 0xFFu;
        const bool has_type = (info.flags & AO_TAG) || ((kind == PRE_STRUCT ? !(sub & 2u) : kind == PRE_ENUM && it.aux0 == AO_NONE) && (info.flags & AO_NAME));
        if (kind == PRE_ENUM) info.job = 0u;
        if (!has_type || info.tid >= env.max_types) continue;
        const uint8_t kw = kind == PRE_FWD_TAG ? (uint8_t)it.start_pos : kind == PRE_ENUM ? (uint8_t)TK_ENUM : sub & 1u ? (uint8_t)TK_UNION : (uint8_t)TK_STRUCT;
        TypeRec t{};
        t.kind = kw == TK_ENUM ? TY_ENUM : kw == TK_UNION ? TY_UNION : TY_STRUCT;
        t.is_complete = kind == PRE_FWD_TAG && kw == TK_ENUM; // the constants of an enum decide about its type
        t.align = kw == TK_ENUM ? 4 : 1; t.size = kw == TK_ENUM ? 4 : 0;
        t.ptr_tid = UINT32_MAX;
        env.types[info.tid] = t;
        if (!(info.flags & AO_TAG) || info.sid >= env.max_syms) continue;
        const uint32_t tok = r.names[(size_t)(r.base[chunk] + i) * 2u].tok;
        SymRec s{};
        s.name_hash = __ldg(ts.d_val + tok); s.name_off = __ldg(ts.d_off + tok); s.name_len = __ldg(ts.d_len + tok);
        s.type_id = info.tid; s.kind = SYM_TAG; s.is_defined = kw == TK_ENUM;
        env.syms[info.sid] = s;
        tu_link_sym(env, env.tag_hash, info.sid);
    }
}

// `[__attribute__((packed, aligned(N)))]...` behind a struct, in [p, end). False if it has something that isn't clear here.
__device__ inline bool ao_struct_attributes(const TokenStreamSoA& ts, const TuEnv& env, uint32_t p, uint32_t end, uint16_t& flags, uint16_t& align) {
    for (; p < end; p++) {
        const uint8_t k = __ldg(ts.d_kind + p);
        if (k == TK_ALIGNAS) return false;
        if (k != TK_IDENT) continue;
        const uint64_t h = __ldg(ts.d_val + p);
        if (h == decl_fnv1a_cstr("packed") || h == decl_fnv1a_cstr("__packed__")) flags |= SF_PACKED;
        if ((h != decl_fnv1a_cstr("aligned") && h != decl_fnv1a_cstr("__aligned__")) || p + 2u >= end || __ldg(ts.d_kind + p + 1u) != TK_LPAREN) continue;
        uint32_t e = p + 2u;
        for (int depth = 1; e < end; e++) {
            const uint8_t c = __ldg(ts.d_kind + e);
            if (c == TK_LPAREN) depth++;
            else if (c == TK_RPAREN && --depth == 0) break;
        }
        int64_t v = 0;
        if (!try_eval_simple_int_expr_dev(ts, env, p + 2u, e, v)) return false;
        if (v > 0 && v <= 4096 && (uint16_t)v > align) align = (uint16_t)v;
        p = e;
    }
    return true;
}

// The range of the constants of an enum, which decides about its type.
struct AoRange {
    int64_t lowest = 0; uint64_t highest = 0u; bool negative = false;
    __device__ void add(int64_t v, bool large) { // large: above INT64_MAX
        if (v < 0 && !large) { negative = true; if (v < lowest) lowest = v; }
        else if ((uint64_t)v > highest) highest = (uint64_t)v;
    }
};
// The next constant at p: its name and the tokens [s, e) of its value; s is 0 without one. False at the end.
__device__ inline bool ao_next_constant(const TokenStreamSoA& ts, uint32_t& p, uint32_t end, uint32_t& name, uint32_t& s, uint32_t& e) {
    while (p < end && __ldg(ts.d_kind + p) != TK_IDENT) p++;
    if (p >= end) return false;
    name = p++;
    s = e = 0u;
    while (p < end && __ldg(ts.d_kind + p) == TK_ATTRIBUTE) {
        int depth = 0;
        do { p++; const uint8_t k = p < end ? __ldg(ts.d_kind + p) : (uint8_t)TK_RPAREN; depth += (k == TK_LPAREN) - (k == TK_RPAREN); } while (p < end && depth > 0);
        p++;
    }
    if (p >= end || __ldg(ts.d_kind + p) != TK_ASSIGN) return true;
    s = e = p + 1u;
    for (int depth = 0; e < end; e++) {
        const uint8_t k = __ldg(ts.d_kind + e);
        if (k == TK_COMMA && depth == 0) break;
        depth += (k == TK_LPAREN) - (k == TK_RPAREN);
    }
    p = e;
    return true;
}
__device__ inline void ao_add_constant(const TokenStreamSoA& ts, TuEnv& env, uint32_t sid, uint32_t name, int64_t value, bool large) {
    SymRec c{};
    c.name_hash = __ldg(ts.d_val + name); c.name_off = __ldg(ts.d_off + name); c.name_len = __ldg(ts.d_len + name);
    c.type_id = ConstEval::enum_const_tid(value, large); c.kind = SYM_ENUMVAL; c.val = value; c.is_defined = 1;
    env.syms[sid] = c;
    tu_link_sym(env, env.sym_hash, sid);
}
// The symbol of the first constant of an enum: its tag and its name come first.
__device__ __forceinline__ uint32_t ao_first_constant(const AoItem& info) { return info.sid + (info.flags & AO_TAG ? 1u : 0u) + (info.flags & AO_NAME ? 1u : 0u); }
__device__ inline void ao_finish_enum(const TokenStreamSoA& ts, TuEnv& env, const PreDeclItem& it, const AoItem& info, const AoRange& range) {
    uint32_t tid = info.tid;
    if (it.aux0 == AO_NONE ? !(info.flags & AO_NAME) || tid >= env.max_types : !tu_lookup_tag_tid(env, ts.d_src, __ldg(ts.d_val + it.aux0), ts.d_src + __ldg(ts.d_off + it.aux0), __ldg(ts.d_len + it.aux0), tid)) return;
    set_enum_type(env.types[tid], range.negative, range.lowest, range.highest, (it.meta >> 17 & 1u) != 0u);
    __threadfence();
    env.types[tid].is_complete = 1;
    const uint32_t sid = ao_first_constant(info) - 1u, name = it.aux1;
    if (!(info.flags & AO_NAME) || sid >= env.max_syms) return;
    SymRec s{};
    s.name_hash = __ldg(ts.d_val + name); s.name_off = __ldg(ts.d_off + name); s.name_len = __ldg(ts.d_len + name);
    s.type_id = tid; s.kind = SYM_TYPEDEF; s.is_defined = 1;
    env.syms[sid] = s;
    tu_link_sym(env, env.sym_hash, sid);
}

// Declares the constants of an enum. False if one depends on a name that isn't known, or needs more than the simple
// evaluation; it goes on from there the next time. Large enums are left to ao_large_enum().
__device__ inline bool ao_enum(const TokenStreamSoA& ts, TuEnv& env, const PreDeclItem& it, AoItem& info) {
    if (info.flags >> 8 > 64u) return false;
    const uint32_t first_sid = ao_first_constant(info);
    AoRange range;
    int64_t next = 0;
    bool large = false; // next is above INT64_MAX
    uint32_t n = 0u;
    for (uint32_t p = it.start_pos + 1u, name, s, e; ao_next_constant(ts, p, it.end_pos, name, s, e); n++, next++) {
        const uint32_t sid = first_sid + n;
        if (sid >= env.max_syms) return true; // the file is read again
        if (n < info.job) { next = env.syms[sid].val; large = next < 0 && env.syms[sid].type_id == TID_U64; }
        else {
            if (s && !try_eval_simple_int_expr_dev(ts, env, s, e, next, &large)) return false;
            ao_add_constant(ts, env, sid, name, next, large);
            info.job = n + 1u;
        }
        range.add(next, large);
    }
    ao_finish_enum(ts, env, it, info, range);
    return true;
}

struct AoGroup { // 32 constants of an enum
    uint32_t n, name[32], s[32], e[32];
    int64_t  value[32];
    bool     large[32]; // the value is above INT64_MAX
};
// The value of an expression whose names are all known. Takes a large stack.
static __device__ __noinline__ bool ao_any_value(const TokenStreamSoA& ts, TuEnv& env, uint32_t s, uint32_t e, int64_t& value, bool& large) {
    if (try_eval_simple_int_expr_dev(ts, env, s, e, value, &large)) return true;
    for (uint32_t q = s; q < e; q++) if (__ldg(ts.d_kind + q) == TK_IDENT && tu_find_sym(env, ts.d_src, env.sym_hash, __ldg(ts.d_val + q), ts.d_src + __ldg(ts.d_off + q), __ldg(ts.d_len + q)) < 0) return false;
    TokCursor c{&ts, s, e, nullptr};
    value = parse_const_expr(c, env, 1, &large);
    return true;
}
// Like ao_enum(), for any size and expression, with all lanes. Most constants of a large enum have a value of their own, so
// each lane works one out. If one needs another of the same group, the group is done in order.
__device__ inline bool ao_large_enum(const TokenStreamSoA& ts, TuEnv& env, const PreDeclItem& it, AoItem& info, AoGroup& group, uint32_t lane) {
    const uint32_t first_sid = ao_first_constant(info);
    AoRange range;
    int64_t next = 0;
    bool large = false;
    uint32_t done = 0u, p = it.start_pos + 1u;
    while (true) {
        if (lane == 0) {
            uint32_t n = 0u;
            while (n < 32u && ao_next_constant(ts, p, it.end_pos, group.name[n], group.s[n], group.e[n])) n++;
            group.n = n;
        }
        __syncwarp();
        const uint32_t n = group.n;
        if (!n) break;
        const bool has = lane < n, known = done + lane < info.job; // from the last time
        bool fine = true;
        if (has && known) {
            const SymRec& c = env.syms[first_sid + done + lane];
            group.value[lane] = c.val; group.large[lane] = c.val < 0 && c.type_id == TID_U64;
        } else if (has && group.s[lane]) fine = ao_any_value(ts, env, group.s[lane], group.e[lane], group.value[lane], group.large[lane]);
        const bool all_fine = !__ballot_sync(0xFFFFFFFFu, !fine);
        uint32_t good = 1u;
        if (lane == 0) for (uint32_t k = 0u; k < n && good; k++, next++) {
            const bool is_known = done + k < info.job;
            if (is_known || (group.s[k] && all_fine)) { next = group.value[k]; large = group.large[k]; }
            else if (group.s[k] && !ao_any_value(ts, env, group.s[k], group.e[k], next, large)) { good = 0u; break; }
            group.value[k] = next; group.large[k] = large;
            range.add(next, large);
            if (!all_fine && !is_known && first_sid + done + k < env.max_syms) { ao_add_constant(ts, env, first_sid + done + k, group.name[k], next, large); info.job = done + k + 1u; }
        }
        good = __shfl_sync(0xFFFFFFFFu, good, 0);
        if (!good) return false;
        if (all_fine && has && !known && first_sid + done + lane < env.max_syms) ao_add_constant(ts, env, first_sid + done + lane, group.name[lane], group.value[lane], group.large[lane]);
        __syncwarp();
        done += n;
        if (lane == 0 && info.job < done) info.job = done;
        __syncwarp();
    }
    if (lane == 0) ao_finish_enum(ts, env, it, info, range);
    return true;
}

// Tries everything that isn't done yet.
__global__ __launch_bounds__(32) void k_ao_round(AoRun r, uint32_t round) {
    __shared__ uint32_t s_sum;
    const uint32_t chunk = blockIdx.x, lane = threadIdx.x;
    if (chunk >= r.n_chunks) return;
    const uint32_t g = r.file_of[chunk];
    const TokenStreamSoA& ts = r.ts;
    const uint32_t tu = g, below = (1u << lane) - 1u;
    TuEnv& env = r.envs[tu];
    const AoPacks& packs = r.packs[g];
    uint32_t left = 0u, done = 0u;
    AO_FOR_ITEMS(r, chunk, i, lane) {
        AoItem* info = i < i_n ? &r.info[r.base[chunk] + i] : nullptr;
        const bool open = info && (info->flags & (AO_TRY | AO_DONE)) == AO_TRY;
        if (!__ballot_sync(0xFFFFFFFFu, open)) continue;
        PreDeclItem it{};
        if (open) it = r.items[r.base[chunk] + i];
        const uint32_t kind = it.meta >> 24, sub = it.meta >> 16 & 0xFFu;
        const uint32_t name = open ? r.names[(size_t)(r.base[chunk] + i) * 2u + 1u].tok : AO_NONE;
        const uint32_t name_sid = open ? info->sid + (info->flags & AO_TAG ? 1u : 0u) : 0u;
        bool good = false, give_up = false;
        SymRec s{}; // for the other name, if it is good
        if (open && name != AO_NONE) { s.name_hash = __ldg(ts.d_val + name); s.name_off = __ldg(ts.d_off + name); s.name_len = __ldg(ts.d_len + name); }

        // Functions: all in the first round, since their types are only read when somebody needs them
        const uint32_t funcs = __ballot_sync(0xFFFFFFFFu, open && kind == PRE_FUNC);
        if (funcs) {
            if (lane == 0) s_sum = atomicAdd(r.num_funcs, (uint32_t)__popc(funcs));
            __syncwarp();
            const uint32_t d = s_sum + (uint32_t)__popc(funcs & below);
            __syncwarp();
            if (funcs >> lane & 1u) {
                const uint16_t q = (uint16_t)it.meta;
                const uint16_t all = (uint16_t)(info->flags >> 8); // what any of its declarations says
                const bool has_body = sub == 2u && it.aux1 > it.end_pos, gnu_inline = (q & SF_EXTERN) && (q & SF_INLINE), local = (q & SF_STATIC) || gnu_inline;
                if (d >= r.max_funcs || name_sid >= env.max_syms) { if (d < r.max_funcs) r.funcs[d] = {tu, 0u, 0u, 0u, 0u, UINT32_MAX, 0, 1, 0}; good = true; s.name_len = 0u; // the batch is compiled again. Until then, the place of the function has something harmless
                    if (has_body && info->job < env.max_jobs) { FuncJob j{}; j.tu_id = tu; j.sym_id = env.max_syms - 1u; j.func_flags = 1u; r.jobs[env.job_base + info->job] = j; } }
                else {
                    s.type_id = UINT32_MAX; s.kind = SYM_FUNC; s.declared_static = all & SF_STATIC ? 1 : 0;
                    s.linkage = has_body ? (all & SF_STATIC || gnu_inline ? LINK_STATIC : LINK_GLOBAL) : all & SF_STATIC ? LINK_STATIC : LINK_EXTERN;
                    s.section = has_body ? SEC_TEXT : SEC_UNDEF; s.is_defined = has_body;
                    s.is_weak = weak_mark(all); s.marks = sym_marks(all); s.val = (int64_t)d;
                    uint32_t slot = UINT32_MAX;
                    if (has_body) {
                        const uint32_t len = it.aux1 - it.end_pos + 1u;
                        const bool is_inline = local && (q & SF_INLINE) && !(q & SF_USED);
                        if (!(q & SF_WEAK) && len == 2u && __ldg(ts.d_kind + it.end_pos) == TK_LBRACE && __ldg(ts.d_kind + it.aux1) == TK_RBRACE) s.is_inline_asm = 3;
                        if (info->job < env.max_jobs) {
                            slot = info->job;
                            FuncJob& j = r.jobs[env.job_base + slot];
                            j.tu_id = tu; j.sym_id = name_sid; j.type_id = 0;
                            j.body_start = it.end_pos; j.body_end = it.aux1; j.tok_len = len;
                            j.code_off = 0; j.code_len = 0; j.reloc_off = 0; j.reloc_count = 0; j.text_sec_off = 0; j.error_code = 0;
                            j.func_flags = (is_inline ? 1u : 0u) | (q & SF_USED ? 32u : 0u) | (local && !(q & SF_USED) ? 128u : 0u);
                        }
                    }
                    r.funcs[d] = {tu, it.start_pos, has_body ? it.end_pos : it.end_pos + 1u, has_body ? it.aux1 : UINT32_MAX, name_sid, slot, has_body ? (uint8_t)1 : (uint8_t)0, 0, q};
                    good = true;
                }
            }
        }

        // Structs: others read their members later, see DeferredStructDef
        bool is_struct = open && kind == PRE_STRUCT;
        if (__ballot_sync(0xFFFFFFFFu, is_struct)) {
            uint16_t sflags = 0, salign = 0;
            uint32_t tid = info ? info->tid : 0u, align = packs.start;
            if (is_struct) {
                if (packs.n > AO_PACKS) give_up = true;
                else for (uint32_t k = 0u; k < packs.n && packs.at[k].item < r.base[chunk] + i; k++) align = packs.at[k].align;
                if (sub & 2u) {
                    const uint32_t tag = r.names[(size_t)(r.base[chunk] + i) * 2u].tok;
                    if (!tu_lookup_tag_tid(env, ts.d_src, __ldg(ts.d_val + tag), ts.d_src + __ldg(ts.d_off + tag), __ldg(ts.d_len + tag), tid)) give_up = true;
                }
                if (!give_up && (tid >= env.max_types || env.types[tid].is_complete || env.types[tid].base != 0u)) give_up = true; // defined twice
                if (!give_up && (sub & 8u) && !ao_struct_attributes(ts, env, it.aux0 + 1u, sub & 4u ? it.aux1 : it.extra, sflags, salign)) is_struct = false; // maybe later
                for (uint32_t p = it.end_pos + 1u; (sub & 16u) && is_struct && !give_up && p < it.aux0; p++) { // names in a sizeof have to be types
                    if (struct_token_order(ts.d_kind, p, it.aux0) != 1u) continue;
                    bool tag;
                    const uint32_t t = sizeof_type_name(ts.d_kind, p, tag);
                    uint32_t unused = 0u;
                    if (t != UINT32_MAX && !tag && !tu_lookup_typedef_tid(env, ts.d_src, __ldg(ts.d_val + t), ts.d_src + __ldg(ts.d_off + t), __ldg(ts.d_len + t), unused)) is_struct = false;
                }
            }
            const uint32_t defs = __ballot_sync(0xFFFFFFFFu, is_struct && !give_up);
            if (defs) {
                if (lane == 0) s_sum = atomicAdd(r.num_structs, (uint32_t)__popc(defs));
                __syncwarp();
                const uint32_t d = s_sum + (uint32_t)__popc(defs & below);
                __syncwarp();
                if ((defs >> lane & 1u) && d < r.max_structs) {
                    const bool mine = atomicCAS(&env.types[tid].base, 0u, d + 1u) == 0u;
                    r.structs[d] = {tu, tid, it.end_pos, it.aux0, sflags, salign, sub & 1u ? (uint8_t)1 : (uint8_t)0, mine ? (uint8_t)0 : (uint8_t)1, !mine ? (uint8_t)1 : sub & 16u ? STRUCT_WAITS : (uint8_t)0, (uint8_t)align};
                    if (mine && (sub & 32u)) claim_inner_tags(ts, env, it.end_pos, it.aux0, d);
                    if (mine) { good = true; s.type_id = tid; s.kind = SYM_TYPEDEF; s.is_defined = 1; } else give_up = true;
                } else if (defs >> lane & 1u) give_up = true;
            }
        }

        if (open && kind == PRE_TYPEDEF) {
            uint32_t tid, tok;
            if (parse_fast_typedef(ts, env, it.start_pos, it.end_pos, tid, tok)) {
                if (tok != name) give_up = true;
                else { good = true; s.type_id = tid; s.kind = SYM_TYPEDEF; s.is_defined = 1; }
            }
            int64_t align = 0;
            if (good && (it.meta & PRE_ALIGNED)) {
                const TypeRec& t = env.types[tid];
                good = t.is_complete && t.size && try_eval_simple_int_expr_dev(ts, env, it.aux0, it.aux1, align) && align > 0 && align <= 4096;
                if (good) s.type_id = tu_align_type(env, tid, (uint32_t)align);
            }
        }
        if (open && kind == PRE_EXTERN_VAR) {
            uint32_t tid, tok;
            if (parse_extern_item(ts, env, it, tid, tok)) {
                if (tok != name) give_up = true;
                else { good = true; s.type_id = tid; s.kind = SYM_VAR; s.linkage = LINK_EXTERN; if (__ldg(ts.d_kind + name - 1u) == TK_STAR) s.marks = SM_PLAIN_POINTER; }
            }
        }
        if (open && kind == PRE_EXTERN_TYPEOF) {
            const uint32_t t = it.aux0;
            const int32_t of = tu_find_sym(env, ts.d_src, env.sym_hash, __ldg(ts.d_val + t), ts.d_src + __ldg(ts.d_off + t), __ldg(ts.d_len + t));
            if (of >= 0) {
                const SymRec& o = env.syms[of];
                if (o.kind == SYM_FUNC && o.type_id == UINT32_MAX) { // nobody has read its type so far: this name gets its declaration, too
                    const uint32_t d = atomicAdd(r.num_funcs, 1u);
                    if (d < r.max_funcs) {
                        DeferredFuncDecl f = r.funcs[(uint32_t)o.val];
                        f.sym_id = name_sid; f.job_slot = UINT32_MAX; f.is_def = 0; f.skip = name_sid >= env.max_syms;
                        r.funcs[d] = f;
                        good = true; s.type_id = UINT32_MAX; s.kind = SYM_FUNC; s.val = (int64_t)d;
                    } else give_up = true;
                } else if (o.kind != SYM_ENUMVAL && !o.is_tls && o.type_id < env.max_types) {
                    good = true; s.type_id = o.type_id; s.kind = env.types[o.type_id].kind == TY_FUNC ? SYM_FUNC : SYM_VAR;
                } else give_up = true;
                s.linkage = LINK_EXTERN; s.section = SEC_UNDEF;
            }
        }
        if (open && kind == PRE_ENUM) good = ao_enum(ts, env, it, *info);

        if (good && kind != PRE_ENUM && (info->flags & AO_NAME) && s.name_len && name_sid < env.max_syms) {
            env.syms[name_sid] = s;
            tu_link_sym(env, env.sym_hash, name_sid);
        }
        if (good) info->flags |= AO_DONE;
        else if (give_up) info->flags &= ~(uint32_t)AO_TRY;
        done += (uint32_t)__popc(__ballot_sync(0xFFFFFFFFu, good));
        left += (uint32_t)__popc(__ballot_sync(0xFFFFFFFFu, open && !good && !give_up));
    }
    if (lane == 0) {
        if (left) atomicAdd(&r.progress[0], left);
        if (done) atomicAdd(&r.progress[1], done);
    }
}

// Lists what is left for k_ao_rest().
__global__ __launch_bounds__(32) void k_ao_list(AoRun r) {
    const uint32_t chunk = blockIdx.x, lane = threadIdx.x;
    if (chunk >= r.n_chunks) return;
    AO_FOR_ITEMS(r, chunk, i, lane) {
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, i < i_n && ((r.info[r.base[chunk] + i].flags & (AO_REST | AO_DONE)) == AO_REST ||
                                                             ((r.info[r.base[chunk] + i].flags & (AO_TRY | AO_DONE)) == AO_TRY && r.items[r.base[chunk] + i].meta >> 24 == PRE_ENUM)));
        if (!mask) continue;
        uint32_t at = lane == 0 ? atomicAdd(&r.progress[2], (uint32_t)__popc(mask)) : 0u;
        at = __shfl_sync(0xFFFFFFFFu, at, 0);
        if (mask >> lane & 1u) r.rest[at + (uint32_t)__popc(mask & ((1u << lane) - 1u))] = chunk << 8 | i;
    }
}

// Declares the variables, and the enums that are left, one worker for each. Attributes, strings and any kind of expression
// take more than a lane.
__global__ __launch_bounds__(32) void k_ao_rest(AoRun r, uint32_t n) {
    __shared__ uint32_t s_next;
    __shared__ AoGroup s_group;
    const uint32_t lane = threadIdx.x;
    while (true) {
        if (lane == 0) s_next = atomicAdd(&r.progress[3], 1u);
        __syncwarp();
        if (s_next >= n) return;
        const uint32_t at = r.rest[s_next], chunk = at >> 8, i = at & 0xFFu, tu = r.file_of[chunk];
        const PreDeclItem it = r.items[r.base[chunk] + i];
        AoItem& info = r.info[r.base[chunk] + i];
        bool good = false;
        if (it.meta >> 24 == PRE_ENUM) good = ao_large_enum(r.ts, r.envs[tu], it, info, s_group, lane);
        else {
            const uint32_t len = it.meta & 1u ? warp_string_length(r.ts, it.aux1 + 1u, it.end_pos, lane) : it.meta & 2u ? warp_count_elements(r.ts, it.aux1 + 1u, it.end_pos - 1u, lane) : 0u;
            if (lane == 0) good = declare_var(r.ts, tu, r.envs[tu], it, len, r.inits, r.num_inits, r.max_inits, info.sid);
        }
        __syncwarp();
        if (lane == 0 && good) info.flags |= AO_DONE;
        __syncwarp();
    }
}

// Makes the unused entries harmless, and leaves only what isn't done in the lists for k_decl_pass.
__global__ __launch_bounds__(32) void k_ao_finish(AoRun r) {
    const uint32_t chunk = blockIdx.x, lane = threadIdx.x;
    if (chunk >= r.n_chunks) return;
    const uint32_t g = r.file_of[chunk];
    const TokenStreamSoA& ts = r.ts;
    TuEnv& env = r.envs[g];
    PreDeclItem* items = r.items + r.base[chunk];
    uint32_t kept = 0u;
    AO_FOR_ITEMS(r, chunk, i, lane) {
        PreDeclItem it{};
        bool keep = false;
        if (i < i_n) {
            it = items[i];
            const AoItem info = r.info[r.base[chunk] + i];
            const uint32_t kind = it.meta >> 24;
            keep = !(info.flags & AO_DONE);
            if (!keep && kind == PRE_FUNC && it.extra && (info.flags & AO_NAME)) { // the sections of a file are numbered in order
                keep = true;
                it.aux0 = info.sid; it.meta = (uint32_t)PRE_SECTION << 24;
            } else if (keep) {
                SymRec none{};
                none.kind = SYM_TAG; none.type_id = TID_I32;
                const uint32_t first = info.sid + (info.flags & AO_TAG ? 1u : 0u), n = (info.flags & AO_NAME ? 1u : 0u) + (kind == PRE_ENUM ? info.flags >> 8 : 0u);
                const uint32_t constants = ao_first_constant(info) - first;
                for (uint32_t k = 0u; k < n && first + k < env.max_syms; k++) if (kind != PRE_ENUM || k < constants || k - constants >= info.job) env.syms[first + k] = none;
                if (kind == PRE_ENUM && (info.flags & AO_TAG) && info.tid < env.max_types) env.types[info.tid].is_complete = 1;
            }
            if (kind == PRE_EXTERN_TYPEOF && ao_same_name(ts, it.aux0, it.aux0 + 2u)) { // `extern typeof(x) x;` says nothing if there is an x
                const uint32_t t = it.aux0;
                const int32_t sid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, __ldg(ts.d_val + t), ts.d_src + __ldg(ts.d_off + t), __ldg(ts.d_len + t));
                keep = sid < 0;
            }
        }
        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        __syncwarp(); // all have read theirs
        if (keep) items[kept + (uint32_t)__popc(mask & ((1u << lane) - 1u))] = it;
        kept += (uint32_t)__popc(mask);
        __syncwarp();
    }
    if (lane == 0) r.cnts[chunk] = kept;
}

// The sizes of arrays of structs, after all structs have theirs.
__global__ __launch_bounds__(64) void k_ao_size_arrays(uint32_t n_files, TuEnv* __restrict__ d_envs) {
    constexpr uint32_t PARTS = 8u;
    const uint32_t g = blockIdx.x / PARTS;
    if (g >= n_files) return;
    TuEnv& env = d_envs[g];
    for (uint32_t t = blockIdx.x % PARTS * blockDim.x + threadIdx.x; t < env.num_types && t < env.max_types; t += PARTS * blockDim.x) size_array(env, t);
}

// What the workers of the next kernel can rely on: everything that is there now.
__global__ void k_ao_settle(AoRun r, uint32_t single_threaded) {
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= r.n_files) return;
    TuEnv& env = r.envs[g];
    env.settled_syms = env.num_syms; env.settled_types = env.num_types;
    env.single_threaded = single_threaded;
}
