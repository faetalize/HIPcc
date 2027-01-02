#pragma once
// Declares what many files have in common only once: sets of declarations, kept on the GPU between batches.
//
// A set is a list of segments of text (see gpu_shared_text.hpp) that several files contain, anywhere, and the tables they lead to:
// types, members, symbols, functions. It is declared like a file of its own. A file that contains all segments of a set starts
// with a copy of its tables, and only declares the rest.
//
// A declaration means the same in a set as in a file if all names in it do. So a set must not mention a name that it doesn't
// declare itself and the file does. Such names are the open names of a set: k_set_conflicts() looks for them in everything else
// that the file declares, and a file with one can't use the set. Functions don't count, because nobody reads their types
// and bodies before the file needs them (DeferredFuncDecl), except in a typeof. What takes room in the sections of an object, like variables and
// asm, is never part of a set, and neither is what stands between `#pragma pack`s.
//
// DeclSets::choose() finds the sets for the files of a batch, and SetPlanner makes new ones. Both run on the CPU.
// Included by backend.hip after gpu_decl_any_order.hpp.
#include <algorithm>
#include <list>
#include <memory>
#include <unordered_map>
#include <vector>

struct SetPlace { uint32_t sid, off; }; // of a typedef that is declared more than once: its symbol, and a place of its name

// The tables of a set. An entry of `funcs` belongs to the symbol with its number in SymRec::val, as long as that one has no type.
struct SetTables {
    TypeRec* types; FieldRec* fields; FuncParamRec* params; SymRec* syms; int32_t* sym_hash; int32_t* tag_hash; char* synth; FuncJob* jobs; DeferredFuncDecl* funcs; SetPlace* places;
    uint32_t n_types, n_fields, n_params, n_syms, n_synth, n_jobs, n_funcs, n_places;
    // Calls f(table, entries) for each. The pointers can be null
    template <class F> void each(F&& f) {
        f(types, n_types); f(fields, n_fields); f(params, n_params); f(syms, n_syms); f(sym_hash, TU_SYM_HASH_CAP); f(tag_hash, TU_SYM_HASH_CAP); f(synth, n_synth); f(jobs, n_jobs); f(funcs, n_funcs); f(places, n_places);
    }
    // Puts the tables one after the other into memory at p, and returns how much they need.
    size_t place(char* p) {
        size_t at = 0;
        each([&](auto*& table, uint32_t n) { table = (std::remove_reference_t<decltype(table)>)(p + at); at += (sizeof(*table) * (size_t)n + 15u) / 16u * 16u; });
        return at;
    }
};

// What a name can be. A key is the hash of the name with one of these
enum SetKeyKind : uint32_t {
    SKEY_TYPE = 1, // a typedef or an enum constant
    SKEY_TAG  = 2, // the definition of a struct, union or enum
    SKEY_ANY  = 3  // anything that isn't a tag. Only what stands in a typeof asks for this
};
__host__ __device__ __forceinline__ uint64_t set_key(uint64_t name, SetKeyKind kind) {
    uint64_t h = (name ^ ((uint64_t)kind << 61)) * 0x9fb21c651e98df25ull;
    h ^= h >> 32;
    return h ? h : 1u;
}

struct SetUse { uint32_t set, funcs; }; // of a file. set: UINT32_MAX for none. funcs: where its copy of SetTables::funcs begins
struct SetOpenNames { const uint64_t* keys; uint32_t mask; }; // a hash table, 0 in empty slots

// ---------------------------------------------------------------- What the CPU needs to know about a batch

__global__ void k_seg_places(SharedText st, uint32_t* __restrict__ d_tok, uint32_t* __restrict__ d_count) {
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < st.n_segs; s += gridDim.x * blockDim.x) { d_tok[s] = st.d_desc[s].tok_start; d_count[s] = st.d_desc[s].tok_count; }
}

// Lists the `#pragma pack`s: the number of the declaration, its segment, and what it does.
enum SetPack : uint32_t { SPACK_PUSH = 1u << 8, SPACK_POP = 1u << 9, SPACK_SET = 1u << 10 }; // | the alignment, with SPACK_SET
struct SetPragma { uint32_t item, seg, what; };
__global__ void k_list_pragmas(TokenStreamSoA ts, const PreDeclItem* __restrict__ d_items, uint32_t n, SetPragma* __restrict__ d_out, uint32_t cap, uint32_t* __restrict__ d_num) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if (__ldg(&d_items[i].meta) >> 24 != PRE_PRAGMA) continue;
        // Tries it on a state with marks in it
        constexpr uint8_t OLD = 0xEEu, BELOW = 0xDDu;
        struct { uint8_t pack_align, pack_sp, pack_stk[8]; } s{};
        s.pack_align = OLD; s.pack_sp = 1u; s.pack_stk[0] = BELOW;
        TokCursor cur{&ts, d_items[i].start_pos, d_items[i].end_pos, nullptr};
        try_parse_pragma_pack(cur, s);
        const uint32_t what = (s.pack_sp > 1u ? SPACK_PUSH : s.pack_sp < 1u ? SPACK_POP : 0u) | (s.pack_align != OLD && !(s.pack_sp < 1u && s.pack_align == BELOW) ? SPACK_SET | s.pack_align : 0u);
        const uint32_t at = atomicAdd(d_num, 1u);
        if (at < cap) d_out[at] = {i, st_segment(ts.shared, __ldg(ts.d_off + d_items[i].start_pos)), what};
    }
}

struct SetItemName { uint32_t tag, name, off; }; // the tokens, and the place of the second one in the text
// Only for new sets: the names that each declaration declares (see ao_name_tokens()), and the first declaration of each segment.
__global__ void k_item_names(TokenStreamSoA ts, const PreDeclItem* __restrict__ d_items, uint32_t n, SetItemName* __restrict__ d_names) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        SetItemName x;
        ao_name_tokens(ts, d_items[i], x.tag, x.name);
        x.off = x.name == AO_NONE ? 0u : ts.d_off[x.name];
        d_names[i] = x;
    }
}
__global__ void k_seg_items(const uint32_t* __restrict__ d_seg_parts, const uint32_t* __restrict__ d_first, uint32_t n_segs, uint32_t* __restrict__ d_out) {
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s <= n_segs; s += gridDim.x * blockDim.x) d_out[s] = d_first[d_seg_parts[s]];
}

// ---------------------------------------------------------------- Using a set

// Does a file declare an open name of its set? Looks at the declarations that aren't part of the set.
__global__ void k_set_conflicts(TokenStreamSoA ts, FileItems f, const SetUse* __restrict__ d_uses, const SetOpenNames* __restrict__ d_open, uint32_t* __restrict__ d_bad) {
    for (uint32_t w = blockIdx.x; w < f.n_windows; w += gridDim.x) {
        const uint32_t file = f.file_of[w];
        if (d_uses[file].set == UINT32_MAX) continue;
        const SetOpenNames open = d_open[d_uses[file].set];
        bool bad = false;
        auto check = [&](uint32_t tok, SetKeyKind kind) {
            if (tok == AO_NONE || __ldg(ts.d_kind + tok) != TK_IDENT) return;
            const uint64_t key = set_key(__ldg(ts.d_val + tok), kind);
            for (uint32_t s = (uint32_t)key & open.mask;; s = (s + 1u) & open.mask) {
                const uint64_t k = __ldg(open.keys + s);
                if (k == 0u) return;
                if (k == key) { bad = true; return; }
            }
        };
        for (uint32_t i = threadIdx.x; i < f.cnts[w] && !bad; i += blockDim.x) {
            const PreDeclItem it = f.items[f.base[w] + i];
            const uint32_t kind = it.meta >> 24, sub = it.meta >> 16 & 0xFFu;
            if (kind == PRE_PRAGMA || kind == PRE_ASSERT || kind == PRE_TOP_ASM || kind == PRE_FWD_TAG) continue;
            if (kind == PRE_SERIAL) { // anything, outside of function bodies
                for (uint32_t p = it.start_pos; p < it.end_pos; p++) {
                    const uint8_t k = __ldg(ts.d_kind + p);
                    if (k == TK_LBRACE && p > it.start_pos && __ldg(ts.d_kind + p - 1u) == TK_RPAREN && __ldg(ts.d_match + p) < it.end_pos) { p = __ldg(ts.d_match + p); continue; }
                    if (k == TK_IDENT) { check(p, SKEY_TYPE); check(p, SKEY_TAG); check(p, SKEY_ANY); }
                }
                continue;
            }
            uint32_t tag, name;
            ao_name_tokens(ts, it, tag, name);
            check(tag, SKEY_TAG);
            check(name, SKEY_ANY);
            if (kind == PRE_TYPEDEF || kind == PRE_STRUCT || kind == PRE_ENUM) check(name, SKEY_TYPE);
            if (kind == PRE_STRUCT && (sub & 32u)) for (uint32_t p = it.end_pos + 1u; p < it.aux0; p++) {
                const uint8_t k = __ldg(ts.d_kind + p);
                if ((k == TK_STRUCT || k == TK_UNION) && __ldg(ts.d_kind + p + 2u) == TK_LBRACE) check(p + 1u, SKEY_TAG);
            }
            if (kind == PRE_ENUM) for (uint32_t p = it.start_pos + 1u, constant, s, e; ao_next_constant(ts, p, it.end_pos, constant, s, e);) { check(constant, SKEY_TYPE); check(constant, SKEY_ANY); }
        }
        if (bad) d_bad[file] = 1u;
    }
}

// The places of the segments of a set: in the batch that it was made from, and in this one.
struct SetMoves {
    const uint32_t *old_text, *old_tok, *text, *tok; uint32_t n;
    __device__ static uint32_t move(const uint32_t* from, const uint32_t* to, uint32_t n, uint32_t at) {
        if (!n || at < from[0]) return at;
        uint32_t lo = 0u, hi = n; // the last one that begins at or before `at`
        while (hi - lo > 1u) { const uint32_t mid = (lo + hi) / 2u; if (from[mid] <= at) lo = mid; else hi = mid; }
        return at - from[lo] + to[lo];
    }
    __device__ uint32_t name(uint32_t off) const { return off & 0x80000000u ? off : move(old_text, text, n, off); } // see tu_str_ptr()
    __device__ uint32_t token(uint32_t t) const { return move(old_tok, tok, n, t); }
    __device__ uint32_t end(uint32_t t) const { return t && t != UINT32_MAX ? token(t - 1u) + 1u : t; } // behind a token
};
// Copies the tables of a set with the places that its text and tokens have in this batch.
__global__ void k_set_move(SetTables from, SetTables to, SetMoves m) {
    const uint32_t me = blockIdx.x * blockDim.x + threadIdx.x, all = gridDim.x * blockDim.x;
    for (uint32_t i = me; i < from.n_types; i += all) {
        TypeRec t = from.types[i];
        if (t.kind == TY_ARRAY && t.is_vla == VLA_TOKENS) { t.members_start = m.token(t.members_start); t.members_count = m.end(t.members_count); }
        to.types[i] = t;
    }
    for (uint32_t i = me; i < from.n_fields; i += all) { FieldRec f = from.fields[i]; if (f.name_len) f.name_off = m.name(f.name_off); to.fields[i] = f; }
    for (uint32_t i = me; i < from.n_params; i += all) { FuncParamRec p = from.params[i]; if (p.name_len) p.name_off = m.name(p.name_off); to.params[i] = p; }
    for (uint32_t i = me; i < from.n_syms; i += all) {
        SymRec s = from.syms[i];
        if (s.name_len) s.name_off = m.name(s.name_off);
        if (s.asm_name_len) s.asm_name_off = m.name(s.asm_name_off);
        if (s.alias_len) s.alias_off = m.name(s.alias_off);
        if (s.body_end && s.body_end != VALUE_IN_DATA) { s.body_start = m.token(s.body_start); s.body_end = m.end(s.body_end); }
        to.syms[i] = s;
    }
    for (uint32_t i = me; i < TU_SYM_HASH_CAP; i += all) { to.sym_hash[i] = from.sym_hash[i]; to.tag_hash[i] = from.tag_hash[i]; }
    for (uint32_t i = me; i < from.n_synth; i += all) to.synth[i] = from.synth[i];
    for (uint32_t i = me; i < from.n_jobs; i += all) { FuncJob j = from.jobs[i]; j.body_start = m.token(j.body_start); j.body_end = m.token(j.body_end); to.jobs[i] = j; }
    for (uint32_t i = me; i < from.n_funcs; i += all) {
        DeferredFuncDecl f = from.funcs[i];
        f.start_pos = m.token(f.start_pos); f.end_pos = m.end(f.end_pos); if (f.body_e != UINT32_MAX) f.body_e = m.token(f.body_e);
        to.funcs[i] = f;
    }
    for (uint32_t i = me; i < from.n_places; i += all) to.places[i] = {from.places[i].sid, m.name(from.places[i].off)};
}
// Gives each file its copy.
static constexpr uint32_t SET_COPY_PARTS = 8u;
__global__ void k_set_copy(const SetTables* __restrict__ d_sets, const SetUse* __restrict__ d_uses, const TuEnv* __restrict__ d_envs, uint32_t num_tus, FuncJob* __restrict__ d_jobs, DeferredFuncDecl* __restrict__ d_funcs) {
    const uint32_t tu = blockIdx.x / SET_COPY_PARTS, me = blockIdx.x % SET_COPY_PARTS * blockDim.x + threadIdx.x, all = SET_COPY_PARTS * blockDim.x;
    if (tu >= num_tus || d_uses[tu].set == UINT32_MAX) return;
    const SetTables from = d_sets[d_uses[tu].set];
    const uint32_t first = d_uses[tu].funcs;
    const TuEnv& env = d_envs[tu];
    for (uint32_t i = me; i < from.n_types; i += all) env.types[i] = from.types[i];
    for (uint32_t i = me; i < from.n_fields; i += all) env.fields[i] = from.fields[i];
    for (uint32_t i = me; i < from.n_params; i += all) env.params[i] = from.params[i];
    for (uint32_t i = me; i < from.n_syms; i += all) {
        SymRec s = from.syms[i];
        if (s.kind == SYM_FUNC && s.type_id == UINT32_MAX) s.val += first;
        env.syms[i] = s;
    }
    for (uint32_t i = me; i < TU_SYM_HASH_CAP; i += all) { env.sym_hash[i] = from.sym_hash[i]; env.tag_hash[i] = from.tag_hash[i]; }
    for (uint32_t i = me; i < from.n_synth; i += all) env.synth_names[i] = from.synth[i];
    for (uint32_t i = me; i < from.n_jobs; i += all) { FuncJob j = from.jobs[i]; j.tu_id = tu; d_jobs[env.job_base + i] = j; }
    for (uint32_t i = me; i < from.n_funcs; i += all) { DeferredFuncDecl f = from.funcs[i]; f.tu_id = tu; d_funcs[first + i] = f; }
}
// The files don't have the same order. See tu_note_place()
__global__ void k_set_places(const SetTables* __restrict__ d_sets, const SetUse* __restrict__ d_uses, TuEnv* __restrict__ d_envs, uint32_t num_tus) {
    const uint32_t tu = blockIdx.x;
    if (tu >= num_tus || d_uses[tu].set == UINT32_MAX) return;
    const SetTables& from = d_sets[d_uses[tu].set];
    for (uint32_t i = threadIdx.x; i < from.n_places; i += blockDim.x) tu_note_place(d_envs[tu], from.places[i].sid, from.places[i].off);
}

// ---------------------------------------------------------------- The CPU's side

struct SegName { // of a segment, the same in all batches
    uint64_t a, b;
    bool operator==(const SegName& o) const { return a == o.a && b == o.b; }
    struct Hash { size_t operator()(const SegName& n) const { return (size_t)n.a; } };
};

// What the CPU knows about a batch.
struct SetBatch {
    uint32_t num_tus = 0, n_segs = 0;
    std::vector<uint32_t> tu_segs, uses, text, tok, count; // see SharedText. The place of each segment, and how many tokens it has
    std::vector<SegName> names;
    std::vector<uint32_t> flags;    // the options of each file
    std::vector<SetPragma> pragmas; // in order
    std::vector<uint8_t> packed;    // of each use: between `#pragma pack`s. Empty if there are none

    // The uses that stand between `#pragma pack`s.
    void find_packed() {
        packed.clear();
        if (pragmas.empty()) return;
        std::sort(pragmas.begin(), pragmas.end(), [](const SetPragma& a, const SetPragma& b) { return a.item < b.item; });
        std::vector<uint32_t> first(n_segs + 1u, 0u); // of each segment: its first pragma
        for (const SetPragma& p : pragmas) first[p.seg + 1u]++;
        for (uint32_t s = 0; s < n_segs; s++) first[s + 1u] += first[s];
        packed.assign(uses.size(), 0u);
        for (uint32_t t = 0; t < num_tus; t++) {
            std::vector<uint32_t> below;
            uint32_t now = 0u;
            for (uint32_t k = tu_segs[t]; k < tu_segs[t + 1u]; k++) {
                const uint32_t s = uses[k];
                if (now || first[s] != first[s + 1u]) packed[k] = 1u;
                for (uint32_t i = first[s]; i < first[s + 1u]; i++) {
                    const uint32_t what = pragmas[i].what;
                    if (what & SPACK_PUSH) below.push_back(now);
                    if (what & SPACK_POP) { now = below.empty() ? 0u : below.back(); if (!below.empty()) below.pop_back(); }
                    if (what & SPACK_SET) now = what & 0xFFu;
                }
            }
        }
    }
    bool is_packed(size_t use) const { return !packed.empty() && packed[use]; }
};

struct DeclSet {
    SetTables tables{};               // on the GPU, in one piece of memory with what follows
    char* memory = nullptr;
    size_t size = 0;
    uint32_t *d_old_text = nullptr, *d_old_tok = nullptr; // where its segments were in the batch that it was made from, in this order
    SetOpenNames open{};
    uint32_t flags = 0;               // the options it was declared with
    uint32_t data_align = 0;
    std::vector<uint32_t> segs;       // numbers in DeclSets::known, in the order of their places
    std::vector<uint64_t> bits;       // the same as a mask
    uint64_t tokens = 0, last_used = 0;
    DeclSet() = default;
    DeclSet(const DeclSet&) = delete;
    ~DeclSet() { if (memory) (void)gpu_free(memory); }
};

// How many tokens a set must have at least. Small tests need a lower number.
static uint64_t set_tokens() { const char* e = getenv("HIP_CC_SET_TOKENS"); return e ? strtoull(e, nullptr, 10) : 2000u; }

// How much of all tokens of a batch must come from sets. Copying and checking them takes time, too: the files of Linux have about half of their
// tokens in common in groups, and take 2 % longer with sets, also if these are all there.
static double set_share() { return getenv("HIP_CC_SET_TOKENS") ? 0.0 : 0.65; }

// What a set that isn't declared yet consists of: segments of the batch, in the order of one of its files.
struct SetDraft {
    std::vector<uint32_t> segs; std::vector<uint64_t> open;
    std::vector<std::pair<uint64_t, uint32_t>> typedefs; // that are declared more than once: the hash of the name, and a place in the text
    uint32_t flags; uint64_t tokens; uint32_t files; // how many it was made for
};

// Chooses the segments of new sets.
class SetPlanner {
public:
    // The tokens and declarations of all segments
    std::vector<uint8_t> kind; std::vector<uint64_t> val;
    std::vector<PreDeclItem> items; std::vector<SetItemName> item_names; std::vector<uint32_t> seg_items;
    const uint32_t most_sets = getenv("HIP_CC_MOST_SETS") ? (uint32_t)atoi(getenv("HIP_CC_MOST_SETS")) : 12u; // new ones in a batch, for files with the same options

private:
    const SetBatch& B;
    // All keys of the batch get a number
    std::unordered_map<uint64_t, uint32_t> numbers;
    std::vector<uint64_t> key_of;
    struct Seg { std::vector<uint32_t> needs, has, sized; bool plain = false; }; // keys. sized: names whose size it needs, SKEY_TYPE. plain: can be part of a set
    std::vector<Seg> segs;
    std::unordered_map<uint32_t, uint32_t> stands_for; // SKEY_TYPE of `typedef struct TAG NAME;` -> SKEY_TAG of TAG, of `typedef OTHER NAME;` -> SKEY_TYPE of OTHER
    std::vector<uint8_t> somewhere;  // is this key declared in the batch?

    uint32_t number(uint64_t name, SetKeyKind k) {
        const uint64_t key = set_key(name, k);
        const auto [it, is_new] = numbers.emplace(key, (uint32_t)key_of.size());
        if (is_new) { key_of.push_back(key); somewhere.push_back(0u); }
        return it->second;
    }
    static bool ends_type(uint8_t k) { // a name after this is what is declared, and not its type
        return k == TK_IDENT || k == TK_STAR || k == TK_RBRACE || k == TK_RESTRICT || k == TK_INT_KW || k == TK_CHAR_KW || k == TK_SHORT || k == TK_LONG || k == TK_SIGNED || k == TK_UNSIGNED || k == TK_BOOL || k == TK_FLOAT_KW ||
               k == TK_DOUBLE || k == TK_VOID || k == TK_COMPLEX || k == TK_BUILTIN_VA_LIST;
    }

    // The names that the tokens [s, e) need: everything that could be a type, a constant, or a tag whose definition matters.
    // named: what is at the outer level can have a type without a size, as in `extern struct x y;`
    void find_needs(Seg& g, uint32_t s, uint32_t e, bool named, bool in_enum) {
        struct Level { bool value, types, sized; uint8_t attribute; }; // value: an expression; types: a typeof; attribute: 1 in the first brackets of __attribute__((...)), 2 in the second
        std::vector<Level> levels{{in_enum, false, in_enum, 0u}};
        int parens = 0; // that are open in the current braces
        std::vector<int> outer;
        for (uint32_t p = s; p < e; p++) {
            const uint8_t k = kind[p], before = p > s ? kind[p - 1u] : (uint8_t)TK_SEMI, next = p + 1u < e ? kind[p + 1u] : (uint8_t)TK_SEMI;
            const Level at = levels.back();
            if (k == TK_LPAREN || k == TK_LBRACK) {
                const uint8_t attribute = before == TK_ATTRIBUTE ? 1u : at.attribute == 1u ? 2u : at.attribute ? 3u : 0u;
                const bool size = before == TK_SIZEOF || before == TK_ALIGNOF || before == TK_BUILTIN_OFFSETOF || before == TK_ALIGNAS || before == TK_BUILTIN_TYPES_COMPAT;
                levels.push_back({at.value || k == TK_LBRACK || attribute == 3u || size, at.types || before == TK_TYPEOF, true, attribute});
                parens++;
            } else if (k == TK_RPAREN || k == TK_RBRACK) { if (levels.size() > 1u) levels.pop_back(); parens--; }
            else if (k == TK_LBRACE) {
                const bool constants = before == TK_ENUM || (p >= s + 2u && before == TK_IDENT && kind[p - 2u] == TK_ENUM);
                levels.push_back({constants || at.value, false, true, 0u});
                outer.push_back(parens); parens = 0;
            } else if (k == TK_RBRACE) { if (levels.size() > 1u) levels.pop_back(); if (!outer.empty()) { parens = outer.back(); outer.pop_back(); } }
            if (k != TK_IDENT || before == TK_DOT || before == TK_ARROW) continue;
            uint32_t q = p + 1u;
            while (q < e && (kind[q] == TK_CONST || kind[q] == TK_VOLATILE)) q++;
            const bool pointer = q < e && kind[q] == TK_STAR, outside = named && levels.size() == 1u;
            if (before == TK_STRUCT || before == TK_UNION) {
                if (!pointer && next != TK_LBRACE && !outside) g.needs.push_back(number(val[p], SKEY_TAG));
                continue;
            }
            if (before == TK_ENUM) { if (next != TK_LBRACE) g.needs.push_back(number(val[p], SKEY_TAG)); continue; }
            if (at.attribute == 1u || at.attribute == 2u) continue; // the name of an attribute
            if (next == TK_LBRACE) continue; // a tag after attributes
            if (before == TK_LPAREN && next == TK_RPAREN && p + 2u < e && kind[p + 2u] == TK_LPAREN && p >= s + 2u && ends_type(kind[p - 2u])) continue; // `int (name)(...)`
            if (!at.value && !at.types) { // is this what is declared?
                const bool last = next == TK_SEMI || next == TK_COMMA || next == TK_RPAREN || next == TK_COLON || next == TK_LBRACK || next == TK_ASSIGN || next == TK_LPAREN || next == TK_ATTRIBUTE || next == TK_ASM;
                const bool after_const = (before == TK_CONST || before == TK_VOLATILE) && p >= s + 2u && kind[p - 2u] == TK_STAR;
                if (last && (ends_type(before) || after_const || (before == TK_COMMA && parens == 0) || (before == TK_RPAREN && next != TK_LPAREN))) continue;
            }
            g.needs.push_back(number(val[p], at.types ? SKEY_ANY : SKEY_TYPE));
            if (!pointer && !outside) g.sized.push_back(number(val[p], SKEY_TYPE));
        }
    }
    // Nobody reads the type of a function before a file needs it, unless it is in a typeof. Then the types in its declaration have to be known, too
    void read_functions_in_typeofs() {
        std::vector<uint8_t> asked(key_of.size(), 0u);
        for (const Seg& g : segs) for (uint32_t n : g.needs) asked[n] = 1u;
        for (uint32_t s = 0; s < B.n_segs; s++) {
            bool more = false;
            for (uint32_t i = seg_items[s]; i < seg_items[s + 1u]; i++) {
                if (items[i].meta >> 24 != PRE_FUNC || item_names[i].name == AO_NONE) continue;
                const uint32_t n = number(val[item_names[i].name], SKEY_ANY);
                if (n < asked.size() && asked[n]) { find_needs(segs[s], items[i].start_pos, items[i].end_pos, false, false); more = true; }
            }
            if (more) tidy(segs[s]);
        }
    }
    static void tidy(Seg& g) { for (auto* v : {&g.needs, &g.has, &g.sized}) { std::sort(v->begin(), v->end()); v->erase(std::unique(v->begin(), v->end()), v->end()); } }
    void declares(Seg& g, uint64_t name, SetKeyKind k) { const uint32_t n = number(name, k); g.has.push_back(n); somewhere[n] = 1u; }
    uint32_t behind_attributes(uint32_t p, uint32_t e) const {
        while (p < e && kind[p] == TK_ATTRIBUTE) { int open = 0; do { p++; if (p < e) open += (kind[p] == TK_LPAREN) - (kind[p] == TK_RPAREN); } while (p < e && open); p++; }
        return p;
    }
    bool returns_pointer(uint32_t p, uint32_t e) const { for (; p + 3u < e; p++) if (kind[p] == TK_LPAREN && kind[p + 1u] == TK_STAR && kind[p + 2u] == TK_IDENT) return kind[p + 3u] == TK_LPAREN; return false; } // `int (*f(int))(int);`
    void find_inner_tags(Seg& g, uint32_t s, uint32_t e) {
        for (uint32_t p = s; p + 2u < e; p++) if (kind[p] == TK_STRUCT || kind[p] == TK_UNION || kind[p] == TK_ENUM) {
            const uint32_t q = behind_attributes(p + 1u, e);
            if (q + 1u < e && kind[q] == TK_IDENT && kind[q + 1u] == TK_LBRACE) declares(g, val[q], SKEY_TAG);
        }
    }

    // Reads the declarations of a segment.
    void read(uint32_t seg) {
        Seg& g = segs[seg];
        g.plain = true;
        for (uint32_t i = seg_items[seg]; i < seg_items[seg + 1u]; i++) {
            const PreDeclItem& it = items[i];
            const uint32_t what = it.meta >> 24, sub = it.meta >> 16 & 0xFFu, tag = item_names[i].tag, name = item_names[i].name;
            if (what == PRE_VAR || what == PRE_ADDRESSABLE || what == PRE_TOP_ASM || what == PRE_PRAGMA || what == PRE_SECTION || what == PRE_NONE || (what == PRE_FUNC && it.extra)) g.plain = false;
            if (tag != AO_NONE && what != PRE_FWD_TAG) declares(g, val[tag], SKEY_TAG);
            if (name != AO_NONE) declares(g, val[name], SKEY_ANY);
            if (name != AO_NONE && (what == PRE_TYPEDEF || what == PRE_STRUCT || what == PRE_ENUM)) declares(g, val[name], SKEY_TYPE);
            if (what == PRE_ENUM) {
                int depth = 0;
                for (uint32_t p = it.start_pos + 1u, first = 1u; p < it.end_pos; p++) {
                    if (first && kind[p] == TK_IDENT) { declares(g, val[p], SKEY_TYPE); declares(g, val[p], SKEY_ANY); }
                    first = depth == 0 && kind[p] == TK_COMMA;
                    depth += (kind[p] == TK_LPAREN) - (kind[p] == TK_RPAREN);
                }
                find_needs(g, it.start_pos + 1u, it.end_pos, false, true);
            } else if (what == PRE_STRUCT) {
                find_inner_tags(g, it.end_pos, it.aux0);
                find_needs(g, it.end_pos, sub & 4u ? it.aux1 : std::max(it.extra, it.aux0 + 1u), false, false);
            } else if (what == PRE_TYPEDEF) {
                const uint32_t end = it.meta & PRE_ALIGNED ? std::max(it.end_pos, it.aux1) : it.end_pos;
                find_needs(g, it.start_pos, end, true, false);
                if (name != AO_NONE && name > it.start_pos + 1u) {
                    uint32_t p = it.start_pos + 1u;
                    bool plain = true;
                    for (uint32_t q = p; q < name; q++) plain &= kind[q] != TK_STAR && kind[q] != TK_LPAREN;
                    while (p < name && kind[p] != TK_IDENT && kind[p] != TK_STRUCT && kind[p] != TK_UNION) p++;
                    if (plain && p < name) stands_for[number(val[name], SKEY_TYPE)] = kind[p] == TK_IDENT ? number(val[p], SKEY_TYPE) : number(val[p + 1u], SKEY_TAG);
                }
            } else if (what == PRE_EXTERN_VAR) find_needs(g, it.start_pos, it.end_pos, true, false);
            else if (what == PRE_EXTERN_TYPEOF) find_needs(g, it.start_pos, it.end_pos, true, false);
            else if (what == PRE_ASSERT) find_needs(g, it.start_pos, it.end_pos, false, false);
            else if (what == PRE_SERIAL) {
                // One or more declarations of any kind, which must not be variables. What they are called isn't clear, so a set can turn out
                // to need one of them from elsewhere: k_set_conflicts() finds that
                uint32_t from = it.start_pos, after_braces = 0u, end_pos = it.end_pos;
                while (end_pos > from && kind[end_pos - 1u] == TK_EOF) end_pos--; // of the segment
                find_inner_tags(g, it.start_pos, end_pos);
                for (uint32_t p = it.start_pos, depth = 0u, has_value = 0u; p < end_pos; p++) {
                    const uint8_t k = kind[p];
                    if (k == TK_LPAREN || k == TK_LBRACK) depth++;
                    else if ((k == TK_RPAREN || k == TK_RBRACK) && depth) depth--;
                    else if (k == TK_ASSIGN && depth == 0u) has_value = 1u;
                    else if (k == TK_LBRACE || (k == TK_SEMI && depth == 0u) || p + 1u == end_pos) {
                        const bool body = k == TK_LBRACE && p > it.start_pos && kind[p - 1u] == TK_RPAREN;
                        uint32_t end = p;
                        if (k == TK_LBRACE) { int open = 0; do { open += (kind[end] == TK_LBRACE) - (kind[end] == TK_RBRACE); end++; } while (end < end_pos && open); end--; }
                        if (k == TK_LBRACE && !body) { after_braces = end + 1u; p = end; if (end + 1u < end_pos) continue; } // of a struct or an enum
                        const uint8_t first = kind[from];
                        const bool is_extern = first == TK_EXTERN, only_type = (first == TK_STRUCT || first == TK_UNION || first == TK_ENUM) && after_braces > from && k == TK_SEMI && behind_attributes(after_braces, p) == p;
                        const bool harmless = first == TK_TYPEDEF || (is_extern && !has_value) || (body && first == TK_STATIC) || only_type || (!has_value && k == TK_SEMI && returns_pointer(from, p));
                        if (first == TK_TYPEDEF && k == TK_SEMI && kind[p - 1u] == TK_IDENT) { declares(g, val[p - 1u], SKEY_TYPE); declares(g, val[p - 1u], SKEY_ANY); }
                        else if (first == TK_TYPEDEF) for (uint32_t q = from; q + 2u < p; q++) if (kind[q] == TK_LPAREN && kind[q + 1u] == TK_STAR && kind[q + 2u] == TK_IDENT) { declares(g, val[q + 2u], SKEY_TYPE); declares(g, val[q + 2u], SKEY_ANY); break; }
                        if (!harmless) g.plain = false;
                        find_needs(g, from, body ? p : end, first == TK_TYPEDEF || is_extern, false);
                        p = end; from = end + 1u; depth = has_value = 0u;
                    }
                }
                if (from < end_pos) g.plain = false;
            }
        }
        tidy(g);
    }

    // The keys that the segment needs, also because it needs the size of a type.
    template <class F> void each_need(const Seg& g, F&& f) const {
        for (uint32_t n : g.needs) f(n);
        for (uint32_t n : g.sized) for (uint32_t steps = 0; steps < 32u; steps++) { const auto it = stands_for.find(n); if (it == stands_for.end()) break; f(n = it->second); }
    }

    // Takes everything out of a set that needs a name from elsewhere, and finds the names that stay open.
    void close(SetDraft& d) {
        std::vector<uint32_t> has(key_of.size(), 0u);
        for (uint32_t s : d.segs) for (uint32_t n : segs[s].has) has[n]++;
        for (bool again = true; again;) {
            again = false;
            size_t kept = 0;
            for (uint32_t s : d.segs) {
                bool fine = true;
                each_need(segs[s], [&](uint32_t n) { fine &= has[n] || !somewhere[n]; });
                if (fine) { d.segs[kept++] = s; continue; }
                for (uint32_t n : segs[s].has) has[n]--;
                again = true;
            }
            d.segs.resize(kept);
        }
        std::vector<uint32_t> open;
        for (uint32_t s : d.segs) each_need(segs[s], [&](uint32_t n) { if (!has[n]) open.push_back(n); });
        std::sort(open.begin(), open.end());
        open.erase(std::unique(open.begin(), open.end()), open.end());
        d.open.clear(); d.tokens = 0;
        for (uint32_t n : open) d.open.push_back(key_of[n]);
        for (uint32_t s : d.segs) d.tokens += B.count[s];
        std::unordered_map<uint64_t, uint32_t> times;
        auto each_typedef = [&](auto&& f) { for (uint32_t s : d.segs) for (uint32_t i = seg_items[s]; i < seg_items[s + 1u]; i++) { const uint32_t what = items[i].meta >> 24; if ((what == PRE_TYPEDEF || what == PRE_STRUCT || what == PRE_ENUM) && item_names[i].name != AO_NONE) f(val[item_names[i].name], item_names[i].off); } };
        each_typedef([&](uint64_t name, uint32_t) { times[name]++; });
        each_typedef([&](uint64_t name, uint32_t off) { if (times[name] > 1u) d.typedefs.emplace_back(name, off); });
    }

public:
    explicit SetPlanner(const SetBatch& b) : B(b) {}
    bool can_be_part(uint32_t seg) const { return segs.empty() || segs[seg].plain; }

    // files: the ones to make sets for, which all have the same options. refused: segments that can't be part of a set.
    std::vector<SetDraft> plan(const std::vector<uint32_t>& files, const std::vector<uint8_t>& refused) {
        std::vector<SetDraft> out;
        const uint32_t n = (uint32_t)files.size();
        // The segments that several of the files have, and the files of each
        const uint32_t words = (n + 63u) / 64u;
        std::vector<uint64_t> in((size_t)B.n_segs * words, 0u);
        std::vector<uint8_t> bad = refused;
        for (uint32_t i = 0; i < n; i++) for (uint32_t k = B.tu_segs[files[i]]; k < B.tu_segs[files[i] + 1u]; k++) {
            in[(size_t)B.uses[k] * words + i / 64u] |= 1ull << (i % 64u);
            if (B.is_packed(k)) bad[B.uses[k]] = 1u;
        }
        auto shared = [&](uint32_t s) { uint32_t c = 0; for (uint32_t w = 0; w < words; w++) c += (uint32_t)__builtin_popcountll(in[(size_t)s * words + w]); return c > 1u; };
        if (segs.empty()) { segs.resize(B.n_segs); for (uint32_t s = 0; s < B.n_segs; s++) read(s); read_functions_in_typeofs(); } // of all files: names from elsewhere matter, too
        // Segments with the same files are one thing from here on
        struct Group { const uint64_t* in; float tokens; std::vector<uint32_t> segs; };
        std::vector<Group> groups;
        std::unordered_map<uint64_t, uint32_t> group_of;
        for (uint32_t s = 0; s < B.n_segs; s++) {
            if (bad[s] || !segs[s].plain || !shared(s)) continue;
            const uint64_t* mine = &in[(size_t)s * words];
            uint64_t h = 0;
            for (uint32_t w = 0; w < words; w++) h = (h ^ mine[w]) * 0x9fb21c651e98df25ull ^ h >> 29;
            const auto [it, is_new] = group_of.emplace(h, (uint32_t)groups.size());
            if (is_new) groups.push_back({mine, 0.0f, {}});
            groups[it->second].tokens += (float)B.count[s];
            groups[it->second].segs.push_back(s);
        }
        const size_t m = groups.size();
        if (!m) return out;
        // Puts files together as long as they lose little of what they have in common, or as there are too many sets
        std::vector<std::vector<float>> has(n, std::vector<float>(m, 0.0f)); // tokens of each group, or 0
        std::vector<float> tokens(m), value(n, 0.0f);
        for (size_t g = 0; g < m; g++) tokens[g] = groups[g].tokens;
        for (uint32_t i = 0; i < n; i++) for (size_t g = 0; g < m; g++) if (groups[g].in[i / 64u] >> (i % 64u) & 1u) { has[i][g] = 1.0f; value[i] += tokens[g]; }
        auto common = [&](uint32_t a, uint32_t b) { const float *x = has[a].data(), *y = has[b].data(), *t = tokens.data(); float sum[8] = {}; size_t g = 0; for (; g + 8u <= m; g += 8u) for (int l = 0; l < 8; l++) sum[l] += x[g + l] * y[g + l] * t[g + l]; float all = 0; for (float v : sum) all += v; for (; g < m; g++) all += x[g] * y[g] * t[g]; return all; };
        std::vector<uint32_t> count(n, 1u), left;
        std::vector<std::vector<uint32_t>> members(n);
        for (uint32_t i = 0; i < n; i++) { left.push_back(i); members[i] = {i}; }
        std::vector<float> both((size_t)n * n, 0.0f);
        for (uint32_t a = 0; a < n; a++) for (uint32_t b = a + 1u; b < n; b++) both[(size_t)a * n + b] = both[(size_t)b * n + a] = common(a, b);
        float all = 0.0f;
        for (float v : value) all += v;
        while (left.size() > 1u) {
            float least = INFINITY; uint32_t a = 0, b = 0;
            for (size_t i = 0; i < left.size(); i++) for (size_t j = i + 1u; j < left.size(); j++) {
                const uint32_t x = left[i], y = left[j];
                const float c = both[(size_t)x * n + y], loss = (float)count[x] * (value[x] - c) + (float)count[y] * (value[y] - c);
                if (loss < least) { least = loss; a = x; b = y; }
            }
            if (left.size() <= most_sets && least > all * 0.001f) break;
            value[a] = both[(size_t)a * n + b];
            for (size_t g = 0; g < m; g++) has[a][g] *= has[b][g];
            count[a] += count[b];
            members[a].insert(members[a].end(), members[b].begin(), members[b].end());
            left.erase(std::find(left.begin(), left.end(), b));
            for (uint32_t c : left) if (c != a) both[(size_t)a * n + c] = both[(size_t)c * n + a] = common(a, c);
        }
        for (uint32_t c : left) {
            if (value[c] * (float)count[c] < (float)set_tokens() * 25.0f) continue; // also for a single file, which would take longer than all others. It is rarely compiled only once
            std::vector<uint8_t> mine(B.n_segs, 0u);
            for (size_t g = 0; g < m; g++) if (has[c][g] != 0.0f) for (uint32_t s : groups[g].segs) mine[s] = 1u;
            SetDraft d; d.flags = B.flags[files[members[c][0]]]; d.files = count[c];
            const uint32_t file = files[members[c][0]];
            for (uint32_t k = B.tu_segs[file]; k < B.tu_segs[file + 1u]; k++) if (mine[B.uses[k]]) { d.segs.push_back(B.uses[k]); mine[B.uses[k]] = 0u; }
            close(d);
            if (d.tokens >= set_tokens()) out.push_back(std::move(d));
        }
        return out;
    }
};

// All sets there are. Only the thread of the declarations uses them.
struct DeclSets {
    static constexpr size_t MAX_SETS = 64u, MAX_MEMORY = 256u << 20;
    std::unordered_map<SegName, uint32_t, SegName::Hash> known; // the segments that sets consist of, and their numbers
    std::unordered_map<SegName, uint8_t, SegName::Hash> refused; // the ones that can't be part of a set
    std::list<std::unique_ptr<DeclSet>> sets;
    uint64_t clock = 0;
    uint32_t wait = 0, patience = 1; // batches until the next try to make sets, after one that was not worth it

    void clear() { known.clear(); refused.clear(); sets.clear(); wait = 0; patience = 1; }

    struct Choice {
        std::vector<DeclSet*> sets;      // that the batch uses
        std::vector<uint32_t> of_file;   // an index of `sets`, or UINT32_MAX
        std::vector<uint32_t> here;      // of each number in `known`: its segment in this batch, or UINT32_MAX
        uint64_t covered = 0, could = 0, all = 0; // tokens: of the sets that files use, of everything that is in several files, and of all files
    };
    // The largest set for each file, of the ones that it contains. denied[file]: sets that it can't use
    Choice choose(const SetBatch& B, const std::vector<std::vector<const DeclSet*>>& denied) {
        Choice c;
        c.of_file.assign(B.num_tus, UINT32_MAX);
        c.here.assign(known.size(), UINT32_MAX);
        std::vector<uint32_t> number(B.n_segs, UINT32_MAX), files(B.n_segs, 0u);
        std::vector<uint8_t> can(B.n_segs, 1u);
        for (uint32_t s = B.n_segs; s-- > 0;) { // the first one counts: the others are second uses in a file
            const auto it = known.find(B.names[s]);
            if (it != known.end()) { number[s] = it->second; c.here[it->second] = s; }
            else if (refused.count(B.names[s])) can[s] = 0u;
        }
        for (uint32_t s = 0; s < B.n_segs; s++) if (number[s] != UINT32_MAX && c.here[number[s]] != s) number[s] = UINT32_MAX;
        for (size_t k = 0; k < B.uses.size(); k++) { files[B.uses[k]]++; c.all += B.count[B.uses[k]]; }
        for (size_t k = 0; k < B.uses.size(); k++) if (files[B.uses[k]] > 1u && can[B.uses[k]] && !B.is_packed(k)) c.could += B.count[B.uses[k]];
        const size_t words = (known.size() + 63u) / 64u;
        std::vector<uint64_t> has(words);
        for (uint32_t t = 0; t < B.num_tus && !sets.empty(); t++) {
            std::fill(has.begin(), has.end(), 0u);
            for (uint32_t k = B.tu_segs[t]; k < B.tu_segs[t + 1u]; k++) { const uint32_t n = number[B.uses[k]]; if (n != UINT32_MAX && !B.is_packed(k)) has[n / 64u] |= 1ull << (n % 64u); }
            DeclSet* best = nullptr;
            for (auto& s : sets) {
                if (s->flags != B.flags[t] || (best && s->tokens <= best->tokens)) continue;
                bool fits = true;
                for (size_t w = 0; w < s->bits.size() && fits; w++) fits = (s->bits[w] & ~has[w]) == 0u;
                if (fits && std::find(denied[t].begin(), denied[t].end(), s.get()) == denied[t].end()) best = s.get();
            }
            if (!best) continue;
            best->last_used = clock;
            c.covered += best->tokens;
            const auto at = std::find(c.sets.begin(), c.sets.end(), best);
            c.of_file[t] = (uint32_t)(at - c.sets.begin());
            if (at == c.sets.end()) c.sets.push_back(best);
        }
        return c;
    }
    // Is it worth it to make sets for this batch?
    bool lacks(const SetBatch& B, const Choice& c) const { return B.num_tus >= 4u && !wait && c.could > c.covered + std::max<uint64_t>(c.all / 5u, set_tokens() * 150u); }

    void add(std::unique_ptr<DeclSet> s) {
        s->last_used = clock;
        sets.push_back(std::move(s));
        size_t size = 0;
        for (auto& x : sets) size += x->size;
        while (sets.size() > MAX_SETS || size > MAX_MEMORY) {
            auto oldest = std::min_element(sets.begin(), sets.end(), [](const auto& a, const auto& b) { return a->last_used < b->last_used; });
            size -= (*oldest)->size;
            sets.erase(oldest);
        }
    }
};
static DeclSets g_decl_sets;
