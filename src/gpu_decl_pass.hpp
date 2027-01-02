#pragma once
#include "common.hpp"
#include "gpu_types.hpp"
#include "gpu_f80.hpp"
#include "gpu_x86_enc.hpp"

// ============================================================
// Shared GPU C99 Type / Declarator / Const-Expr Parser
// + Phase 3: Per-TU Top-Level Declaration & Function Worklist Pass
// ============================================================

// Per-worker VRAM scratchpad for struct fields & function params (eliminates ~9.7KB/call HIP stack frames!)
struct DeferredFuncDecl {
    uint32_t tu_id;
    uint32_t start_pos;
    uint32_t end_pos;    // token after ';' (proto) or body_s '{' (def)
    uint32_t body_e;     // matching '}' (def) or UINT32_MAX (proto)
    uint32_t sym_id;     // pre-allocated SymRec index in env.syms[]
    uint32_t job_slot;   // pre-allocated FuncJob index in my_jobs[] (UINT32_MAX if proto)
    uint8_t  is_def;
    uint8_t  skip;
    uint16_t quick_flags;
};

struct DeferredStructDef {
    uint32_t tu_id;
    uint32_t tid;        // pre-allocated TypeRec index (TY_STRUCT / TY_UNION, is_complete = 0)
    uint32_t lbrace;     // token index of '{'
    uint32_t rbrace;     // matching '}'
    uint16_t sflags;     // outer_flags | trailing attrs (SF_PACKED)
    uint16_t salign;     // outer/trailing align_ov
    uint8_t  is_union;
    uint8_t  done;       // 0 = pending, 1 = parsed & laid out (or resolved on-demand in Phase 3A!)
    uint8_t  parsed;     // STRUCT_WAITS; 1 = field list parsed in Phase 3B-Struct Part 1 (ready for Part 2 layout!)
    uint8_t  pack_align; // active #pragma pack(N) alignment cap at struct definition site!
};

struct DeferredGlobalInit {
    uint32_t tu_id;
    uint32_t sid;
    uint32_t decl_tid;
    uint32_t doff;
    uint32_t sz;
    uint32_t al;
    uint32_t lbrace;
    uint32_t rbrace;
    uint8_t  vsec;
    uint8_t  pad[3]; // pad[0]: 0=normal, 1=positional braced-array slice [lbrace,rbrace), INIT_ASSERT, INIT_PLACE, 255=expanded/skip
    uint32_t order; // with INIT_PLACE: the number of the declaration in the file. With INIT_REPEAT: how many more
};
static constexpr uint8_t INIT_ASSERT = 2; // the `(` and `)` of a _Static_assert
static constexpr uint8_t INIT_REPEAT = 4; // a number that several elements in a row have
// A variable that has no place yet, because the size of its type may not be known before all structs are laid out.
// place_vars() gives it one. lbrace to rbrace is all of its value, or lbrace is 0. Until it has a place, SymRec::val is
// VAR_WITHOUT_PLACE | the number of this record, and with pad[1] == PLACE_OLD_SECTION sz is its entry in cdata_items + 1.
// With PLACE_NEW_SECTION, doff and sz are the name of its section, which may be new. PLACE_CONST can come with it.
static constexpr uint8_t INIT_PLACE = 3;
static constexpr uint8_t PLACE_OLD_SECTION = 0, PLACE_NEW_SECTION = 1, PLACE_CONST = 2;
static constexpr int64_t VAR_WITHOUT_PLACE = int64_t(1) << 62;

// The declarations of a file outside of functions, found before anything is known about their names: see PreDeclItem.
// PRE_WINDOW: how many of them a worker takes at once
static constexpr uint32_t PRE_WINDOW = 256u;

enum PreDeclKind : uint8_t {
    PRE_NONE        = 0,
    PRE_FUNC        = 1, // start_pos, end_pos(=end_tok), aux0(=fn_name_tok), aux1(=body_e), meta=(1<<24)|(end_kind<<16)|qflags, extra(=the string token of its `section`, if it has a body, or 0)
    PRE_STRUCT      = 2, // start_pos, end_pos(=lb), aux0(=rb), aux1(=name_p or tag_tok), meta=(2<<24)|(sub<<16) [sub: bit0=is_union, bit1=has_tag, bit2=is_typedef, bit3=has_attr, bit4=STRUCT_WAITS, bit5=defines tags in it]
    PRE_FWD_TAG     = 3, // start_pos(=fk), aux0(=tag_tok), meta=(3<<24)
    PRE_SERIAL      = 4, // start_pos, end_pos(=span_end), meta=(4<<24)
    PRE_TYPEDEF     = 5, // start_pos, end_pos(=semi_p, or the attributes at the end, which say nothing about the type), extra(=after_semi), meta=(5<<24)|(PRE_ALIGNED: aux0(=the expression), aux1(=the `)` behind it))
    PRE_EXTERN_VAR  = 6, // start_pos, end_pos(=semi_p), meta=(6<<24). For each name of `extern TYPE a, *b[3];`: end_pos(=the `,` or `;`), aux0(=name_tok), aux1(=its first token)
                         // |PRE_FN_POINTER: `extern TYPE (*name)(...);`, with aux1(=name_tok)
    PRE_ENUM        = 7, // start_pos(=lb), end_pos(=rb), aux0(=tag_tok or UINT32_MAX), aux1(=name, for a typedef), extra(=after_semi), meta=(7<<24)|(is_expr<<16)|(packed<<17)|(1<<18 for `typedef enum { ... } name;`)|(1<<19 with attributes of constants)
    PRE_ADDRESSABLE   = 8, // start_pos(=name_tok), end_pos(=target_tok), aux0(=sec_str_tok), aux1(=decl_start), extra(=after_semi), meta=(8<<24)
    PRE_TOP_ASM       = 9, // start_pos(=asm_kw_pos), end_pos(=after_semi), aux0(=first_str_tok), aux1(=after_last_str_tok), meta=(9<<24)|flags, extra: see TOP_ASM_PLAIN
    PRE_EXTERN_TYPEOF = 10, // start_pos(=decl_start), end_pos(=after_semi), aux0(=ident_tok), meta=(10<<24)
    PRE_PRAGMA        = 12, // start_pos, end_pos: `#pragma pack`
    PRE_ASSERT        = 13, // start_pos, end_pos(=the last `)`): `_Static_assert(...)`
    PRE_VAR           = 11, // start_pos, end_pos(=semi_p), aux0(=name_tok), aux1(=the `=`, or 0), meta=(11<<24)|(1 for `NAME[] = "..."`, 2 for `NAME[] = {...}`)
    PRE_SECTION       = 14  // what is left of a function with a `section` when everything else is declared: aux0(=its symbol), extra(=the string token)
};

// A PRE_TOP_ASM whose text stays text. `extra` is the length of its text at first, see measure_top_asm(), and with
// TOP_ASM_COPY the place in TuEnv::asm_text where k_top_asm_copy has to write it.
static constexpr uint32_t TOP_ASM_PLAIN = 1u << 16, TOP_ASM_COPY = 1u << 17;
static constexpr uint32_t PRE_ALIGNED = 1u << 16, PRE_FN_POINTER = 1u << 16; // of a PRE_TYPEDEF, of a PRE_EXTERN_VAR

struct PreDeclItem {
    uint32_t start_pos;
    uint32_t end_pos;
    uint32_t aux0;
    uint32_t aux1;
    uint32_t meta;
    uint32_t extra; // tag_tok when is_typedef && has_tag
    uint32_t order; // its number in the file, see k_file_items()
};

struct LocalNames;

struct DeclScratchHdr {
    uint32_t           field_sp;
    uint32_t           param_sp;
    FuncParamRec*      pbuf;
    uint32_t           param_cap;
    FieldRec*          fbuf;
    uint32_t           field_cap;
    DeferredFuncDecl*  deferred_arr;
    DeferredStructDef* deferred_structs;
    uint32_t*          deferred_struct_cnt;
    uint32_t           max_deferred_structs;
    uint32_t           cur_tu_id;
    uint32_t           is_hdr_only;
    LocalNames*        local; // of the function whose body is being compiled, or null at file scope
    uint8_t            has_pack;   // the struct that is parsed was put off until now, so its `#pragma pack`
    uint8_t            pack_align; // is this one and no longer TuEnv::pack_align
};

// Members a worker can hold while it parses nested structs.
static constexpr uint32_t FIELD_STACK_CAP = 4096u;

// The same for a worker that reads structs, 4 of which share a core. Most structs are small: one of up to MAX_TOKENS can't have more members than that.
struct StructScratch {
    static constexpr uint32_t LANES = 4u, FIELDS = 1024u, PARAMS = 256u, MAX_TOKENS = 2u * FIELDS;
    FieldRec     fields[FIELDS];
    FuncParamRec params[PARAMS];
    __device__ __forceinline__ DeclScratchHdr start(DeferredStructDef* structs, uint32_t* num_structs, uint32_t max_structs, uint32_t tu_id) {
        DeclScratchHdr h{};
        h.pbuf = params; h.param_cap = PARAMS;
        h.fbuf = fields; h.field_cap = FIELDS;
        h.deferred_structs = structs; h.deferred_struct_cnt = num_structs; h.max_deferred_structs = max_structs;
        h.cur_tu_id = tu_id;
        h.is_hdr_only = 1u;
        return h;
    }
};

struct DeclScratch {
    uint32_t           field_sp;
    uint32_t           param_sp;
    FuncParamRec*      pbuf;
    uint32_t           param_cap;
    FieldRec*          fbuf;
    uint32_t           field_cap;
    DeferredFuncDecl*  deferred_arr;
    DeferredStructDef* deferred_structs;
    uint32_t*          deferred_struct_cnt;
    uint32_t           max_deferred_structs;
    uint32_t           cur_tu_id;
    uint32_t           is_hdr_only;
    LocalNames*        local; // of the function whose body is being compiled, or null at file scope
    uint8_t            has_pack;   // the struct that is parsed was put off until now, so its `#pragma pack`
    uint8_t            pack_align; // is this one and no longer TuEnv::pack_align
    FieldRec           field_stack[FIELD_STACK_CAP];
    FuncParamRec       param_stack[256];

    __device__ __forceinline__ void init(
        DeferredFuncDecl* def = nullptr,
        DeferredStructDef* dstr = nullptr, uint32_t* dstr_cnt = nullptr,
        uint32_t max_dstr = 0, uint32_t tu_id = 0)
    {
        field_sp             = 0;
        param_sp             = 0;
        pbuf                 = param_stack;
        param_cap            = 256;
        fbuf                 = field_stack;
        field_cap            = FIELD_STACK_CAP;
        deferred_arr         = def;
        deferred_structs     = dstr;
        deferred_struct_cnt  = dstr_cnt;
        max_deferred_structs = max_dstr;
        cur_tu_id            = tu_id;
        is_hdr_only          = 0;
        local                = nullptr;
        has_pack             = 0;
    }
};

struct TokCursor {
    const TokenStreamSoA* ts;
    const uint8_t*  kinds;
    const uint32_t* offs;
    const uint32_t* lens;
    const uint64_t* vals;
    const char*     src;
    uint32_t pos;
    uint32_t end;
    void*    dscr;

    __device__ __forceinline__ TokCursor()
        : ts(nullptr), kinds(nullptr), offs(nullptr), lens(nullptr), vals(nullptr), src(nullptr), pos(0), end(0), dscr(nullptr) {}
    __device__ __forceinline__ TokCursor(const TokenStreamSoA* ts_, uint32_t pos_, uint32_t end_, void* dscr_ = nullptr)
        : ts(ts_), kinds(ts_->d_kind), offs(ts_->d_off), lens(ts_->d_len), vals(ts_->d_val), src(ts_->d_src),
          pos(pos_), end(end_), dscr(dscr_) {}

    __device__ __forceinline__ uint8_t kind(uint32_t off = 0) const {
        uint32_t i = pos + off;
        return (i < end) ? __ldg(kinds + i) : TK_EOF;
    }
    __device__ __forceinline__ uint32_t tok_off(uint32_t off = 0) const {
        uint32_t i = pos + off;
        return (i < end) ? __ldg(offs + i) : 0;
    }
    __device__ __forceinline__ uint32_t tok_len(uint32_t off = 0) const {
        uint32_t i = pos + off;
        return (i < end) ? __ldg(lens + i) : 0;
    }
    __device__ __forceinline__ uint64_t tok_val(uint32_t off = 0) const {
        uint32_t i = pos + off;
        return (i < end) ? __ldg(vals + i) : 0;
    }
    __device__ __forceinline__ uint16_t tok_flags(uint32_t off = 0) const {
        uint32_t i = pos + off;
        return (i < end) ? __ldg(ts->d_flags + i) : 0;
    }
    __device__ __forceinline__ const char* tok_str(uint32_t off = 0) const {
        return src + tok_off(off);
    }
    // The first token from p on that is no string. Reads 8 at once, since there can be thousands.
    __device__ uint32_t after_strings(uint32_t p) const {
        while (p < end && __ldg(kinds + p) == TK_STR) {
            if (p % 8u == 0u) while (p + 8u <= end && *(const uint64_t*)(kinds + p) == TK_STR * 0x0101010101010101ull) p += 8u;
            if (p < end && __ldg(kinds + p) == TK_STR) p++;
        }
        return p;
    }
    __device__ __forceinline__ bool match(uint8_t k) {
        if (kind() == k) { pos++; return true; }
        return false;
    }
    __device__ __forceinline__ void skip_balanced(uint8_t open_k, uint8_t close_k) {
        if (kind() != open_k) return;
        if (open_k == TK_LBRACE) {
            uint32_t m = __ldg(ts->d_match + pos);
            if (m != UINT32_MAX && m < end) { pos = m + 1; return; }
        }
        int d = 1;
        pos++;
        while (pos < end && d > 0) {
            uint8_t k = __ldg(kinds + pos);
            pos++;
            if (k == open_k) d++;
            else if (k == close_k) d--;
        }
    }
};

// Parsed storage class & specifiers flags
enum SpecFlags : uint16_t {
    SF_NONE     = 0,
    SF_TYPEDEF  = 1 << 0,
    SF_EXTERN   = 1 << 1,
    SF_STATIC   = 1 << 2,
    SF_INLINE   = 1 << 3,
    SF_REGISTER = 1 << 4,
    SF_PACKED   = 1 << 5,
    SF_USED     = 1 << 6,
    SF_CONST    = 1 << 7,
    SF_WEAK     = 1 << 8,
    SF_VOLATILE = 1 << 9,
    SF_SEG_GS   = 1 << 10,
    SF_SEG_FS   = 1 << 11,
    SF_THREAD   = 1 << 12, // __thread / _Thread_local
    SF_MS_ABI   = 1 << 13,
    SF_ERROR    = 1 << 14, // __attribute__((error("...")))
    SF_NORETURN = 1 << 15, // the highest that DeclHotCache::fb_meta has room for
};

// SymRec::is_weak for these flags
__device__ __forceinline__ uint8_t weak_mark(uint32_t flags) { return (flags & SF_ERROR) ? SYM_NEVER_CALLED : (flags & SF_WEAK) ? 1 : 0; }
// SymRec::marks for these flags
__device__ __forceinline__ uint8_t sym_marks(uint32_t flags) { return ((flags & SF_NORETURN) ? SM_NORETURN : 0) | ((flags & SF_USED) ? SM_USED : 0); }

struct DeclAttrInfo {
    uint32_t sec_off;
    uint32_t sec_len;
    uint32_t alias_off;
    uint32_t alias_len;
    uint32_t asm_off;
    uint32_t asm_len;
    uint64_t cleanup_hash;
    uint32_t cleanup_off;
    uint32_t cleanup_len;
    uint8_t  mode_bytes; // 0 = none, 1=QI, 2=HI, 4=SI, 8=DI, 16=TI; with MODE_FLOAT: SF, DF, XF
    uint32_t vector_bytes; // vector_size(n)
    // constructor and destructor: 0 = none, else 1 + the priority (65535 if there is no number)
    uint32_t ctor_prio, dtor_prio;
};

static constexpr uint8_t MODE_FLOAT = 0x80;

struct ParsedDecl {
    uint32_t type_id;
    uint32_t name_tok;   // UINT32_MAX if abstract / unnamed
    uint32_t asm_off;
    uint32_t asm_len;
    uint16_t align_override;
    uint16_t flags;
};

struct LocalVar {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
    int32_t  rbp_off;     // negative offset from rbp (or sym_id if is_static/is_enum/is_typedef)
    uint8_t  kind;        // 0=stack local, 1=static local (sym_id in rbp_off), 2=local typedef, 3=local enumval, 4=VLA ptr at [rbp+rbp_off]
    uint8_t  known_kind;  // 0=runtime, 1=known compile-time int (enum_val), 2=known global sym+off (known_sym_id, enum_val)
    int16_t  prev_local;  // previous local index in local_hash bucket (-1 = none)
    int32_t  known_sym_id;
    int64_t  enum_val;
    int32_t  cleanup_sid; // function of __attribute__((cleanup)), or -1. Then decl_tok and scope_end are
    uint32_t decl_tok;    // the token positions between which a label is still in the variable's scope.
    uint32_t scope_end;
};

struct LocalTypedefEntry {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t type_id;
};

// LocalVar::kind of a variable whose address is in the stack slot rbp_off
static constexpr uint8_t LOCAL_AT_POINTER = 5;

struct LocalTypedefTable {
    const LocalTypedefEntry* entries;
    uint32_t count;
    const LocalVar* locals = nullptr;
    const int16_t*  local_hash = nullptr;
    const TuEnv*    env = nullptr;
    uint32_t        first_entry = 0; // older ones belong to the caller of an inlined function
    int32_t         first_local = 0;

    __device__ inline int32_t find(const char* src, uint64_t h, const char* nm, uint32_t len) const {
        if (!entries) return -1;
        for (int32_t i = (int32_t)count - 1; i >= (int32_t)first_entry; i--) {
            const char* p = env ? tu_str_ptr(*env, src, entries[i].off) : (src + entries[i].off);
            if (entries[i].hash == h && entries[i].len == len &&
                dev_streq(p, entries[i].len, nm, len)) {
                return (int32_t)entries[i].type_id;
            }
        }
        return -1;
    }

    __device__ inline int32_t find_local_var(const char* src, uint64_t h, const char* nm, uint32_t len) const {
        if (!locals || !local_hash) return -1;
        int32_t i = (int32_t)local_hash[(uint32_t)(h & 255u)];
        while (i >= first_local) {
            const LocalVar& lv = locals[i];
            const char* p = env ? tu_str_ptr(*env, src, lv.name_off) : (src + lv.name_off);
            if (lv.name_hash == h && lv.name_len == len &&
                dev_streq(p, lv.name_len, nm, len)) {
                return i;
            }
            i = (int32_t)lv.prev_local;
        }
        return -1;
    }
};

struct LocalTag {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t tid;
};

// The names a function body has declared so far. The parsers of types find it through their cursor,
// because struct and enum tags and enum constants follow the scope of the block they are in.
struct LocalNames {
    TuEnv*             env;
    LocalTag*          tags;
    uint32_t           num_tags;
    uint32_t           max_tags;
    uint32_t           block_tags; // the current block starts here
    uint32_t           first_tag;  // older ones belong to the caller of an inlined function
    LocalVar*          locals;
    int16_t*           local_hash;
    uint32_t*          num_locals;
    uint32_t           max_locals;
    uint32_t           first_local;
    LocalTypedefEntry* typedefs;
    const uint32_t*    num_typedefs;
    uint32_t           first_typedef;
    bool               full; // a table was; the function is compiled again with larger ones
    const uint32_t*    func_sym;

    __device__ static LocalNames* of(const TokCursor& cur) { return cur.dscr ? ((DeclScratchHdr*)cur.dscr)->local : nullptr; }

    __device__ LocalTypedefTable table() const {
        return {typedefs, *num_typedefs, locals, local_hash, env, first_typedef, (int32_t)first_local};
    }

    // A variable that only has a type, see ExprTyper::statement_expr().
    __device__ __noinline__ void add_var(const TokCursor& cur, uint32_t name_tok, uint32_t tid) {
        const uint32_t i = *num_locals;
        add_enum_const(cur.vals[name_tok], cur.offs[name_tok], cur.lens[name_tok], tid, 0);
        if (*num_locals > i) locals[i].kind = 0;
    }
    __device__ void drop_vars(uint32_t count) {
        while (*num_locals > count) {
            const LocalVar& lv = locals[--*num_locals];
            local_hash[lv.name_hash & 255u] = lv.prev_local;
        }
    }

    __device__ __noinline__ void add_enum_const(uint64_t hash, uint32_t off, uint32_t len, uint32_t tid, int64_t val) {
        if (*num_locals >= max_locals) { full = true; return; }
        const uint32_t i = (*num_locals)++;
        const uint32_t b = (uint32_t)(hash & 255u);
        LocalVar& lv = locals[i];
        lv = {};
        lv.name_hash    = hash;
        lv.name_off     = off;
        lv.name_len     = len;
        lv.type_id      = tid;
        lv.kind         = 3;
        lv.enum_val     = val;
        lv.known_sym_id = -1;
        lv.cleanup_sid  = -1;
        lv.prev_local   = local_hash[b];
        local_hash[b]   = (int16_t)i;
    }
};

// Type of the struct, union or enum (kw) that the token at name_pos names. It is created if there is
// none, or if `declares`, as in `struct S { ... }` and `struct S;`, asks for one of this block.
static __device__ __noinline__ uint32_t tag_type(const TokCursor& cur, TuEnv& env, uint32_t name_pos, uint8_t kw, bool declares) {
    const uint64_t h = __ldg(cur.vals + name_pos);
    const uint32_t off = __ldg(cur.offs + name_pos), len = __ldg(cur.lens + name_pos);
    LocalNames* ln = LocalNames::of(cur);
    uint32_t tid = 0;
    if (ln) {
        const bool defines = __ldg(cur.kinds + name_pos + 1u) == TK_LBRACE;
        for (uint32_t i = ln->num_tags; i > (declares ? ln->block_tags : ln->first_tag); i--) {
            const LocalTag& t = ln->tags[i - 1u];
            if (t.hash != h || t.len != len || !dev_streq(tu_str_ptr(env, cur.src, t.off), len, cur.src + off, len)) continue;
            // An expression can be compiled twice, and the struct it defines with it.
            if (defines && kw != TK_ENUM && env.types[t.tid].is_complete) break;
            return t.tid;
        }
    }
    if (!ln) return tu_tag_type(env, cur.src, kw, h, off, cur.src + off, len);
    if (!declares && tu_lookup_tag_tid(env, cur.src, h, cur.src + off, len, tid)) return tid;
    const bool is_enum = kw == TK_ENUM;
    TypeRec tr{};
    tr.kind = is_enum ? TY_ENUM : (kw == TK_UNION) ? TY_UNION : TY_STRUCT;
    tr.is_complete = is_enum ? 1 : 0;
    tr.align = is_enum ? 4 : 1;
    tr.size  = is_enum ? 4 : 0;
    tid = tu_alloc_type(env, tr);
    if (ln->num_tags < ln->max_tags) ln->tags[ln->num_tags++] = {h, off, len, tid};
    else ln->full = true;
    return tid;
}

// Forward declarations for mutual recursion (bounded depth)
static __device__ __noinline__ uint32_t parse_type_specifiers(
    TokCursor& cur, TuEnv& env, uint16_t& out_flags, uint16_t& out_align, int depth,
    const LocalTypedefTable* ltabs = nullptr, DeclAttrInfo* attr = nullptr);
static __device__ __noinline__ uint32_t parse_declarator(
    TokCursor& cur, TuEnv& env, uint32_t base_tid, uint32_t& out_name_tok, bool allow_abstract, int depth,
    const LocalTypedefTable* ltabs = nullptr,
    uint16_t* io_flags = nullptr, uint16_t* io_align = nullptr, DeclAttrInfo* io_attr = nullptr);
static __device__ __noinline__ uint32_t parse_type_name(TokCursor& cur, TuEnv& env, int depth,
    const LocalTypedefTable* ltabs = nullptr);
static __device__ __noinline__ int64_t  parse_const_expr(TokCursor& cur, TuEnv& env, int depth, bool* is_large = nullptr);
static __device__ __noinline__ void     ensure_type_complete(TuEnv& env, const TokenStreamSoA* ts, uint32_t tid, void* dscr, int depth = 0);
static __device__ __noinline__ void emit_global_init(
    TokCursor& cur, TuEnv& env, uint32_t data_off, uint32_t tid, int depth,
    uint8_t target_sec = SEC_DATA, const LocalTypedefTable* ltabs = nullptr);
__device__ __noinline__ static uint32_t count_init_array_len(TokCursor cur, TuEnv& env, uint32_t elem_tid, const LocalTypedefTable* ltabs = nullptr);

// Returns the number of the entry + 1, or 0 if there is none.
__device__ __forceinline__ uint32_t tu_upsert_cdata_item(
    TuEnv& env, uint32_t sid, uint32_t doff, uint32_t sz, uint32_t al, uint8_t vsec, bool is_new = false)
{
    if (vsec < SEC_FIRST_CUSTOM || !env.cdata_items) return 0u;
    if (!is_new) {
        for (uint32_t ck = 0; ck < env.num_cdata_items && ck < env.max_cdata_items; ck++) {
            if (env.cdata_items[ck].sym_id == sid) {
                env.cdata_items[ck] = {sid, doff, sz, al, 0, (uint8_t)(vsec - SEC_FIRST_CUSTOM), {0,0,0}};
                return ck + 1u;
            }
        }
    }
    const uint32_t ci = env.num_cdata_items++; // past the end, the batch is compiled again with larger tables
    if (ci >= env.max_cdata_items) return 0u;
    env.cdata_items[ci] = {sid, doff, sz, al, 0, (uint8_t)(vsec - SEC_FIRST_CUSTOM), {0,0,0}};
    return ci + 1u;
}

__host__ __device__ constexpr uint64_t decl_fnv1a_cstr(const char* s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) { h ^= (unsigned char)*s++; h *= 1099511628211ULL; }
    return h;
}

// Remembers the first declaration of the file that can't be compiled; the host reports it.
__device__ __noinline__ static void tu_decl_error(TuEnv& env, const TokenStreamSoA* ts, uint32_t pos, int32_t code) {
    if (tu_was_too_deep(env, false)) return; // it will run again
    const uint32_t len = ts->d_len[pos] ? ts->d_len[pos] : 1u;
    if (env.single_threaded) {
        if (env.init_error_len != 0u) return;
        env.init_error_len = len;
    } else if (atomicCAS(&env.init_error_len, 0u, len) != 0u) return;
    env.init_error_code = code;
    env.init_error_off = ts->d_off[pos];
}

// Job for the body of function sid. A real definition after an `extern inline` one with the attribute
// gnu_inline (C99 6.7.4 has no such thing, GNU C does) takes the place of that one.
static __device__ __noinline__ uint32_t tu_func_job_slot(TuEnv& env, const FuncJob* jobs, uint32_t& n_jobs, uint32_t sid) {
    if (env.syms[sid].has_old_body) {
        env.syms[sid].has_old_body = 0;
        for (uint32_t j = n_jobs; j > 0u; j--) if (jobs[j - 1u].sym_id == sid) return j - 1u;
    }
    return n_jobs++;
}

// Applies the attributes that make another type out of the declared one.
__device__ __noinline__ static uint32_t tu_apply_type_attrs(TuEnv& env, const TokCursor& cur, uint32_t tid, DeclAttrInfo& attr) {
    const uint8_t mode = attr.mode_bytes;
    const uint32_t vec = attr.vector_bytes;
    attr.mode_bytes = 0;
    attr.vector_bytes = 0;
    if (mode != 0) {
        const TypeRec& t = env.types[tid];
        const bool u = t.is_unsigned != 0;
        if (mode & MODE_FLOAT) tid = (mode == (MODE_FLOAT | 4)) ? TID_F32 : (mode == (MODE_FLOAT | 8)) ? TID_F64 : TID_F80;
        else if (!ty_is_int(t)) tu_decl_error(env, cur.ts, cur.pos, ERR_OPERANDS);
        else tid = (mode == 1) ? (u ? TID_U8 : TID_I8) : (mode == 2) ? (u ? TID_U16 : TID_I16) : (mode == 4) ? (u ? TID_U32 : TID_I32) :
                   (mode == 8) ? (u ? TID_U64 : TID_I64) : (u ? TID_U128 : TID_I128);
    }
    if (vec != 0) {
        const TypeRec& t = env.types[tid];
        if ((!ty_is_int(t) && !ty_is_float(t)) || t.kind == TY_BOOL || (vec & (vec - 1u)) != 0u || vec < t.size || vec > 64u) tu_decl_error(env, cur.ts, cur.pos, ERR_VECTOR);
        else tid = tu_make_group(env, TY_VECTOR, tid, vec / t.size);
    }
    return tid;
}

// Puts a thread-local variable into .tdata or .tbss, unless it names a section.
__device__ inline void tu_use_tls_section(TuEnv& env, DeclAttrInfo& attr, bool has_init) {
    if (attr.sec_len != 0) return;
    const char* name = has_init ? ".tdata" : ".tbss";
    const uint32_t len = dev_strlen(name), off = tu_alloc_synth(env, len + 1u);
    if (off == UINT32_MAX) return;
    for (uint32_t i = 0; i <= len; i++) env.synth_names[off + i] = name[i];
    attr.sec_off = 0x80000000u | off;
    attr.sec_len = len;
}

// Skip GNU __attribute__((...)), __extension__, __asm__(...), _Alignas(...)
__device__ inline void skip_gnu_attrs(
    TokCursor& cur, TuEnv& env, uint16_t& flags, uint16_t& align_ov,
    uint32_t* asm_off = nullptr, uint32_t* asm_len = nullptr, DeclAttrInfo* attr = nullptr)
{
    static constexpr uint64_t H_PACKED       = decl_fnv1a_cstr("packed");
    static constexpr uint64_t H_PPACKED      = decl_fnv1a_cstr("__packed__");
    static constexpr uint64_t H_USED         = decl_fnv1a_cstr("used");
    static constexpr uint64_t H_PUSED        = decl_fnv1a_cstr("__used__");
    static constexpr uint64_t H_CTOR         = decl_fnv1a_cstr("constructor");
    static constexpr uint64_t H_PCTOR        = decl_fnv1a_cstr("__constructor__");
    static constexpr uint64_t H_DTOR         = decl_fnv1a_cstr("destructor");
    static constexpr uint64_t H_PDTOR        = decl_fnv1a_cstr("__destructor__");
    static constexpr uint64_t H_ALIGNED      = decl_fnv1a_cstr("aligned");
    static constexpr uint64_t H_PALIGNED     = decl_fnv1a_cstr("__aligned__");
    static constexpr uint64_t H_WEAK         = decl_fnv1a_cstr("weak");
    static constexpr uint64_t H_PWEAK        = decl_fnv1a_cstr("__weak__");
    static constexpr uint64_t H_SECTION      = decl_fnv1a_cstr("section");
    static constexpr uint64_t H_PSECTION     = decl_fnv1a_cstr("__section__");
    static constexpr uint64_t H_ALIAS        = decl_fnv1a_cstr("alias");
    static constexpr uint64_t H_PALIAS       = decl_fnv1a_cstr("__alias__");
    static constexpr uint64_t H_MODE         = decl_fnv1a_cstr("mode");
    static constexpr uint64_t H_PMODE        = decl_fnv1a_cstr("__mode__");
    static constexpr uint64_t H_CLEANUP      = decl_fnv1a_cstr("cleanup");
    static constexpr uint64_t H_PCLEANUP     = decl_fnv1a_cstr("__cleanup__");
    static constexpr uint64_t H_VECTOR       = decl_fnv1a_cstr("vector_size");
    static constexpr uint64_t H_MSABI        = decl_fnv1a_cstr("ms_abi");
    static constexpr uint64_t H_ERROR        = decl_fnv1a_cstr("error");
    static constexpr uint64_t H_PERROR       = decl_fnv1a_cstr("__error__");
    static constexpr uint64_t H_PMSABI       = decl_fnv1a_cstr("__ms_abi__");
    static constexpr uint64_t H_PVECTOR      = decl_fnv1a_cstr("__vector_size__");
    static constexpr uint64_t H_NORETURN     = decl_fnv1a_cstr("noreturn");
    static constexpr uint64_t H_PNORETURN    = decl_fnv1a_cstr("__noreturn__");

    while (cur.pos < cur.end) {
        uint8_t k = cur.kind();
        if (k == TK_EXTENSION || k == TK_NORETURN || k == TK_THREAD) {
            if (k == TK_THREAD) flags |= SF_THREAD;
            if (k == TK_NORETURN) flags |= SF_NORETURN;
            cur.pos++;
            continue;
        }
        if (k == TK_ATTRIBUTE) {
            cur.pos++;
            if (cur.kind() == TK_LPAREN) {
                uint32_t scan = cur.pos;
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                // Hash-filtered scan: 99.9% of attributes reject in 1 register compare (0 d_src loads!)
                for (uint32_t i = scan; i < cur.pos; i++) {
                    if (cur.ts->d_kind[i] == TK_IDENT) {
                        uint64_t h = cur.ts->d_val[i];
                        if (h == H_PACKED || h == H_PPACKED) {
                            flags |= SF_PACKED;
                        } else if (h == H_MSABI || h == H_PMSABI) {
                            flags |= SF_MS_ABI;
                        } else if (h == H_USED || h == H_PUSED) {
                            flags |= SF_USED;
                        } else if (h == H_CTOR || h == H_PCTOR || h == H_DTOR || h == H_PDTOR) {
                            flags |= SF_USED;
                            uint32_t prio = 65535u;
                            if (i + 2 < cur.pos && cur.ts->d_kind[i+1] == TK_LPAREN) {
                                TokCursor pc{cur.ts, i + 2, cur.pos, cur.dscr};
                                prio = (uint32_t)parse_const_expr(pc, env, 0);
                            }
                            if (attr && prio <= 65535u) ((h == H_CTOR || h == H_PCTOR) ? attr->ctor_prio : attr->dtor_prio) = 1u + prio;
                            else tu_decl_error(env, cur.ts, i, ERR_DECL_ATTR);
                        } else if (h == H_VECTOR || h == H_PVECTOR) {
                            TokCursor vc{cur.ts, i + 2, cur.pos, cur.dscr};
                            const int64_t n = parse_const_expr(vc, env, 0);
                            if (attr && n > 0 && n <= 64) attr->vector_bytes = (uint32_t)n;
                            else tu_decl_error(env, cur.ts, i, ERR_VECTOR);
                        } else if (h == H_NORETURN || h == H_PNORETURN) {
                            flags |= SF_NORETURN;
                        } else if (h == H_ERROR || h == H_PERROR) {
                            flags |= SF_ERROR;
                        } else if (h == H_WEAK || h == H_PWEAK) {
                            flags |= SF_WEAK;
                        } else if ((h == H_SECTION || h == H_PSECTION) && attr &&
                                   i + 2 < cur.pos && cur.ts->d_kind[i+1] == TK_LPAREN && cur.ts->d_kind[i+2] == TK_STR) {
                            if (i + 3 < cur.pos && cur.ts->d_kind[i+3] == TK_STR && env.synth_names) {
                                // Concatenate adjacent string literals: e.g. section("__" "fair" "_sched_class") or ".vvar_" "pvclock_page"!
                                uint32_t j = i + 2, tot = 0;
                                while (j < cur.pos && cur.ts->d_kind[j] == TK_STR) {
                                    uint32_t sl = cur.ts->d_len[j];
                                    if (sl >= 2) tot += sl - 2;
                                    j++;
                                }
                                uint32_t dst_off = tu_alloc_synth(env, tot + 1);
                                if (tot > 0 && dst_off != UINT32_MAX) {
                                    uint32_t wp = dst_off;
                                    for (uint32_t k = i + 2; k < j; k++) {
                                        uint32_t so = cur.ts->d_off[k], sl = cur.ts->d_len[k];
                                        if (sl >= 2) {
                                            for (uint32_t c = 0; c < sl - 2; c++) env.synth_names[wp++] = cur.ts->d_src[so + 1 + c];
                                        }
                                    }
                                    env.synth_names[wp] = '\0';
                                    attr->sec_off = 0x80000000u | dst_off;
                                    attr->sec_len = tot;
                                }
                                i = j - 1;
                            } else {
                                uint32_t so = cur.ts->d_off[i+2], sl = cur.ts->d_len[i+2];
                                if (sl >= 2) { attr->sec_off = so + 1; attr->sec_len = sl - 2; }
                            }
                        } else if ((h == H_ALIAS || h == H_PALIAS) && attr &&
                                   i + 2 < cur.pos && cur.ts->d_kind[i+1] == TK_LPAREN && cur.ts->d_kind[i+2] == TK_STR) {
                            if (i + 3 < cur.pos && cur.ts->d_kind[i+3] == TK_STR && env.synth_names) {
                                uint32_t j = i + 2, tot = 0;
                                while (j < cur.pos && cur.ts->d_kind[j] == TK_STR) {
                                    uint32_t sl = cur.ts->d_len[j];
                                    if (sl >= 2) tot += sl - 2;
                                    j++;
                                }
                                uint32_t dst_off = tu_alloc_synth(env, tot + 1);
                                if (tot > 0 && dst_off != UINT32_MAX) {
                                    uint32_t wp = dst_off;
                                    for (uint32_t k = i + 2; k < j; k++) {
                                        uint32_t so = cur.ts->d_off[k], sl = cur.ts->d_len[k];
                                        if (sl >= 2) {
                                            for (uint32_t c = 0; c < sl - 2; c++) env.synth_names[wp++] = cur.ts->d_src[so + 1 + c];
                                        }
                                    }
                                    env.synth_names[wp] = '\0';
                                    attr->alias_off = 0x80000000u | dst_off;
                                    attr->alias_len = tot;
                                }
                                i = j - 1;
                            } else {
                                uint32_t so = cur.ts->d_off[i+2], sl = cur.ts->d_len[i+2];
                                if (sl >= 2) { attr->alias_off = so + 1; attr->alias_len = sl - 2; }
                            }
                        } else if ((h == H_CLEANUP || h == H_PCLEANUP) && attr &&
                                   i + 2 < cur.pos && cur.ts->d_kind[i+1] == TK_LPAREN && cur.ts->d_kind[i+2] == TK_IDENT) {
                            attr->cleanup_hash = cur.ts->d_val[i+2];
                            attr->cleanup_off  = cur.ts->d_off[i+2];
                            attr->cleanup_len  = cur.ts->d_len[i+2];
                        } else if ((h == H_MODE || h == H_PMODE) && attr &&
                                   i + 2 < cur.pos && cur.ts->d_kind[i+1] == TK_LPAREN && cur.ts->d_kind[i+2] == TK_IDENT) {
                            uint64_t mh = cur.ts->d_val[i+2];
                            if (mh == decl_fnv1a_cstr("QI") || mh == decl_fnv1a_cstr("__QI__")) attr->mode_bytes = 1;
                            else if (mh == decl_fnv1a_cstr("HI") || mh == decl_fnv1a_cstr("__HI__")) attr->mode_bytes = 2;
                            else if (mh == decl_fnv1a_cstr("SI") || mh == decl_fnv1a_cstr("__SI__")) attr->mode_bytes = 4;
                            else if (mh == decl_fnv1a_cstr("DI") || mh == decl_fnv1a_cstr("__DI__") || mh == decl_fnv1a_cstr("word") || mh == decl_fnv1a_cstr("__word__") ||
                                     mh == decl_fnv1a_cstr("pointer") || mh == decl_fnv1a_cstr("__pointer__")) attr->mode_bytes = 8;
                            else if (mh == decl_fnv1a_cstr("byte") || mh == decl_fnv1a_cstr("__byte__")) attr->mode_bytes = 1;
                            else if (mh == decl_fnv1a_cstr("TI") || mh == decl_fnv1a_cstr("__TI__")) attr->mode_bytes = 16;
                            else if (mh == decl_fnv1a_cstr("SF") || mh == decl_fnv1a_cstr("__SF__")) attr->mode_bytes = MODE_FLOAT | 4;
                            else if (mh == decl_fnv1a_cstr("DF") || mh == decl_fnv1a_cstr("__DF__")) attr->mode_bytes = MODE_FLOAT | 8;
                            else if (mh == decl_fnv1a_cstr("XF") || mh == decl_fnv1a_cstr("__XF__")) attr->mode_bytes = MODE_FLOAT | 16;
                            else tu_decl_error(env, cur.ts, i, ERR_DECL_ATTR);
                        } else if ((h == H_ALIGNED || h == H_PALIGNED) &&
                                   i + 2 < cur.pos && cur.ts->d_kind[i+1] == TK_LPAREN) {
                            if (cur.ts->d_kind[i+2] == TK_INT && i + 3 < cur.pos && cur.ts->d_kind[i+3] == TK_RPAREN) {
                                uint16_t al = (uint16_t)cur.ts->d_val[i+2];
                                if (al > align_ov) align_ov = al;
                            } else {
                                TokCursor ac{cur.ts, i + 2, cur.pos, cur.dscr};
                                int64_t av = parse_const_expr(ac, env, 0);
                                if (av > 0 && av <= 4096 && (uint16_t)av > align_ov) align_ov = (uint16_t)av;
                            }
                        }
                    }
                }
            }
            continue;
        }
        if (k == TK_ALIGNAS) {
            cur.pos++;
            if (cur.kind() == TK_LPAREN) {
                cur.pos++;
                uint16_t al = (uint16_t)parse_const_expr(cur, env, 0);
                if (al > align_ov) align_ov = al;
                cur.match(TK_RPAREN);
            }
            continue;
        }
        if (k == TK_ASM) {
            cur.pos++;
            while (cur.kind() == TK_VOLATILE || cur.kind() == TK_CONST || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO) cur.pos++;
            if (cur.kind() == TK_LPAREN) {
                if (cur.kind(1) == TK_STR) {
                    if (cur.kind(2) == TK_STR && env.synth_names) {
                        // Concatenate adjacent string literals: e.g. `asm("%" _ASM_DX)` -> `"%rdx"` (Linux get_user/put_user!)
                        uint32_t j = cur.pos + 1, tot = 0;
                        while (j < cur.end && cur.ts->d_kind[j] == TK_STR) {
                            uint32_t sl = cur.ts->d_len[j];
                            if (sl >= 2) tot += sl - 2;
                            j++;
                        }
                        uint32_t dst_off = tu_alloc_synth(env, tot + 1);
                        if (tot > 0 && dst_off != UINT32_MAX) {
                            uint32_t wp = dst_off;
                            for (uint32_t m = cur.pos + 1; m < j; m++) {
                                uint32_t so = cur.ts->d_off[m], sl = cur.ts->d_len[m];
                                if (sl >= 2) {
                                    for (uint32_t c = 0; c < sl - 2; c++) env.synth_names[wp++] = cur.ts->d_src[so + 1 + c];
                                }
                            }
                            env.synth_names[wp] = '\0';
                            uint32_t enc = 0x80000000u | dst_off;
                            if (asm_off && asm_len) { *asm_off = enc; *asm_len = tot; }
                            if (attr) { attr->asm_off = enc; attr->asm_len = tot; }
                        }
                    } else {
                        uint32_t soff = cur.tok_off(1);
                        uint32_t slen = cur.tok_len(1);
                        if (slen >= 2) {
                            if (asm_off && asm_len) { *asm_off = soff + 1; *asm_len = slen - 2; }
                            if (attr) { attr->asm_off = soff + 1; attr->asm_len = slen - 2; }
                        }
                    }
                }
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            }
            continue;
        }
        break;
    }
}

// Puts the address of a constructor or destructor function into .init_array or .fini_array.
__device__ __noinline__ static void tu_add_init_entries(TuEnv& env, const char* src, int32_t sid, const DeclAttrInfo& attr) {
    if (sid < 0) return;
    for (uint32_t fini = 0; fini < 2u; fini++) {
        const uint32_t prio1 = fini ? attr.dtor_prio : attr.ctor_prio;
        if (prio1 == 0u || (env.syms[sid].marks & (SM_INIT_ARRAY << fini)) != 0u) continue;
        env.syms[sid].marks |= (uint8_t)(SM_INIT_ARRAY << fini);
        env.syms[sid].is_referenced |= 1u;
        const uint32_t off = tu_alloc_synth(env, 18u);
        if (off == UINT32_MAX) return;
        char* nm = env.synth_names + off;
        const char* base = fini ? ".fini_array" : ".init_array";
        uint32_t len = 11u;
        for (uint32_t i = 0; i < len; i++) nm[i] = base[i];
        if (prio1 != 65536u) { // .init_array.00101: the linker sorts by the number
            nm[len++] = '.';
            for (uint32_t d = 10000u; d > 0u; d /= 10u) nm[len++] = (char)('0' + (prio1 - 1u) / d % 10u);
        }
        nm[len] = '\0';
        const uint8_t sec = tu_get_or_add_custom_sec(env, src, 0x80000000u | off, len, false, false, false, 8);
        const uint32_t doff = tu_alloc_data(env, 8, 8);
        const uint32_t r = env.num_data_relocs++;
        if (r < env.max_data_relocs) env.data_relocs[r] = {doff, (uint32_t)sid, 0, R_X86_64_64, REL_SYM, sec, 0};
        if (doff + 8u <= env.data_cap) for (uint32_t b = 0; b < 8u; b++) env.data[doff + b] = 0;
        tu_upsert_cdata_item(env, UINT32_MAX, doff, 8, 8, sec, true);
    }
}

static constexpr uint64_t H_ATOMIC = decl_fnv1a_cstr("_Atomic");

// Check if current token starts a type specifier / qualifier / storage class
__device__ inline bool is_type_start(const TokCursor& cur, const TuEnv& env, const LocalTypedefTable* ltabs = nullptr) {
    uint8_t k = cur.kind();
    // __extension__ can start an expression as well as a type.
    if (k == TK_EXTENSION) {
        TokCursor next = cur;
        while (next.pos < next.end && next.kind() == TK_EXTENSION) next.pos++;
        return is_type_start(next, env, ltabs);
    }
    switch (k) {
        case TK_VOID: case TK_BOOL: case TK_CHAR_KW: case TK_SHORT: case TK_INT_KW:
        case TK_LONG: case TK_FLOAT_KW: case TK_DOUBLE: case TK_SIGNED: case TK_UNSIGNED:
        case TK_STRUCT: case TK_UNION: case TK_ENUM: case TK_CONST: case TK_VOLATILE:
        case TK_RESTRICT: case TK_STATIC: case TK_EXTERN: case TK_TYPEDEF: case TK_AUTO:
        case TK_REGISTER: case TK_INLINE: case TK_ATTRIBUTE:
        case TK_TYPEOF: case TK_ALIGNAS: case TK_NORETURN: case TK_THREAD:
        case TK_BUILTIN_VA_LIST: case TK_INT128: case TK_FLOAT32: case TK_FLOAT64:
        case TK_FLOAT32X: case TK_FLOAT64X: case TK_COMPLEX:
            return true;
        case TK_IDENT: {
            uint64_t ih = cur.tok_val();
            if (ih == decl_fnv1a_cstr("__seg_gs") || ih == decl_fnv1a_cstr("__seg_fs") || ih == H_ATOMIC) return true;
            if (ltabs) {
                // A local name hides a typedef of the same name.
                const int32_t li = ltabs->find_local_var(cur.ts->d_src, ih, cur.tok_str(), cur.tok_len());
                if (li >= 0) return ltabs->locals[li].kind == 2;
                if (ltabs->find(cur.ts->d_src, ih, cur.tok_str(), cur.tok_len()) >= 0) return true;
            }
            uint32_t td_tid = 0;
            return tu_lookup_typedef_tid(env, cur.ts->d_src, ih, cur.tok_str(), cur.tok_len(), td_tid);
        }
        default:
            return false;
    }
}

static __device__ __noinline__ int64_t eval_const_expr_lt(
    TokCursor& cur, TuEnv& env, const LocalTypedefTable* ltabs, int depth);

// True if the tokens [s, e) are a null pointer constant, `(void *)0` (C99 6.3.2.3p3). In `c ? a : b` such
// a side takes the pointer type of the other one, while any other `void *` makes the result `void *`.
static __device__ __noinline__ bool is_null_pointer_constant(const TokCursor& cur, TuEnv& env, const LocalTypedefTable* ltabs, uint32_t s, uint32_t e);

static __device__ __noinline__ uint32_t resolve_expr_type_id(TokCursor tc, TuEnv& env, const LocalTypedefTable* ltabs, int depth);

// Parses the declaration of a function whose type nobody needed so far.
static __device__ __noinline__ void parse_deferred_func(TuEnv& env, const TokCursor& cur, uint32_t sid, int depth) {
    if (env.syms[sid].kind != SYM_FUNC || !cur.dscr) return;
    DeclScratchHdr* dsh = (DeclScratchHdr*)cur.dscr;
    if (dsh->deferred_arr) {
        uint32_t didx = (uint32_t)env.syms[sid].val;
        const DeferredFuncDecl& df = dsh->deferred_arr[didx];
        FuncParamRec local_fp[24];
        DeclScratchHdr fdsh{};
        fdsh.pbuf         = dsh->pbuf ? dsh->pbuf : local_fp;
        fdsh.param_cap    = dsh->pbuf ? dsh->param_cap : 24u;
        fdsh.param_sp     = dsh->pbuf ? dsh->param_sp : 0u;
        fdsh.fbuf         = dsh->fbuf;
        fdsh.field_cap    = dsh->field_cap;
        fdsh.field_sp     = dsh->field_sp;
        fdsh.deferred_arr = dsh->deferred_arr;
        fdsh.deferred_structs     = dsh->deferred_structs;
        fdsh.deferred_struct_cnt  = dsh->deferred_struct_cnt;
        fdsh.max_deferred_structs = dsh->max_deferred_structs;
        fdsh.cur_tu_id    = dsh->cur_tu_id;
        fdsh.is_hdr_only  = 1u;
        TokCursor fcur{cur.ts, df.start_pos, df.end_pos, &fdsh};
        uint16_t ff = 0, fa = 0;
        DeclAttrInfo fa_info{};
        uint32_t fbase = parse_type_specifiers(fcur, env, ff, fa, depth + 1, nullptr, &fa_info);
        uint32_t fnt = UINT32_MAX;
        uint32_t ftid = parse_declarator(fcur, env, fbase, fnt, false, depth + 1);
        if (!env.single_threaded) __threadfence(); // the type has to be there before its number: see ExprTyper::function_type()
        *(volatile uint32_t*)&env.syms[sid].type_id = ftid;
        if (env.types[ftid].kind != TY_FUNC) env.syms[sid].kind = SYM_VAR; // `extern typeof(*...) name;`
        tu_hot_update_sym(env, env.syms[sid].name_hash, env.syms[sid].name_len, sid, env.syms[sid].kind, ftid);
    }
}

// ============================================================
// Constant Integer Expression Evaluator (for enums, array sizes, bitfields, case labels)
// ============================================================
template <class F>
__device__ __forceinline__ uint32_t for_each_str_char(TokCursor& cur, uint32_t elem_size, F&& f);
__device__ __noinline__ static uint32_t str_elem_tid(const TokCursor& cur);

__device__ __forceinline__ bool is_func_name(uint64_t h, const char* s, uint32_t len) {
    constexpr uint64_t H_FUNC = decl_fnv1a_cstr("__func__"), H_FN = decl_fnv1a_cstr("__FUNCTION__"), H_PFN = decl_fnv1a_cstr("__PRETTY_FUNCTION__");
    return (h == H_FUNC && dev_streq_cstr(s, len, "__func__")) || (h == H_FN && dev_streq_cstr(s, len, "__FUNCTION__")) || (h == H_PFN && dev_streq_cstr(s, len, "__PRETTY_FUNCTION__"));
}
// Offset in .rodata of a function's name, for __func__.
static __device__ __noinline__ uint32_t tu_func_name(TuEnv& env, const char* d_src, uint32_t sid) {
    const SymRec& fs = env.syms[sid];
    const char* name = tu_str_ptr(env, d_src, fs.name_off);
    const uint32_t off = tu_alloc_rodata(env, fs.name_len + 1, 1);
    for (uint32_t i = 0; i <= fs.name_len && off + i < env.rodata_cap; i++) env.rodata[off + i] = i < fs.name_len ? (uint8_t)name[i] : 0;
    return off;
}

// `__builtin_strcmp("a", "b")` of two short string constants, with the cursor at the name. Moves past it if so.
// Linux tells operators apart with it that a macro gets as strings.
static __device__ __noinline__ bool const_strcmp(TokCursor& cur, int64_t& out);
__device__ __forceinline__ bool is_strcmp_name(const TokCursor& cur, uint32_t p) {
    return cur.vals[p] == decl_fnv1a_cstr("__builtin_strcmp") && cur.kinds[p] == TK_IDENT && dev_streq_cstr(cur.src + cur.offs[p], cur.lens[p], "__builtin_strcmp");
}

// Type of the unary expression at the cursor, which moves past it. UINT32_MAX if it can't be told.
static __device__ __noinline__ uint32_t type_of_unary(TokCursor& cur, TuEnv& env, const LocalTypedefTable* ltabs, int depth);
// Whether the `(...)` that ends at `end` is only the start of a longer operand of sizeof: `sizeof (p)->m`.
__device__ __forceinline__ bool continues_operand(const TokCursor& cur, uint32_t end) {
    const uint8_t k = end < cur.end ? __ldg(cur.kinds + end) : (uint8_t)TK_EOF;
    return k == TK_ARROW || k == TK_DOT || k == TK_LBRACK || k == TK_LPAREN || k == TK_INC || k == TK_DEC;
}

// Value of an integer constant expression that has floating-point constants in it.
static __device__ __noinline__ int64_t eval_with_floats(TokCursor& cur, TuEnv& env, const LocalTypedefTable* ltabs, bool& failed, uint8_t& ct);

// True for an arithmetic constant with a floating-point constant in it. out_val is its value as an integer.
static __device__ __noinline__ bool has_constant_float(const TokCursor& cur, TuEnv& env, const LocalTypedefTable* ltabs, uint32_t s, uint32_t e, int64_t& out_val);

struct ConstEval {
    TokCursor& cur;
    TuEnv&     env;
    int        depth;
    const LocalTypedefTable* ltabs = nullptr;
    bool       failed = false;
    uint8_t    last_ct = 0; // 0=I32, 1=U32, 2=I64, 3=U64
    bool       inside = false;    // of eval_cond()
    bool       saw_float = false; // this only computes with integers, so eval_with_floats() has to do it

    __device__ static __forceinline__ uint8_t ce_int_lit_ct(uint64_t uv, uint16_t fl) {
        bool is_u = (fl & TF_UNSIGNED) != 0;
        bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0;
        if (is_l) return is_u ? 3 : 2;
        if (is_u) return (uv > 0xFFFFFFFFULL) ? 3 : 1;
        if (uv > 0x7FFFFFFFULL) {
            if (uv > 0xFFFFFFFFULL || !(fl & TF_HEX)) return (uv > 0x7FFFFFFFFFFFFFFFULL) ? 3 : 2;
            return 1;
        }
        return 0;
    }

    // Type of an enum constant: int if it fits, otherwise one that does, as in GNU C.
    __device__ static __forceinline__ uint8_t ce_enum_ct(int64_t ev, uint32_t tid = TID_I32) {
        if (tid == TID_U64) return 3;
        if (ev >= -2147483648LL && ev <= 2147483647LL) return 0;
        if (ev < 0) return 2;
        return (ev <= 0xFFFFFFFFLL) ? 1 : 3;
    }
    __device__ static __forceinline__ uint32_t enum_const_tid(int64_t ev, bool is_u64) {
        static constexpr uint32_t types[4] = {TID_I32, TID_U32, TID_I64, TID_U64};
        return types[ce_enum_ct(ev, is_u64 ? TID_U64 : TID_I32)];
    }

    // The value of an integer literal, maybe with a minus. is_large: it is above INT64_MAX, so v is negative.
    __device__ static __forceinline__ int64_t literal(uint64_t uv, uint16_t flags, bool minus, bool& is_large) {
        uint8_t ct = ce_int_lit_ct(uv, flags);
        int64_t v = (int64_t)uv;
        if (minus) ce_apply_unary(31, v, ct);
        is_large = v < 0 && ct == 3;
        return v;
    }

    // Asks for a rerun with a larger stack when this one runs out.
    __device__ __noinline__ bool too_deep() {
        if (!gpu_stack_low(env.stack_bytes)) return false;
        tu_too_deep(env);
        failed = true;
        return true;
    }

    __device__ static __forceinline__ uint8_t ce_type_ct(const TypeRec& t) {
        if (t.size < 4) return 0;
        return (uint8_t)((t.size >= 8 ? 2 : 0) + (t.is_unsigned ? 1 : 0));
    }

    __device__ static __forceinline__ void ce_apply_unary(uint8_t o, int64_t& v, uint8_t& ct) {
        switch (o) {
            case 30: break;
            case 31:
                if (ct == 0) v = (int64_t)(int32_t)(-(uint32_t)v);
                else if (ct == 1) v = (int64_t)(uint32_t)(-(uint32_t)v);
                else v = (int64_t)(-(uint64_t)v);
                break;
            case 32:
                if (ct == 0) v = (int64_t)(int32_t)(~(uint32_t)v);
                else if (ct == 1) v = (int64_t)(uint32_t)(~(uint32_t)v);
                else v = ~v;
                break;
            case 33: v = (v == 0) ? 1 : 0; ct = 0; break;
            case 34: v = (v != 0) ? 1 : 0; ct = 0; break;
            case 35: v = (int8_t)v;  ct = 0; break;
            case 36: v = (uint8_t)v; ct = 0; break;
            case 37: v = (int16_t)v; ct = 0; break;
            case 38: v = (uint16_t)v; ct = 0; break;
            case 39: v = (int32_t)v; ct = 0; break;
            case 40: v = (uint32_t)v; ct = 1; break;
            case 41: ct = 2; break;
            case 42: ct = 3; break;
        }
    }

    __device__ static __forceinline__ void ce_apply_binary(uint8_t o, int64_t& lhs, uint8_t& lct, int64_t rhs, uint8_t rct) {
        if (o == 7) { // <<
            if (lct == 0) lhs = (int64_t)(int32_t)((uint32_t)lhs << (rhs & 31));
            else if (lct == 1) lhs = (int64_t)(uint32_t)((uint32_t)lhs << (rhs & 31));
            else lhs = (int64_t)((uint64_t)lhs << (rhs & 63));
            return;
        }
        if (o == 8) { // >>
            if (lct == 0) lhs = (int64_t)((int32_t)lhs >> (rhs & 31));
            else if (lct == 1) lhs = (int64_t)((uint32_t)lhs >> (rhs & 31));
            else if (lct == 2) lhs = lhs >> (rhs & 63);
            else lhs = (int64_t)((uint64_t)lhs >> (rhs & 63));
            return;
        }
        if (o == 18) { lhs = (lhs && rhs) ? 1 : 0; lct = 0; return; }
        if (o == 19) { lhs = (lhs || rhs) ? 1 : 0; lct = 0; return; }
        uint8_t ct = (lct > rct) ? lct : rct;
        if (o == 2 || o == 5 || o == 6 || o == 15 || o == 16 || o == 17) {
            uint64_t ul = (uint64_t)lhs, ur = (uint64_t)rhs, r = 0;
            switch (o) {
                case 2:  r = ul * ur; break;
                case 5:  r = ul + ur; break;
                case 6:  r = ul - ur; break;
                case 15: r = ul & ur; break;
                case 16: r = ul ^ ur; break;
                case 17: r = ul | ur; break;
            }
            if (ct == 0) lhs = (int64_t)(int32_t)r;
            else if (ct == 1) lhs = (int64_t)(uint32_t)r;
            else lhs = (int64_t)r;
            lct = ct;
            return;
        }
        if (o == 3 || o == 4) { // / %
            bool is_div = (o == 3);
            if (ct == 0) {
                int32_t l = (int32_t)lhs, r = (int32_t)rhs;
                if (!r) lhs = 0;
                else if (l == (-2147483647 - 1) && r == -1) lhs = is_div ? (-2147483647LL - 1LL) : 0;
                else lhs = is_div ? (int64_t)(l / r) : (int64_t)(l % r);
            } else if (ct == 1) {
                uint32_t l = (uint32_t)lhs, r = (uint32_t)rhs;
                lhs = r ? (int64_t)(is_div ? (l / r) : (l % r)) : 0;
            } else if (ct == 2) {
                int64_t l = lhs, r = rhs;
                if (!r) lhs = 0;
                else if (l == (-9223372036854775807LL - 1LL) && r == -1) lhs = is_div ? (-9223372036854775807LL - 1LL) : 0;
                else lhs = is_div ? (l / r) : (l % r);
            } else {
                uint64_t l = (uint64_t)lhs, r = (uint64_t)rhs;
                lhs = r ? (int64_t)(is_div ? (l / r) : (l % r)) : 0;
            }
            lct = ct;
            return;
        }
        // Comparisons 9..14: < <= > >= == !=
        bool res = false;
        if (ct == 0) {
            int32_t l = (int32_t)lhs, r = (int32_t)rhs;
            switch (o) { case 9: res=l<r; break; case 10: res=l<=r; break; case 11: res=l>r; break; case 12: res=l>=r; break; case 13: res=l==r; break; case 14: res=l!=r; break; }
        } else if (ct == 1) {
            uint32_t l = (uint32_t)lhs, r = (uint32_t)rhs;
            switch (o) { case 9: res=l<r; break; case 10: res=l<=r; break; case 11: res=l>r; break; case 12: res=l>=r; break; case 13: res=l==r; break; case 14: res=l!=r; break; }
        } else if (ct == 2) {
            int64_t l = lhs, r = rhs;
            switch (o) { case 9: res=l<r; break; case 10: res=l<=r; break; case 11: res=l>r; break; case 12: res=l>=r; break; case 13: res=l==r; break; case 14: res=l!=r; break; }
        } else {
            uint64_t l = (uint64_t)lhs, r = (uint64_t)rhs;
            switch (o) { case 9: res=l<r; break; case 10: res=l<=r; break; case 11: res=l>r; break; case 12: res=l>=r; break; case 13: res=l==r; break; case 14: res=l!=r; break; }
        }
        lhs = res ? 1 : 0;
        lct = 0;
    }

    // Is the token p inside of parentheses with a `?:`, `&&` or `||`? Only then it can be in a branch that is not taken.
    __device__ __noinline__ bool in_choice(uint32_t from, uint32_t to, uint32_t p) const {
        uint32_t open = p;
        int depth = 0;
        for (uint32_t q = from; q < p; q++) {
            const uint8_t k = cur.kinds[q];
            if (k == TK_LPAREN && depth++ == 0) open = q;
            else if (k == TK_RPAREN && depth) depth--;
        }
        if (!depth) return false;
        depth = 0;
        for (uint32_t q = open; q < to; q++) {
            const uint8_t k = cur.kinds[q];
            if (k == TK_QUEST || k == TK_LOR || k == TK_LAND) return true;
            if (k == TK_LPAREN) depth++;
            else if (k == TK_RPAREN && --depth == 0) return false;
        }
        return false;
    }
    __device__ __noinline__ bool check_const_p_range(uint32_t arg_s, uint32_t arg_e, int cdep, int64_t* out_val = nullptr) {
        if (cdep > 48 || arg_s >= arg_e || arg_e - arg_s > 16384) return false;
        while (arg_s + 1 < arg_e && cur.kinds[arg_s] == TK_LPAREN && cur.kinds[arg_e - 1] == TK_RPAREN) {
            int d = 0; bool enc = true;
            for (uint32_t p = arg_s; p < arg_e - 1; p++) {
                if (cur.kinds[p] == TK_LPAREN) d++;
                else if (cur.kinds[p] == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
            }
            if (enc) { arg_s++; arg_e--; } else break;
        }
        // Single fused scan for top-level `?:`, `||`, `&&`
        uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
        uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
        bool choices = false; // anywhere, also in parentheses
        {
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = arg_s; p < arg_e; p++) {
                uint8_t tk = cur.kinds[p];
                if (tk == TK_QUEST || tk == TK_LOR || tk == TK_LAND) choices = true;
                if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (tk == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                    else if (tk == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                    else if (tk == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                    else if (tk == TK_LAND && first_land == UINT32_MAX) first_land = p;
                }
            }
        }
        // Top-level ternary `C ? T : F`: evaluate C if constant and inspect ONLY the taken branch!
        if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
            int64_t cv = 0;
            if (!check_const_p_range(arg_s, qpos, cdep + 1, &cv)) return false;
            if (cv != 0) {
                if (qpos + 1 == cpos) { if (out_val) *out_val = cv; return true; }
                return check_const_p_range(qpos + 1, cpos, cdep + 1, out_val);
            }
            return check_const_p_range(cpos + 1, arg_e, cdep + 1, out_val);
        }
        // Top-level short-circuit `||` / `&&` (ITERATIVE O(N) over all segments — avoids O(K^2) on 24-way cpu_feature_enabled!)
        if (first_lor != UINT32_MAX || first_land != UINT32_MAX) {
            uint8_t want = (first_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
            uint32_t seg_s = arg_s;
            uint32_t p = (want == TK_LOR) ? first_lor : first_land;
            bool all_const = true, all_pure = true;
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0;
                if (check_const_p_range(seg_s, p, cdep + 1, &sv)) {
                    if (want == TK_LOR && sv != 0 && all_pure) { if (out_val) *out_val = 1; return true; }
                    if (want == TK_LAND && sv == 0 && all_pure) { if (out_val) *out_val = 0; return true; }
                } else {
                    all_const = false;
                    if (all_pure) {
                        for (uint32_t q = seg_s; q < p; q++) {
                            uint8_t qk = cur.kinds[q];
                            if (qk == TK_INC || qk == TK_DEC || qk == TK_ASM || qk == TK_LBRACE ||
                                (qk >= TK_ASSIGN && qk <= TK_OR_ASSIGN) ||
                                (qk == TK_IDENT && q + 1 < p && cur.kinds[q + 1] == TK_LPAREN)) { all_pure = false; break; }
                        }
                    }
                    if (!all_pure) return false;
                }
                if (p >= arg_e) {
                    if (!all_const) return false;
                    if (out_val) *out_val = (want == TK_LOR) ? 0 : 1;
                    return true;
                }
                seg_s = p + 1; p = seg_s;
                while (p < arg_e) {
                    uint8_t tk = cur.kinds[p];
                    if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                    else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                    else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                    p++;
                }
            }
        }
        // Top-level bitwise `& 0` (e.g. `inode->i_flags & S_DAX` when S_DAX == 0 -> 0!)
        {
            int pd = 0, bd = 0, sd = 0;
            for (uint32_t p = arg_s; p < arg_e; p++) {
                uint8_t tk = cur.kinds[p];
                if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0 && tk == TK_AMP && p > arg_s) {
                    uint8_t pk = cur.kinds[p - 1];
                    if (pk != TK_IDENT && pk != TK_INT && pk != TK_CHAR && pk != TK_RPAREN &&
                        pk != TK_RBRACK && pk != TK_RBRACE && pk != TK_INC && pk != TK_DEC) continue;
                    int64_t rv = 0;
                    if (check_const_p_range(p + 1, arg_e, cdep + 1, &rv) && rv == 0) {
                        bool lhs_pure = true;
                        for (uint32_t q = arg_s; q < p; q++) {
                            uint8_t qk = cur.kinds[q];
                            if (qk == TK_INC || qk == TK_DEC || qk == TK_ASM || qk == TK_LBRACE ||
                                (qk >= TK_ASSIGN && qk <= TK_OR_ASSIGN) ||
                                (qk == TK_IDENT && q + 1 < p && cur.kinds[q + 1] == TK_LPAREN)) { lhs_pure = false; break; }
                        }
                        if (lhs_pure) { if (out_val) *out_val = 0; return true; }
                    }
                }
            }
        }
        if (arg_s + 1 < arg_e && cur.kinds[arg_s] == TK_BANG) {
            int64_t iv = 0;
            if (check_const_p_range(arg_s + 1, arg_e, cdep + 1, &iv)) {
                if (out_val) *out_val = (iv == 0) ? 1 : 0;
                return true;
            }
            return false;
        }
        // What isn't constant can still be in a branch that is not taken, as in `(1 ? 3 : f()) + 1`. Then each part in parentheses
        // that has a choice in it is looked at on its own, which takes longer.
        bool skip_unused = false;
        auto once_more = [&](uint32_t& p) {
            if (skip_unused || !choices || !in_choice(arg_s, arg_e, p)) return false;
            skip_unused = true;
            p = arg_s - 1u; // the loop adds one
            return true;
        };
        for (uint32_t p = arg_s; p < arg_e; p++) {
            uint8_t tk = cur.kinds[p];
            if (skip_unused && tk == TK_LPAREN) {
                uint32_t close = p;
                bool choice = false;
                for (int d = 0; close < arg_e; close++) {
                    const uint8_t k = cur.kinds[close];
                    if (k == TK_LPAREN) d++;
                    else if (k == TK_RPAREN) { if (--d == 0) break; }
                    else if (d == 1 && (k == TK_QUEST || k == TK_LOR || k == TK_LAND)) choice = true;
                }
                if (choice && close < arg_e) {
                    if (!check_const_p_range(p + 1u, close, cdep + 1)) return false;
                    p = close;
                    continue;
                }
            }
            if (tk == TK_IDENT) {
                if (is_strcmp_name(cur, p)) {
                    TokCursor call{cur.ts, p, arg_e, cur.dscr};
                    int64_t v = 0;
                    if (const_strcmp(call, v)) { p = call.pos - 1; continue; }
                }
                if (ltabs) {
                    int32_t li = ltabs->find_local_var(cur.src, cur.vals[p], cur.src + cur.offs[p], cur.lens[p]);
                    if (li >= 0) {
                        if (ltabs->locals[li].kind == 3 || ltabs->locals[li].kind == 2 ||
                            (ltabs->locals[li].kind == 0 && ltabs->locals[li].known_kind == 1)) continue;
                        { if (!once_more(p)) return false; continue; }
                    }
                }
                int32_t sid = tu_find_sym(env, cur.src, env.sym_hash, cur.vals[p], cur.src + cur.offs[p], cur.lens[p]);
                if (sid >= 0 && (env.syms[sid].kind == SYM_ENUMVAL || env.syms[sid].kind == SYM_TYPEDEF)) continue;
                if (sid >= 0 && env.syms[sid].kind == SYM_FUNC && env.syms[sid].is_inline_asm == 2 &&
                    p + 1 < arg_e && cur.kinds[p + 1] == TK_LPAREN) {
                    int d = 1; p += 2;
                    while (p < arg_e && d > 0) { if (cur.kinds[p] == TK_LPAREN) d++; else if (cur.kinds[p] == TK_RPAREN) d--; p++; }
                    p--; continue;
                }
                if (p + 1 < arg_e && cur.kinds[p + 1] == TK_LPAREN) {
                    uint64_t bh = cur.vals[p];
                    if (bh == decl_fnv1a_cstr("__builtin_bswap16") ||
                        bh == decl_fnv1a_cstr("__builtin_bswap32") ||
                        bh == decl_fnv1a_cstr("__builtin_bswap64") ||
                        bh == decl_fnv1a_cstr("__builtin_expect")  ||
                        bh == decl_fnv1a_cstr("__builtin_clz")     ||
                        bh == decl_fnv1a_cstr("__builtin_clzl")    ||
                        bh == decl_fnv1a_cstr("__builtin_clzll")   ||
                        bh == decl_fnv1a_cstr("__builtin_ctz")     ||
                        bh == decl_fnv1a_cstr("__builtin_ctzl")    ||
                        bh == decl_fnv1a_cstr("__builtin_ctzll")   ||
                        bh == decl_fnv1a_cstr("__builtin_popcount") ||
                        bh == decl_fnv1a_cstr("__builtin_popcountll")) {
                        continue;
                    }
                }
                { if (!once_more(p)) return false; continue; }
            } else if (tk == TK_SIZEOF || tk == TK_ALIGNOF || tk == TK_BUILTIN_OFFSETOF ||
                       tk == TK_BUILTIN_TYPES_COMPAT || tk == TK_BUILTIN_CONSTANT_P || tk == TK_TYPEOF) {
                if (p + 1 < arg_e && cur.kinds[p + 1] == TK_LPAREN) {
                    int d = 1; p += 2;
                    while (p < arg_e && d > 0) {
                        if (cur.kinds[p] == TK_LPAREN) d++;
                        else if (cur.kinds[p] == TK_RPAREN) d--;
                        p++;
                    }
                    p--;
                }
            } else if (tk == TK_STR || tk == TK_INC || tk == TK_DEC || tk == TK_ARROW || tk == TK_DOT ||
                       tk == TK_LBRACK || tk == TK_LBRACE || (tk >= TK_ASSIGN && tk <= TK_OR_ASSIGN)) {
                { if (!once_more(p)) return false; continue; }
            }
        }
        if (out_val && has_constant_float(cur, env, ltabs, arg_s, arg_e, *out_val)) return true;
        if (out_val) {
            TokCursor ec{cur.ts, arg_s, arg_e, cur.dscr};
            ConstEval cev{ec, env, depth + 1, ltabs};
            *out_val = cev.eval_cond();
            if (ec.pos != arg_e || cev.failed) return false;
        }
        return true;
    }

    __device__ int64_t eval_primary() {
        if (too_deep()) { last_ct = 0; return 0; }
        uint8_t k = cur.kind();
        if (k == TK_INT) {
            uint64_t uv = cur.tok_val();
            uint16_t fl = cur.tok_flags();
            cur.pos++;
            last_ct = ce_int_lit_ct(uv, fl);
            return (int64_t)uv;
        }
        if (k == TK_CHAR) {
            int64_t v = (int64_t)cur.tok_val();
            cur.pos++;
            last_ct = 0;
            return v;
        }
        if (k == TK_FLOAT) {
            saw_float = true;
            cur.pos++;
            last_ct = 2;
            return 1;
        }
        if (k == TK_IDENT) {
            const uint32_t name_pos = cur.pos;
            if (ltabs) {
                int32_t li = ltabs->find_local_var(cur.src, cur.tok_val(), cur.tok_str(), cur.tok_len());
                if (li >= 0 && (ltabs->locals[li].kind == 3 ||
                    (ltabs->locals[li].kind == 0 && ltabs->locals[li].known_kind == 1))) {
                    cur.pos++;
                    int64_t ev = ltabs->locals[li].enum_val;
                    last_ct = (ltabs->locals[li].kind == 3) ? ce_enum_ct(ev, ltabs->locals[li].type_id) : ce_type_ct(env.types[ltabs->locals[li].type_id]);
                    return ev;
                }
            }
            uint64_t ih = cur.tok_val();
            int32_t sid = tu_find_sym(env, cur.ts->d_src, env.sym_hash, ih, cur.tok_str(), cur.tok_len());
            cur.pos++;
            if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) {
                int64_t ev = env.syms[sid].val;
                last_ct = ce_enum_ct(ev, env.syms[sid].type_id);
                return ev;
            }
            if (sid >= 0 && env.syms[sid].kind == SYM_FUNC && env.syms[sid].is_inline_asm == 2 && cur.kind() == TK_LPAREN) {
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                last_ct = 2;
                return (int64_t)((uint64_t)env.syms[sid].body_start | ((uint64_t)env.syms[sid].body_end << 32));
            }
            if (is_strcmp_name(cur, name_pos)) {
                TokCursor call{cur.ts, name_pos, cur.end, cur.dscr};
                int64_t v = 0;
                if (const_strcmp(call, v)) { cur.pos = call.pos; last_ct = 0; return v; }
            }
            failed = true;
            // Consume call args on dead-branch calls (e.g. `__builtin_constant_p(1) ? ... : __fswab16(1)`)!
            if (cur.kind() == TK_LPAREN) {
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            }
            last_ct = 0;
            return 0;
        }
        if (k == TK_LPAREN) {
            cur.pos++;
            if (is_type_start(cur, env, ltabs)) {
                uint32_t cast_tid = parse_type_name(cur, env, depth + 1, ltabs);
                cur.match(TK_RPAREN);
                int64_t v = eval_unary();
                const TypeRec& t = env.types[cast_tid];
                if (t.kind == TY_BOOL)      { last_ct = 0; return v != 0 ? 1 : 0; }
                if (t.kind == TY_I8)        { last_ct = 0; return (int8_t)v; }
                if (t.kind == TY_U8)        { last_ct = 0; return (uint8_t)v; }
                if (t.kind == TY_I16)       { last_ct = 0; return (int16_t)v; }
                if (t.kind == TY_U16)       { last_ct = 0; return (uint16_t)v; }
                if (t.kind == TY_I32)       { last_ct = 0; return (int32_t)v; }
                if (t.kind == TY_U32)       { last_ct = 1; return (uint32_t)v; }
                if (t.kind == TY_I64)       { last_ct = 2; return v; }
                if (t.kind == TY_U64 || t.kind == TY_PTR) { last_ct = 3; return v; }
                if (t.kind == TY_ENUM) {
                    last_ct = ce_type_ct(t);
                    if (t.size >= 8) return v;
                    if (t.size == 1) return t.is_unsigned ? (int64_t)(uint8_t)v : (int64_t)(int8_t)v;
                    if (t.size == 2) return t.is_unsigned ? (int64_t)(uint16_t)v : (int64_t)(int16_t)v;
                    return t.is_unsigned ? (int64_t)(uint32_t)v : (int64_t)(int32_t)v;
                }
                if (ty_is_wide(t)) failed = true; // 64 bits are not enough to compute with it
                last_ct = 2;
                return v;
            }
            int64_t v = eval_cond();
            cur.match(TK_RPAREN);
            return v;
        }
        if (k == TK_SIZEOF || k == TK_ALIGNOF) {
            bool is_al = (k == TK_ALIGNOF);
            cur.pos++;
            last_ct = 3; // size_t = unsigned long
            bool whole = cur.kind() != TK_LPAREN && cur.kind() != TK_STR && !(cur.kind() == TK_IDENT && !continues_operand(cur, cur.pos + 1u));
            if (cur.kind() == TK_LPAREN) {
                TokCursor after = cur;
                after.skip_balanced(TK_LPAREN, TK_RPAREN);
                if (continues_operand(cur, after.pos)) {
                    TokCursor in{cur.ts, cur.pos + 1u, cur.end, cur.dscr};
                    whole = !is_type_start(in, env, ltabs);
                }
            }
            if (whole) {
                const uint32_t tid = type_of_unary(cur, env, ltabs, depth + 1);
                if (tid == UINT32_MAX) { failed = true; return 8; }
                ensure_type_complete(env, cur.ts, tid, cur.dscr, 0);
                const TypeRec& t = env.types[tid];
                if ((ty_is_record(t) && !t.is_complete) || (t.is_vla && !is_al)) failed = true;
                return is_al ? t.align : ty_sizeof(t);
            }
            if (cur.kind() == TK_LPAREN) {
                uint32_t save = cur.pos;
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                uint32_t end_p = (cur.pos > save) ? (cur.pos - 1) : save;
                // O(1) fast path for Linux `BUILD_BUG_ON_ZERO(e)` == `sizeof(struct { int : (-!!(e)); })` == 0!
                if (!is_al && save + 7 < end_p &&
                    cur.kinds[save + 1] == TK_STRUCT && cur.kinds[save + 2] == TK_LBRACE &&
                    cur.kinds[save + 3] == TK_INT_KW && cur.kinds[save + 4] == TK_COLON &&
                    cur.kinds[save + 5] == TK_LPAREN && cur.kinds[save + 6] == TK_MINUS &&
                    cur.kinds[end_p - 1] == TK_RBRACE) {
                    return 0;
                }
                TokCursor tc{cur.ts, save + 1, end_p, cur.dscr};
                uint32_t tid = resolve_expr_type_id(tc, env, ltabs, depth + 1);
                if (tid != UINT32_MAX) {
                    ensure_type_complete(env, cur.ts, tid, cur.dscr, 0);
                    if (ty_is_record(env.types[tid]) && !env.types[tid].is_complete) failed = true;
                    if (env.types[tid].is_vla && !is_al) failed = true;
                    return is_al ? env.types[tid].align : ty_sizeof(env.types[tid]);
                }
                failed = true;
                return 8;
            }
            if (cur.kind() == TK_IDENT) {
                if (ltabs) {
                    int32_t li = ltabs->find_local_var(cur.src, cur.tok_val(), cur.tok_str(), cur.tok_len());
                    if (li >= 0) {
                        uint32_t tid = ltabs->locals[li].type_id;
                        cur.pos++;
                        ensure_type_complete(env, cur.ts, tid, cur.dscr, 0);
                        if (env.types[tid].is_vla && !is_al) failed = true;
                        return is_al ? env.types[tid].align : env.types[tid].size;
                    }
                }
                int32_t sid = tu_find_sym(env, cur.ts->d_src, env.sym_hash, cur.tok_val(), cur.tok_str(), cur.tok_len());
                cur.pos++;
                if (sid >= 0) {
                    uint32_t stid = env.syms[sid].type_id;
                    ensure_type_complete(env, cur.ts, stid, cur.dscr, 0);
                    return is_al ? env.types[stid].align : env.types[stid].size;
                }
            } else if (cur.kind() == TK_STR) {
                const uint32_t size = env.types[str_elem_tid(cur)].size;
                return (int64_t)((for_each_str_char(cur, size, [](uint32_t, uint32_t) {}) + 1u) * size);
            } else {
                cur.pos++;
            }
            failed = true;
            return 4;
        }
        if (k == TK_BUILTIN_OFFSETOF) {
            cur.pos++;
            cur.match(TK_LPAREN);
            // Inline fast-path for `__builtin_offsetof(TYPEDEF_IDENT, FIELD_IDENT [ [INT] ])` (avoids parse_type_name!)
            uint32_t tid = 0;
            if (cur.kind() == TK_IDENT && cur.kind(1) == TK_COMMA &&
                tu_lookup_typedef_tid(env, cur.src, cur.tok_val(), cur.tok_str(), cur.tok_len(), tid)) {
                cur.pos += 2u;
            } else if ((cur.kind() == TK_STRUCT || cur.kind() == TK_UNION) &&
                       cur.kind(1) == TK_IDENT && cur.kind(2) == TK_COMMA &&
                       !LocalNames::of(cur) && tu_lookup_tag_tid(env, cur.src, cur.tok_val(1), cur.tok_str(1), cur.tok_len(1), tid)) {
                cur.pos += 3u;
            } else {
                tid = parse_type_name(cur, env, depth + 1, ltabs);
                cur.match(TK_COMMA);
            }
            uint32_t total_off = 0;
            uint32_t cur_tid = tid;
            while (cur.pos < cur.end && cur.kind() != TK_RPAREN) {
                if (cur.kind() == TK_DOT) cur.pos++;
                if (cur.kind() == TK_IDENT) {
                    if (!env.types[cur_tid].is_complete) ensure_type_complete(env, cur.ts, cur_tid, cur.dscr, 0);
                    FieldRec f{}; uint32_t ex = 0;
                    if (tu_find_field(env, cur.ts->d_src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex)) {
                        total_off += f.offset + ex;
                        cur_tid = f.type_id;
                    }
                    cur.pos++;
                } else if (cur.kind() == TK_LBRACK) {
                    cur.pos++;
                    int64_t idx = eval_cond();
                    cur.match(TK_RBRACK);
                    if (env.types[cur_tid].kind == TY_ARRAY) {
                        cur_tid = env.types[cur_tid].base;
                        if (!env.types[cur_tid].is_complete) ensure_type_complete(env, cur.ts, cur_tid, cur.dscr, 0);
                        total_off += (uint32_t)(idx * env.types[cur_tid].size);
                    }
                } else break;
            }
            cur.match(TK_RPAREN);
            last_ct = 3; // size_t
            return (int64_t)total_off;
        }
        if (k == TK_BUILTIN_CONSTANT_P) {
            cur.pos++;
            int64_t is_c = 1;
            if (cur.kind() == TK_LPAREN) {
                uint32_t arg_s = cur.pos + 1;
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                uint32_t arg_e = (cur.pos > arg_s) ? (cur.pos - 1) : arg_s;
                is_c = check_const_p_range(arg_s, arg_e, 0) ? 1 : 0;
            }
            last_ct = 0;
            return is_c;
        }
        if (k == TK_BUILTIN_TYPES_COMPAT) {
            cur.pos++; cur.match(TK_LPAREN);
            uint32_t t1 = parse_type_name(cur, env, depth + 1, ltabs);
            cur.match(TK_COMMA);
            uint32_t t2 = parse_type_name(cur, env, depth + 1, ltabs);
            cur.match(TK_RPAREN);
            last_ct = 0;
            return ty_are_compatible(env, t1, t2) ? 1 : 0;
        }
        if (k == TK_BUILTIN_CHOOSE_EXPR) {
            cur.pos++; cur.match(TK_LPAREN);
            int64_t cond = eval_cond();
            cur.match(TK_COMMA);
            int64_t v1 = eval_cond(); uint8_t ct1 = last_ct;
            cur.match(TK_COMMA);
            int64_t v2 = eval_cond(); uint8_t ct2 = last_ct;
            cur.match(TK_RPAREN);
            last_ct = cond ? ct1 : ct2;
            return cond ? v1 : v2;
        }
        if (k == TK_BUILTIN_EXPECT) {
            cur.pos++;
            cur.match(TK_LPAREN);
            int64_t v = eval_cond();
            uint8_t vct = last_ct;
            if (cur.match(TK_COMMA)) eval_cond();
            cur.match(TK_RPAREN);
            last_ct = vct;
            return v;
        }
        if (k == TK_BUILTIN_BSWAP16 || k == TK_BUILTIN_BSWAP32 || k == TK_BUILTIN_BSWAP64 ||
            k == TK_BUILTIN_CLZ || k == TK_BUILTIN_CLZLL ||
            k == TK_BUILTIN_CTZ || k == TK_BUILTIN_CTZLL ||
            k == TK_BUILTIN_POPCOUNT || k == TK_BUILTIN_POPCOUNTLL ||
            k == TK_BUILTIN_FFS || k == TK_BUILTIN_FFSLL) {
            cur.pos++;
            cur.match(TK_LPAREN);
            int64_t av = eval_cond();
            cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_BSWAP16) {
                uint16_t u = (uint16_t)av;
                last_ct = 0;
                return (int64_t)(uint16_t)((u >> 8) | (u << 8));
            }
            if (k == TK_BUILTIN_BSWAP32) {
                uint32_t u = (uint32_t)av;
                last_ct = 1;
                return (int64_t)(uint32_t)(((u >> 24) & 0xFFu) | ((u >> 8) & 0xFF00u) |
                                           ((u << 8) & 0xFF0000u) | ((u << 24) & 0xFF000000u));
            }
            if (k == TK_BUILTIN_BSWAP64) {
                uint64_t u = (uint64_t)av;
                uint64_t r = ((u & 0x00000000000000FFULL) << 56) | ((u & 0x000000000000FF00ULL) << 40) |
                             ((u & 0x0000000000FF0000ULL) << 24) | ((u & 0x00000000FF000000ULL) << 8)  |
                             ((u & 0x000000FF00000000ULL) >> 8)  | ((u & 0x0000FF0000000000ULL) >> 24) |
                             ((u & 0x00FF000000000000ULL) >> 40) | ((u & 0xFF00000000000000ULL) >> 56);
                last_ct = 3;
                return (int64_t)r;
            }
            last_ct = 0;
            uint32_t u32 = (uint32_t)av;
            if (k == TK_BUILTIN_CLZ)        return u32 ? __clz((int)u32) : 32;
            if (k == TK_BUILTIN_CLZLL)      return av ? __clzll((long long)(uint64_t)av) : 64;
            if (k == TK_BUILTIN_CTZ)        return u32 ? (__ffs((int)u32) - 1) : 32;
            if (k == TK_BUILTIN_CTZLL)      return av ? (__ffsll((long long)(uint64_t)av) - 1) : 64;
            if (k == TK_BUILTIN_POPCOUNT)   return __popc((unsigned int)u32);
            if (k == TK_BUILTIN_POPCOUNTLL) return __popcll((unsigned long long)(uint64_t)av);
            if (k == TK_BUILTIN_FFS)        return __ffs((int)u32);
            if (k == TK_BUILTIN_FFSLL)      return __ffsll((long long)(uint64_t)av);
        }
        failed = true;
        last_ct = 0;
        return 0;
    }

    __device__ int64_t eval_unary() {
        uint8_t k = cur.kind();
        if (k == TK_PLUS)  { cur.pos++; return eval_unary(); }
        if (k == TK_MINUS) { cur.pos++; int64_t v = eval_unary(); ce_apply_unary(31, v, last_ct); return v; }
        if (k == TK_TILDE) { cur.pos++; int64_t v = eval_unary(); ce_apply_unary(32, v, last_ct); return v; }
        if (k == TK_BANG)  { cur.pos++; int64_t v = eval_unary(); ce_apply_unary(33, v, last_ct); return v; }
        if (k == TK_EXTENSION) { cur.pos++; return eval_unary(); }
        return eval_primary();
    }

    __device__ int64_t eval_prec(int min_prec) {
        int64_t lhs = eval_unary();
        uint8_t lct = last_ct;
        while (cur.pos < cur.end) {
            uint8_t op = cur.kind();
            int prec = 0;
            uint8_t bop = 0;
            switch (op) {
                case TK_STAR:    prec = 10; bop = 2;  break;
                case TK_SLASH:   prec = 10; bop = 3;  break;
                case TK_PERCENT: prec = 10; bop = 4;  break;
                case TK_PLUS:    prec = 9;  bop = 5;  break;
                case TK_MINUS:   prec = 9;  bop = 6;  break;
                case TK_SHL:     prec = 8;  bop = 7;  break;
                case TK_SHR:     prec = 8;  bop = 8;  break;
                case TK_LT:      prec = 7;  bop = 9;  break;
                case TK_LE:      prec = 7;  bop = 10; break;
                case TK_GT:      prec = 7;  bop = 11; break;
                case TK_GE:      prec = 7;  bop = 12; break;
                case TK_EQ:      prec = 6;  bop = 13; break;
                case TK_NE:      prec = 6;  bop = 14; break;
                case TK_AMP:     prec = 5;  bop = 15; break;
                case TK_CARET:   prec = 4;  bop = 16; break;
                case TK_PIPE:    prec = 3;  bop = 17; break;
                case TK_LAND:    prec = 2;  bop = 18; break;
                case TK_LOR:     prec = 1;  bop = 19; break;
                default: prec = 0; break;
            }
            if (prec == 0 || prec < min_prec) break;
            cur.pos++;
            int64_t rhs = eval_prec(prec + 1);
            uint8_t rct = last_ct;
            ce_apply_binary(bop, lhs, lct, rhs, rct);
        }
        last_ct = lct;
        return lhs;
    }

    // Zero-stack inline wrapper for 95% of integer constants (`0`, `-1`, `ENUM`, `A|B`, `1U<<k`, `128*1000`)!
    // Calls __noinline__ try_fast_eval_int_const_full ONLY for complex multi-op/paren expressions!
    __device__ __forceinline__ bool try_fast_eval_int_const(int64_t& out_val, bool allow_smem = true) {
        const uint8_t*  kinds = cur.kinds;
        const uint64_t* tvals = cur.vals;
        uint32_t pos = cur.pos;
        uint32_t end = cur.end;
        if (pos >= end) return false;
        auto is_term = [](uint8_t kt) -> bool {
            return kt == TK_COMMA || kt == TK_RBRACE || kt == TK_SEMI || kt == TK_RBRACK ||
                   kt == TK_RPAREN || kt == TK_COLON || kt == TK_EOF;
        };
        auto eval_atom = [&](uint32_t p, int64_t& v, uint8_t& ct) -> bool {
            uint8_t ak = __ldg(kinds + p);
            if (ak == TK_INT) {
                uint64_t uv = __ldg(tvals + p);
                v = (int64_t)uv;
                ct = ce_int_lit_ct(uv, __ldg(cur.ts->d_flags + p));
                return true;
            }
            if (ak == TK_CHAR) { v = (int64_t)__ldg(tvals + p); ct = 0; return true; }
            if (ak == TK_IDENT) {
                if (ltabs && ltabs->find_local_var(cur.src, __ldg(tvals + p), cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p)) >= 0) return false;
                int32_t sid = tu_find_sym(env, cur.src, env.sym_hash, __ldg(tvals + p),
                                          cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p));
                if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) {
                    v = env.syms[sid].val;
                    ct = ce_enum_ct(v, env.syms[sid].type_id);
                    return true;
                }
            }
            return false;
        };
        uint8_t k0 = __ldg(kinds + pos);
        // 1-token or simple 3-token `A op B` (or chained `A | B | C`!)
        if (k0 == TK_INT || k0 == TK_CHAR || k0 == TK_IDENT) {
            uint8_t k1 = (pos + 1u < end) ? __ldg(kinds + pos + 1u) : TK_EOF;
            int64_t v0 = 0; uint8_t ct0 = 0;
            if (is_term(k1)) {
                if (eval_atom(pos, v0, ct0)) { out_val = v0; last_ct = ct0; cur.pos = pos + 1u; return true; }
            } else if ((k1 == TK_PIPE || k1 == TK_AMP || k1 == TK_CARET || k1 == TK_SHL || k1 == TK_SHR ||
                        k1 == TK_PLUS || k1 == TK_MINUS || k1 == TK_STAR || k1 == TK_SLASH) &&
                       pos + 2u < end && is_term((pos + 3u < end) ? __ldg(kinds + pos + 3u) : TK_EOF)) {
                int64_t v1 = 0; uint8_t ct1 = 0;
                if (eval_atom(pos, v0, ct0) && eval_atom(pos + 2u, v1, ct1)) {
                    uint8_t bop = (k1 == TK_STAR) ? 2 : (k1 == TK_SLASH) ? 3 :
                                  (k1 == TK_PLUS) ? 5 : (k1 == TK_MINUS) ? 6 :
                                  (k1 == TK_SHL)  ? 7 : (k1 == TK_SHR)   ? 8 :
                                  (k1 == TK_AMP)  ? 15 : (k1 == TK_CARET) ? 16 : 17;
                    ce_apply_binary(bop, v0, ct0, v1, ct1);
                    out_val = v0; last_ct = ct0;
                    cur.pos = pos + 3u;
                    return true;
                }
            } else if (k1 == TK_PIPE && pos + 2u < end) {
                // Fast chained bitwise OR: `A | B | C | ...` (FFmpeg AV_OPT_FLAG_* / AV_CODEC_PROP_*!)
                if (eval_atom(pos, v0, ct0)) {
                    uint32_t q = pos + 1u;
                    int64_t acc = v0; uint8_t act = ct0;
                    bool ok_or = true;
                    while (q < end && __ldg(kinds + q) == TK_PIPE) {
                        int64_t vn = 0; uint8_t ctn = 0;
                        if (q + 1u >= end || !eval_atom(q + 1u, vn, ctn)) { ok_or = false; break; }
                        ce_apply_binary(17, acc, act, vn, ctn);
                        q += 2u;
                    }
                    if (ok_or && is_term((q < end) ? __ldg(kinds + q) : TK_EOF)) {
                        out_val = acc; last_ct = act; cur.pos = q; return true;
                    }
                }
            }
        } else if ((k0 == TK_MINUS || k0 == TK_TILDE || k0 == TK_BANG) && pos + 1u < end) {
            uint8_t k2 = (pos + 2u < end) ? __ldg(kinds + pos + 2u) : TK_EOF;
            int64_t v0 = 0; uint8_t ct0 = 0;
            if (is_term(k2) && eval_atom(pos + 1u, v0, ct0)) {
                uint8_t uop = (k0 == TK_MINUS) ? 31 : ((k0 == TK_TILDE) ? 32 : 33);
                ce_apply_unary(uop, v0, ct0);
                out_val = v0; last_ct = ct0;
                cur.pos = pos + 2u;
                return true;
            }
        }
        return try_fast_eval_int_const_full(out_val, allow_smem);
    }

    // Zero-recursion iterative fast-path for complex integer constant expressions (e.g. Linux HWEIGHT64/bitmasks)!
    __device__ __noinline__ bool try_fast_eval_int_const_full(int64_t& out_val, bool allow_smem = true) {
        const uint8_t*  kinds = cur.kinds;
        const uint64_t* tvals = cur.vals;
        uint32_t pos = cur.pos;
        uint32_t end = cur.end;
        uint32_t save_pos = pos;

        int64_t  vals_loc[64];
        uint8_t  ops_loc[64];
        uint8_t  vct_loc[64];
        bool     use_smem = allow_smem && env.single_threaded && (env.hot_cache != nullptr);
        int64_t* vals = use_smem ? env.hot_cache->ce_vals : vals_loc;
        uint8_t* ops  = use_smem ? env.hot_cache->ce_ops  : ops_loc;
        uint8_t* vct  = use_smem ? env.hot_cache->ce_vct  : vct_loc;
        int      vsp = 0, osp = 0;
        int      pdepth = 0;
        bool     expect_val = true;
        uint64_t last_td_h = 0, last_ev_h = 0;
        uint8_t  last_td_op = 0;
        int64_t  last_ev_val = 0;
        uint32_t last_ev_tid = TID_I32;

        // Op codes in ops[]:
        //   1 = '('
        //   2..19 = binary ops
        //   30..42 = unary ops (prec 11, right-assoc):
        //     30=U+, 31=U-, 32=U~, 33=U!, 34=BOOL, 35=I8, 36=U8, 37=I16, 38=U16, 39=I32, 40=U32, 41=I64, 42=U64
        auto op_prec = [](uint8_t o) -> int {
            if (o >= 30) return 11;
            switch (o) {
                case 2: case 3: case 4: return 10; // * / %
                case 5: case 6:         return 9;  // + -
                case 7: case 8:         return 8;  // << >>
                case 9: case 10: case 11: case 12: return 7; // < <= > >=
                case 13: case 14:       return 6;  // == !=
                case 15:                return 5;  // &
                case 16:                return 4;  // ^
                case 17:                return 3;  // |
                case 18:                return 2;  // &&
                case 19:                return 1;  // ||
                default:                return 0;
            }
        };
        auto apply_top = [&]() -> bool {
            uint8_t o = ops[--osp];
            if (o >= 30) {
                if (vsp < 1) return false;
                ce_apply_unary(o, vals[vsp - 1], vct[vsp - 1]);
                return true;
            }
            if (vsp < 2) return false;
            int64_t rhs = vals[--vsp];
            uint8_t rct = vct[vsp];
            ce_apply_binary(o, vals[vsp - 1], vct[vsp - 1], rhs, rct);
            return true;
        };

        while (pos < end) {
            uint8_t k = __ldg(kinds + pos);
            if (expect_val) {
                if (k == TK_FLOAT) { cur.pos = save_pos; return false; } // see eval_with_floats()
                if (k == TK_INT) {
                    if (vsp >= 62) { cur.pos = save_pos; return false; }
                    uint64_t uv = __ldg(tvals + pos);
                    vals[vsp] = (int64_t)uv;
                    vct[vsp]  = ce_int_lit_ct(uv, __ldg(cur.ts->d_flags + pos));
                    vsp++;
                    pos++;
                    expect_val = false;
                    continue;
                }
                if (k == TK_CHAR) {
                    if (vsp >= 62) { cur.pos = save_pos; return false; }
                    vals[vsp] = (int64_t)__ldg(tvals + pos);
                    vct[vsp]  = 0;
                    vsp++;
                    pos++;
                    expect_val = false;
                    continue;
                }
                if (k == TK_IDENT && (pos + 1 >= end || __ldg(kinds + pos + 1) != TK_LPAREN)) {
                    uint64_t eh = __ldg(tvals + pos);
                    if (ltabs && ltabs->find_local_var(cur.src, eh, cur.src + __ldg(cur.offs + pos), __ldg(cur.lens + pos)) >= 0) {
                        cur.pos = save_pos; // eval_primary knows locals
                        return false;
                    }
                    if (eh == last_ev_h && last_ev_h != 0) {
                        if (vsp >= 62) { cur.pos = save_pos; return false; }
                        vals[vsp] = last_ev_val;
                        vct[vsp]  = ce_enum_ct(last_ev_val, last_ev_tid);
                        vsp++;
                        pos++;
                        expect_val = false;
                        continue;
                    }
                    int32_t sid = tu_find_sym(env, cur.src, env.sym_hash, eh, cur.src + __ldg(cur.offs + pos), __ldg(cur.lens + pos));
                    if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) {
                        if (vsp >= 62) { cur.pos = save_pos; return false; }
                        last_ev_h = eh;
                        last_ev_val = env.syms[sid].val;
                        last_ev_tid = env.syms[sid].type_id;
                        vals[vsp] = last_ev_val;
                        vct[vsp]  = ce_enum_ct(last_ev_val, last_ev_tid);
                        vsp++;
                        pos++;
                        expect_val = false;
                        continue;
                    }
                    cur.pos = save_pos;
                    return false;
                }
                if (k == TK_SIZEOF && pos + 7 < end &&
                    __ldg(kinds + pos + 1) == TK_LPAREN &&
                    __ldg(kinds + pos + 2) == TK_STRUCT && __ldg(kinds + pos + 3) == TK_LBRACE &&
                    __ldg(kinds + pos + 4) == TK_INT_KW && __ldg(kinds + pos + 5) == TK_COLON &&
                    __ldg(kinds + pos + 6) == TK_LPAREN && __ldg(kinds + pos + 7) == TK_MINUS) {
                    // O(1) BUILD_BUG_ON_ZERO fast-path inside integer constant expressions (e.g. Linux HWEIGHT)!
                    uint32_t rb = cur.ts->d_match ? __ldg(cur.ts->d_match + pos + 3) : UINT32_MAX;
                    if (rb != UINT32_MAX && rb + 1 < end && __ldg(kinds + rb + 1) == TK_RPAREN) {
                        if (vsp >= 62) { cur.pos = save_pos; return false; }
                        vals[vsp] = 0;
                        vct[vsp]  = 3; // size_t
                        vsp++;
                        pos = rb + 2;
                        expect_val = false;
                        continue;
                    }
                }
                if (k == TK_LPAREN) {
                    // O(1) exact __const_hweight64(W) recognizer -> __popcll(W) (crushes Linux core.c 188ms -> 0.3ms!)
                    if (pos + 24 < end &&
                        __ldg(kinds + pos + 1) == TK_LPAREN && __ldg(kinds + pos + 2) == TK_LPAREN &&
                        __ldg(kinds + pos + 3) == TK_LPAREN && __ldg(kinds + pos + 4) == TK_LPAREN &&
                        __ldg(kinds + pos + 5) == TK_UNSIGNED && __ldg(kinds + pos + 6) == TK_INT_KW &&
                        __ldg(kinds + pos + 7) == TK_RPAREN && __ldg(kinds + pos + 8) == TK_LPAREN &&
                        __ldg(kinds + pos + 9) == TK_LPAREN && __ldg(kinds + pos + 10) == TK_BANG &&
                        __ldg(kinds + pos + 11) == TK_BANG && __ldg(kinds + pos + 12) == TK_LPAREN &&
                        __ldg(kinds + pos + 13) == TK_LPAREN) {
                        uint32_t ws = pos + 14;
                        uint32_t q = ws;
                        int pd = 1;
                        while (q < end && q - ws < 256u && pd > 0) {
                            uint8_t qk = __ldg(kinds + q);
                            if (qk == TK_LPAREN) pd++;
                            else if (qk == TK_RPAREN) pd--;
                            q++;
                        }
                        if (pd == 0 && q > ws + 1) {
                            uint32_t we = q - 1;
                            uint32_t wlen = we - ws;
                            uint32_t hw_end = pos + 64u * wlen + 1421u;
                            if (we + 9 < end && hw_end <= end &&
                                __ldg(kinds + we + 1) == TK_AMP && __ldg(kinds + we + 2) == TK_LPAREN &&
                                __ldg(kinds + we + 3) == TK_INT && __ldg(tvals + we + 3) == 1ULL &&
                                __ldg(kinds + we + 4) == TK_SHL && __ldg(kinds + we + 5) == TK_INT &&
                                __ldg(tvals + we + 5) == 0ULL && __ldg(kinds + we + 6) == TK_RPAREN &&
                                __ldg(kinds + we + 7) == TK_RPAREN && __ldg(kinds + we + 8) == TK_RPAREN &&
                                __ldg(kinds + we + 9) == TK_PLUS &&
                                __ldg(kinds + hw_end - 23) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 22) == TK_SHR && __ldg(kinds + hw_end - 21) == TK_INT && __ldg(tvals + hw_end - 21) == 32ULL &&
                                __ldg(kinds + hw_end - 20) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 19) == TK_SHR && __ldg(kinds + hw_end - 18) == TK_INT && __ldg(tvals + hw_end - 18) == 16ULL &&
                                __ldg(kinds + hw_end - 17) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 16) == TK_SHR && __ldg(kinds + hw_end - 15) == TK_INT && __ldg(tvals + hw_end - 15) == 8ULL &&
                                __ldg(kinds + hw_end - 14) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 13) == TK_AMP && __ldg(kinds + hw_end - 12) == TK_LPAREN &&
                                __ldg(kinds + hw_end - 11) == TK_INT && __ldg(tvals + hw_end - 11) == 1ULL &&
                                __ldg(kinds + hw_end - 10) == TK_SHL && __ldg(kinds + hw_end - 9) == TK_INT && __ldg(tvals + hw_end - 9) == 7ULL &&
                                __ldg(kinds + hw_end - 8) == TK_RPAREN && __ldg(kinds + hw_end - 7) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 6) == TK_RPAREN && __ldg(kinds + hw_end - 5) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 4) == TK_RPAREN && __ldg(kinds + hw_end - 3) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 2) == TK_RPAREN && __ldg(kinds + hw_end - 1) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 23 - wlen) == __ldg(kinds + ws) &&
                                __ldg(kinds + hw_end - 24) == __ldg(kinds + we - 1)) {
                                TokCursor wc{cur.ts, ws, we, cur.dscr};
                                ConstEval wev{wc, env, depth + 1, ltabs};
                                int64_t wv = 0;
                                if (!wev.try_fast_eval_int_const(wv, false)) {
                                    wc.pos = ws;
                                    wv = wev.eval_prec(1);
                                }
                                if (wc.pos == we && vsp < 62) {
                                    vals[vsp] = (int64_t)__popcll((unsigned long long)wv);
                                    vct[vsp]  = 1;
                                    vsp++;
                                    pos = hw_end;
                                    expect_val = false;
                                    continue;
                                }
                            }
                        }
                    }

                    uint8_t nk = (pos + 1 < end) ? __ldg(kinds + pos + 1) : TK_EOF;
                    if (nk == TK_IDENT && pos + 2 < end && __ldg(kinds + pos + 2) == TK_RPAREN) {
                        uint64_t th = __ldg(tvals + pos + 1);
                        if (th == last_td_h && last_td_op != 0) {
                            if (osp >= 62) { cur.pos = save_pos; return false; }
                            ops[osp++] = last_td_op;
                            pos += 3;
                            continue;
                        }
                        uint32_t td_tid = 0;
                        if (tu_lookup_typedef_tid(env, cur.src, th, cur.src + __ldg(cur.offs + pos + 1), __ldg(cur.lens + pos + 1), td_tid)) {
                            const TypeRec& ct = env.types[td_tid];
                            if (ty_is_int(ct)) {
                                uint8_t cop = (ct.kind == TY_BOOL) ? 34 :
                                              (ct.kind == TY_I8)   ? 35 :
                                              (ct.kind == TY_U8)   ? 36 :
                                              (ct.kind == TY_I16)  ? 37 :
                                              (ct.kind == TY_U16)  ? 38 :
                                              (ct.kind == TY_I32)  ? 39 :
                                              (ct.kind == TY_U32)  ? 40 :
                                              (ct.kind == TY_U64)  ? 42 : 41;
                                if (osp >= 62) { cur.pos = save_pos; return false; }
                                last_td_h = th;
                                last_td_op = cop;
                                ops[osp++] = cop;
                                pos += 3;
                                continue;
                            }
                        }
                    }
                    if (nk == TK_UNSIGNED || nk == TK_SIGNED || nk == TK_INT_KW || nk == TK_LONG ||
                        nk == TK_SHORT || nk == TK_CHAR_KW || nk == TK_BOOL || nk == TK_CONST || nk == TK_VOLATILE) {
                        uint32_t q = pos + 1;
                        bool is_u = false, is_sig = false, is_b = false, is_c = false, is_s = false, is_l = false, ok_c = true;
                        while (q < end) {
                            uint8_t ck = __ldg(kinds + q);
                            if (ck == TK_RPAREN) break;
                            if (ck == TK_UNSIGNED) is_u = true;
                            else if (ck == TK_SIGNED) is_sig = true;
                            else if (ck == TK_INT_KW || ck == TK_CONST || ck == TK_VOLATILE) {}
                            else if (ck == TK_BOOL) is_b = true;
                            else if (ck == TK_CHAR_KW) is_c = true;
                            else if (ck == TK_SHORT) is_s = true;
                            else if (ck == TK_LONG) is_l = true;
                            else { ok_c = false; break; }
                            q++;
                        }
                        if (!ok_c || q >= end || __ldg(kinds + q) != TK_RPAREN) {
                            cur.pos = save_pos; return false;
                        }
                        uint8_t cop = is_b ? 34 : (is_c ? ((is_u || (!is_sig && (env.compile_flags & CF_UNSIGNED_CHAR))) ? 36 : 35) : (is_s ? (is_u ? 38 : 37) : (is_l ? (is_u ? 42 : 41) : (is_u ? 40 : 39))));
                        if (osp >= 62) { cur.pos = save_pos; return false; }
                        ops[osp++] = cop;
                        pos = q + 1;
                        continue;
                    }
                    if (osp >= 62) { cur.pos = save_pos; return false; }
                    ops[osp++] = 1;
                    pdepth++;
                    pos++;
                    continue;
                }
                if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                    if (osp >= 62) { cur.pos = save_pos; return false; }
                    ops[osp++] = (k == TK_PLUS) ? 30 : ((k == TK_MINUS) ? 31 : ((k == TK_TILDE) ? 32 : 33));
                    pos++;
                    continue;
                }
                if (k == TK_EXTENSION) { pos++; continue; }
                // Any non-pure-int primary (non-enum ident, sizeof, builtin, float, etc.) -> fallback cleanly
                cur.pos = save_pos;
                return false;
            } else {
                if (k == TK_RPAREN) {
                    if (pdepth == 0) break;
                    while (osp > 0 && ops[osp - 1] != 1) {
                        if (!apply_top()) { cur.pos = save_pos; return false; }
                    }
                    if (osp == 0 || ops[osp - 1] != 1) { cur.pos = save_pos; return false; }
                    osp--;
                    pdepth--;
                    pos++;
                    continue;
                }
                uint8_t bop = 0;
                switch (k) {
                    case TK_STAR:    bop = 2;  break;
                    case TK_SLASH:   bop = 3;  break;
                    case TK_PERCENT: bop = 4;  break;
                    case TK_PLUS:    bop = 5;  break;
                    case TK_MINUS:   bop = 6;  break;
                    case TK_SHL:     bop = 7;  break;
                    case TK_SHR:     bop = 8;  break;
                    case TK_LT:      bop = 9;  break;
                    case TK_LE:      bop = 10; break;
                    case TK_GT:      bop = 11; break;
                    case TK_GE:      bop = 12; break;
                    case TK_EQ:      bop = 13; break;
                    case TK_NE:      bop = 14; break;
                    case TK_AMP:     bop = 15; break;
                    case TK_CARET:   bop = 16; break;
                    case TK_PIPE:    bop = 17; break;
                    case TK_LAND:    bop = 18; break;
                    case TK_LOR:     bop = 19; break;
                    default:         bop = 0;  break;
                }
                if (bop != 0) {
                    int pr = op_prec(bop);
                    while (osp > 0 && ops[osp - 1] != 1 && op_prec(ops[osp - 1]) >= pr) {
                        if (!apply_top()) { cur.pos = save_pos; return false; }
                    }
                    if (osp >= 62) { cur.pos = save_pos; return false; }
                    ops[osp++] = bop;
                    pos++;
                    expect_val = true;
                    continue;
                }
                if (pdepth > 0) { cur.pos = save_pos; return false; }
                break;
            }
        }
        if (expect_val || pdepth != 0) { cur.pos = save_pos; return false; }
        while (osp > 0) {
            if (ops[osp - 1] == 1 || !apply_top()) { cur.pos = save_pos; return false; }
        }
        if (vsp != 1) { cur.pos = save_pos; return false; }
        cur.pos = pos;
        out_val = vals[0];
        last_ct = vct[0];
        return true;
    }

    __device__ __forceinline__ void skip_ternary_tokens(bool stop_at_colon) {
        const uint8_t* kinds = cur.kinds;
        uint32_t p = cur.pos, end = cur.end;
        int pd = 0, qd = 0;
        while (p < end) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE) { pd++; p++; continue; }
            if (k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE) {
                if (pd == 0) break;
                pd--; p++; continue;
            }
            if (pd == 0) {
                if (k == TK_QUEST) { qd++; p++; continue; }
                if (k == TK_COLON) {
                    if (qd == 0) break;
                    qd--; p++; continue;
                }
                if (!stop_at_colon && (k == TK_COMMA || k == TK_SEMI || k == TK_EOF)) break;
            }
            p++;
        }
        cur.pos = p;
    }

    // Type of tokens [s, e), the side of a `? :` that is not evaluated. It still counts for the type
    // of the result.
    __device__ __noinline__ uint8_t dead_side_ct(uint32_t s, uint32_t e) {
        if (s + 1u == e) {
            const uint8_t k = __ldg(cur.kinds + s);
            if (k == TK_INT) return ce_int_lit_ct(__ldg(cur.vals + s), __ldg(cur.ts->d_flags + s));
            if (k == TK_CHAR) return 0;
        }
        if (s >= e || e - s > 64u) return 0;
        {
            TokCursor sub{cur.ts, s, e, cur.dscr};
            ConstEval ev{sub, env, depth + 1, ltabs};
            ev.eval_cond();
            if (sub.pos == e && !ev.failed) return ev.last_ct;
        }
        const uint32_t tid = resolve_expr_type_id(TokCursor{cur.ts, s, e, cur.dscr}, env, ltabs, depth + 1);
        return (tid != UINT32_MAX && ty_is_int(env.types[tid])) ? ce_type_ct(env.types[tid]) : (uint8_t)0;
    }

    __device__ int64_t eval_cond() {
        if (inside) return eval_cond_in();
        const uint32_t s = cur.pos;
        inside = true;
        int64_t v = eval_cond_in();
        inside = false;
        if (saw_float) { cur.pos = s; failed = saw_float = false; v = eval_with_floats(cur, env, ltabs, failed, last_ct); }
        return v;
    }

    __device__ int64_t eval_cond_in() {
        // O(1) fast-path for Linux `const_ilog2(n)`:
        // `(n) < 2 ? 0 : (n) & (1ULL << 63) ? 63 : ... : 1` -> evaluates `n` ONCE + __clzll (~750x faster!)
        {
            const uint8_t*  kinds = cur.kinds;
            const uint64_t* tvals = cur.vals;
            uint32_t p0 = cur.pos, end = cur.end;
            uint32_t slim = (p0 + 48u < end) ? (p0 + 48u) : end;
            int pd = 0;
            uint32_t p_lt = 0u;
            for (uint32_t p = p0; p < slim; p++) {
                uint8_t k = __ldg(kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE) pd++;
                else if (k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE) { if (pd == 0) break; pd--; }
                else if (pd == 0 && k == TK_LT) { p_lt = p; break; }
                else if (pd == 0 && (k == TK_QUEST || k == TK_COLON || k == TK_COMMA || k == TK_SEMI)) break;
            }
            if (p_lt > p0 && p_lt + 5u < end &&
                __ldg(kinds + p_lt + 1u) == TK_INT && __ldg(tvals + p_lt + 1u) == 2ULL &&
                __ldg(kinds + p_lt + 2u) == TK_QUEST &&
                __ldg(kinds + p_lt + 3u) == TK_INT && __ldg(tvals + p_lt + 3u) == 0ULL &&
                __ldg(kinds + p_lt + 4u) == TK_COLON) {
                uint32_t nlen = p_lt - p0;
                uint32_t p2 = p_lt + 5u;
                if (p2 + nlen + 9u < end &&
                    __ldg(kinds + p2 + nlen + 0u) == TK_AMP &&
                    __ldg(kinds + p2 + nlen + 1u) == TK_LPAREN &&
                    __ldg(kinds + p2 + nlen + 2u) == TK_INT && __ldg(tvals + p2 + nlen + 2u) == 1ULL &&
                    __ldg(kinds + p2 + nlen + 3u) == TK_SHL &&
                    __ldg(kinds + p2 + nlen + 4u) == TK_INT && __ldg(tvals + p2 + nlen + 4u) == 63ULL &&
                    __ldg(kinds + p2 + nlen + 5u) == TK_RPAREN &&
                    __ldg(kinds + p2 + nlen + 6u) == TK_QUEST &&
                    __ldg(kinds + p2 + nlen + 7u) == TK_INT && __ldg(tvals + p2 + nlen + 7u) == 63ULL &&
                    __ldg(kinds + p2 + nlen + 8u) == TK_COLON) {
                    bool same = true;
                    for (uint32_t j = 0; j < nlen; j++) {
                        uint8_t kj = __ldg(kinds + p0 + j);
                        if (kj != __ldg(kinds + p2 + j)) { same = false; break; }
                        if ((kj == TK_IDENT || kj == TK_INT || kj == TK_CHAR) &&
                            __ldg(tvals + p0 + j) != __ldg(tvals + p2 + j)) {
                            same = false; break;
                        }
                    }
                    if (same) {
                        TokCursor ncur{cur.ts, p0, p_lt, cur.dscr};
                        ConstEval nev{ncur, env, depth + 1, ltabs};
                        int64_t nv = nev.eval_cond();
                        if (nev.failed) failed = true;
                        uint64_t uv = (uint64_t)nv;
                        int64_t ans = (uv < 2ULL) ? 0LL : (int64_t)(63 - __clzll(uv));
                        cur.pos = p2 + nlen + 9u;
                        skip_ternary_tokens(false);
                        last_ct = 0;
                        return ans;
                    }
                }
            }
        }

        uint8_t dead_ct = 0;
        auto result = [&](int64_t v, uint8_t ct) -> int64_t {
            last_ct = (ct > dead_ct) ? ct : dead_ct;
            return (last_ct == 1) ? (int64_t)(uint32_t)v : v;
        };
        for (int iter = 0; iter < 256; iter++) {
            int64_t c = 0;
            if (!try_fast_eval_int_const(c)) c = eval_prec(1);
            uint8_t cct = last_ct;
            if (!cur.match(TK_QUEST)) return result(c, cct);
            if (c) {
                int64_t t = c;
                uint8_t tct = cct;
                if (cur.kind() != TK_COLON) {
                    depth++;
                    t = too_deep() ? 0 : eval_cond();
                    tct = last_ct;
                    depth--;
                }
                if (cur.match(TK_COLON)) {
                    const uint32_t ds = cur.pos;
                    skip_ternary_tokens(false);
                    if (tct < 3) {
                        const uint8_t dct = dead_side_ct(ds, cur.pos);
                        if (dct > dead_ct) dead_ct = dct;
                    }
                }
                return result(t, tct);
            }
            // Condition is FALSE -> skip untaken `then` branch without recursive eval!
            if (cur.kind() != TK_COLON) {
                const uint32_t ds = cur.pos;
                skip_ternary_tokens(true);
                if (dead_ct < 3) {
                    const uint8_t dct = dead_side_ct(ds, cur.pos);
                    if (dct > dead_ct) dead_ct = dct;
                }
            }
            if (!cur.match(TK_COLON)) {
                last_ct = 0;
                return 0;
            }
        }
        last_ct = 0;
        return 0;
    }
};

static __device__ __noinline__ int64_t eval_const_expr_lt(
    TokCursor& cur, TuEnv& env, const LocalTypedefTable* ltabs, int depth) {
    ConstEval ev{cur, env, depth + 1, ltabs};
    return ev.eval_cond();
}

// is_large: the value is above INT64_MAX, so the result is negative (only outside of functions).
static __device__ __noinline__ int64_t parse_const_expr(TokCursor& cur, TuEnv& env, int depth, bool* is_large) {
    if (const LocalNames* ln = LocalNames::of(cur)) {
        const LocalTypedefTable lt = ln->table();
        return eval_const_expr_lt(cur, env, &lt, depth);
    }
    ConstEval ev{cur, env, depth + 1};
    const int64_t v = ev.eval_cond();
    if (is_large) *is_large = v < 0 && ev.last_ct == 3;
    return v;
}

static __device__ __noinline__ bool is_null_pointer_constant(const TokCursor& cur, TuEnv& env, const LocalTypedefTable* ltabs, uint32_t s, uint32_t e) {
    const uint8_t* kinds = cur.kinds;
    while (s + 2u < e && __ldg(kinds + s) == TK_LPAREN && __ldg(kinds + e - 1u) == TK_RPAREN) {
        uint32_t depth = 1u, p = s + 1u;
        while (p < e - 1u && depth > 0u) {
            const uint8_t k = __ldg(kinds + p++);
            if (k == TK_LPAREN) depth++;
            else if (k == TK_RPAREN) depth--;
        }
        if (depth != 1u) break; // the first parenthesis closes before the end
        s++; e--;
    }
    if (s + 4u >= e || __ldg(kinds + s) != TK_LPAREN || __ldg(kinds + s + 1u) != TK_VOID ||
        __ldg(kinds + s + 2u) != TK_STAR || __ldg(kinds + s + 3u) != TK_RPAREN) return false;
    TokCursor c{cur.ts, s + 4u, e, cur.dscr};
    ConstEval ev{c, env, 0, ltabs};
    const int64_t v = ev.eval_unary();
    return !ev.failed && c.pos == e && v == 0;
}

// ============================================================
// Struct / Union / Enum Parser + Bitfield Layout (SysV AMD64)
// ============================================================
// Whether an enum with these constants needs 8 bytes: they fit neither int nor unsigned int.
__device__ __forceinline__ bool enum_needs_64(bool negative, int64_t lowest, uint64_t highest) { return highest > (negative ? 0x7FFFFFFFull : 0xFFFFFFFFull) || lowest < -2147483648LL; }
// The type of an enum with these constants, as gcc chooses it.
__device__ inline void set_enum_type(TypeRec& t, bool negative, int64_t lowest, uint64_t highest, bool packed) {
    auto fits = [&](uint32_t bits) { return negative ? lowest >= -(int64_t(1) << (bits - 1u)) && highest < 1ull << (bits - 1u) : highest >> bits == 0u; };
    const uint32_t size = packed ? (fits(8u) ? 1u : fits(16u) ? 2u : fits(32u) ? 4u : 8u) : enum_needs_64(negative, lowest, highest) ? 8u : t.size;
    t.size = size;
    if (packed || size == 8u) t.align = (uint16_t)size;
    t.is_unsigned = negative ? 0 : 1;
}

static __device__ __noinline__ uint32_t parse_enum_spec(TokCursor& cur, TuEnv& env, int depth) {
    const uint8_t*  kinds = cur.kinds;
    const uint64_t* tvals = cur.vals;
    uint32_t pos = cur.pos + 1; // consume 'enum'
    uint32_t end = cur.end;
    uint16_t df = 0, da = 0;
    if (pos < end) {
        uint8_t ak = __ldg(kinds + pos);
        if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM) {
            cur.pos = pos; skip_gnu_attrs(cur, env, df, da); pos = cur.pos;
        }
    }

    uint32_t enum_tid = TID_I32;
    if (pos < end && __ldg(kinds + pos) == TK_IDENT) {
        enum_tid = tag_type(cur, env, pos, TK_ENUM, pos + 1 < end && __ldg(kinds + pos + 1) == TK_LBRACE);
        pos++;
    }

    if (pos < end && __ldg(kinds + pos) == TK_LBRACE) {
        pos++;
        int64_t next_val = 0;
        bool is_u64 = false; // next_val is above INT64_MAX
        bool has_neg = false;
        int64_t min_val = 0;
        uint64_t max_pos = 0;
        while (pos < end && __ldg(kinds + pos) != TK_RBRACE) {
            uint32_t before = pos;
            if (__ldg(kinds + pos) == TK_IDENT) {
                uint64_t h   = __ldg(tvals + pos);
                uint32_t off = __ldg(cur.offs + pos);
                uint32_t len = __ldg(cur.lens + pos);
                pos++;
                if (pos < end) {
                    uint8_t ak = __ldg(kinds + pos);
                    if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM) {
                        uint16_t ef = 0, ea = 0;
                        cur.pos = pos; skip_gnu_attrs(cur, env, ef, ea); pos = cur.pos;
                    }
                }
                if (pos < end && __ldg(kinds + pos) == TK_ASSIGN) {
                    pos++;
                    // Inline 90% fast-path for `= INT` / `= -INT` (zero __noinline__ parse_const_expr call!)
                    uint8_t vk0 = (pos < end) ? __ldg(kinds + pos) : TK_EOF;
                    uint8_t vk1 = (pos + 1 < end) ? __ldg(kinds + pos + 1) : TK_EOF;
                    if (vk0 == TK_INT && (vk1 == TK_COMMA || vk1 == TK_RBRACE)) {
                        next_val = (int64_t)__ldg(tvals + pos);
                        is_u64 = next_val < 0;
                        pos++;
                    } else if (vk0 == TK_MINUS && vk1 == TK_INT && pos + 2 < end &&
                               (__ldg(kinds + pos + 2) == TK_COMMA || __ldg(kinds + pos + 2) == TK_RBRACE)) {
                        next_val = ConstEval::literal(__ldg(tvals + pos + 1), (cur.ts && cur.ts->d_flags ? __ldg(cur.ts->d_flags + pos + 1) : 0u), true, is_u64);
                        pos += 2;
                    } else {
                        cur.pos = pos;
                        LocalTypedefTable lt{};
                        const LocalNames* ln = LocalNames::of(cur);
                        if (ln) lt = ln->table();
                        ConstEval ev{cur, env, depth + 2, ln ? &lt : nullptr};
                        next_val = ev.eval_cond();
                        is_u64 = next_val < 0 && ev.last_ct == 3;
                        pos = cur.pos;
                        // Defensive recovery: skip any unconsumed tokens up to top-level ',' or '}'
                        int pd = 0, bd = 0, br = 0;
                        while (pos < end) {
                            uint8_t ek = __ldg(kinds + pos);
                            if (pd == 0 && bd == 0 && br == 0 && (ek == TK_COMMA || ek == TK_RBRACE)) break;
                            if (ek == TK_LPAREN) pd++;
                            else if (ek == TK_RPAREN) { if (pd > 0) pd--; }
                            else if (ek == TK_LBRACK) br++;
                            else if (ek == TK_RBRACK) { if (br > 0) br--; }
                            else if (ek == TK_LBRACE) bd++;
                            else if (ek == TK_RBRACE) { if (bd > 0) bd--; else break; }
                            pos++;
                        }
                    }
                }
                if (next_val < 0 && !is_u64) { has_neg = true; if (next_val < min_val) min_val = next_val; }
                else if ((uint64_t)next_val > max_pos) max_pos = (uint64_t)next_val;
                const uint32_t vtid = ConstEval::enum_const_tid(next_val, is_u64);
                if (LocalNames* ln = LocalNames::of(cur)) {
                    ln->add_enum_const(h, off, len, vtid, next_val);
                } else if (!env.sym_hash_ro) { // else this is in a struct that is read later, and inner_enum() has made a declaration of it
                    SymRec es{};
                    es.name_hash = h; es.name_off = off; es.name_len = len;
                    es.type_id = vtid; es.kind = SYM_ENUMVAL; es.val = next_val; es.is_defined = 1;
                    tu_add_sym(env, env.sym_hash, es);
                }
                next_val++;
            }
            if (pos < end && __ldg(kinds + pos) == TK_COMMA) {
                pos++;
            } else {
                if (pos == before) pos++;
                break;
            }
        }
        if (pos < end && __ldg(kinds + pos) == TK_RBRACE) pos++;
        if (pos < end) {
            uint8_t ak = __ldg(kinds + pos);
            if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM) {
                cur.pos = pos; skip_gnu_attrs(cur, env, df, da); pos = cur.pos;
            }
        }
        bool is_packed = (df & SF_PACKED) != 0;
        bool need_64 = enum_needs_64(has_neg, min_val, max_pos);
        if ((is_packed || need_64) && enum_tid < TID_FIRST_CUSTOM) {
            TypeRec tr{};
            tr.kind = TY_ENUM; tr.is_complete = 1; tr.size = 4; tr.align = 4;
            enum_tid = tu_alloc_type(env, tr);
        }
        if (enum_tid >= TID_FIRST_CUSTOM) {
            TypeRec& et = env.types[enum_tid];
            set_enum_type(et, has_neg, min_val, max_pos, is_packed);
            if (da > et.align) et.align = da;
        }
    }
    cur.pos = pos;
    return enum_tid;
}

// Consume preserved `#pragma pack(...)` directive (returns true if consumed)
template <class PackState> // a TuEnv, or only its fields pack_*
__device__ inline bool try_parse_pragma_pack(TokCursor& cur, PackState& env) {
    if (cur.kind() != TK_HASH || cur.kind(1) != TK_IDENT || cur.tok_len(1) != 6 ||
        cur.tok_val(1) != decl_fnv1a_cstr("pragma")) return false;
    cur.pos += 2;
    if (cur.kind() == TK_IDENT && cur.tok_len() == 4 && cur.tok_val() == decl_fnv1a_cstr("pack")) {
        cur.pos++;
        if (cur.match(TK_LPAREN)) {
            if (cur.kind() == TK_RPAREN) {
                env.pack_align = 0;
            } else if (cur.kind() == TK_INT) {
                env.pack_align = (uint8_t)cur.tok_val();
                cur.pos++;
            } else if (cur.kind() == TK_IDENT) {
                if (cur.tok_len() == 4 && cur.tok_val() == decl_fnv1a_cstr("push")) {
                    cur.pos++;
                    if (env.pack_sp < 8) env.pack_stk[env.pack_sp++] = env.pack_align;
                    if (cur.match(TK_COMMA) && cur.kind() == TK_INT) {
                        env.pack_align = (uint8_t)cur.tok_val();
                        cur.pos++;
                    }
                } else if (cur.tok_len() == 3 && cur.tok_val() == decl_fnv1a_cstr("pop")) {
                    cur.pos++;
                    env.pack_align = (env.pack_sp > 0) ? env.pack_stk[--env.pack_sp] : 0;
                    if (cur.match(TK_COMMA) && cur.kind() == TK_INT) {
                        env.pack_align = (uint8_t)cur.tok_val();
                        cur.pos++;
                    }
                }
            }
            while (cur.pos < cur.end && cur.kind() != TK_RPAREN) cur.pos++;
            cur.match(TK_RPAREN);
        }
    }
    return true;
}

// Shared SysV AMD64 struct/union byte & bitfield layout helper (used by Phase 3A, on-demand, AND Phase 3B-Layout!)
__device__ inline bool layout_struct_fields_dev(
    TuEnv& env, uint32_t tid, bool is_union, bool packed, uint16_t salign, bool force_complete,
    uint8_t pack_align = 0, const DeferredStructDef* d_def_structs = nullptr, uint8_t pass_tag = 0)
{
    TypeRec& st = env.types[tid];
    uint32_t fstart = st.members_start;
    uint32_t nf     = st.members_count;

    // Helper: in parallel Phase 3B-Layout (d_def_structs != nullptr, pass_tag >= 2), a deferred dependency
    // is ONLY considered ready if it completed in an EARLIER kernel launch (done is set, and not by this pass)!
    // That guarantees 100% L1/L2 coherence across all SMs with zero atomics and zero races!
    auto dep_ready = [&](const TypeRec& tr) -> bool {
        if (tr.kind != TY_STRUCT && tr.kind != TY_UNION) return true;
        if (d_def_structs && pass_tag >= 2u) {
            if (tr.base == 0u) return true;
            uint8_t dd = d_def_structs[tr.base - 1u].done;
            return dd != 0u && dd != pass_tag;
        }
        return tr.is_complete || tr.base == 0u;
    };

    // Pass A: Verify ALL field dependencies are ready BEFORE mutating any array sizes or field offsets!
    if (!force_complete) {
        for (uint32_t i = 0; i < nf && fstart + i < env.max_fields; i++) {
            uint32_t ftid = env.fields[fstart + i].type_id;
            if (ftid >= env.max_types) continue;
            const TypeRec& ft = env.types[ftid];
            if (ft.kind == TY_STRUCT || ft.kind == TY_UNION) {
                if (!dep_ready(ft)) return false;
            } else if (ft.kind == TY_ARRAY) {
                uint32_t cur_t = ftid;
                int cn = 0;
                while (cn < 8 && cur_t < env.max_types && env.types[cur_t].kind == TY_ARRAY) {
                    cur_t = env.types[cur_t].base;
                    cn++;
                }
                if (cur_t < env.max_types && !dep_ready(env.types[cur_t])) return false;
            }
        }
    }

    // Pass B: Refresh array sizes & alignments bottom-up now that all element types are guaranteed complete!
    for (uint32_t i = 0; i < nf && fstart + i < env.max_fields; i++) {
        uint32_t ftid = env.fields[fstart + i].type_id;
        if (ftid >= env.max_types || env.types[ftid].kind != TY_ARRAY) continue;
        uint32_t chain[8];
        int cn = 0;
        uint32_t cur_t = ftid;
        while (cn < 8 && cur_t < env.max_types && env.types[cur_t].kind == TY_ARRAY) {
            chain[cn++] = cur_t;
            cur_t = env.types[cur_t].base;
        }
        if (cur_t < env.max_types) {
            for (int c = cn - 1; c >= 0; c--) {
                TypeRec& at = env.types[chain[c]];
                const TypeRec& bt = env.types[at.base];
                at.align = bt.align ? bt.align : 1;
                if (at.is_complete) at.size = bt.size * at.array_len;
            }
        }
    }

    uint32_t cur_off = 0;
    uint32_t cur_bit = 0;
    uint32_t max_align = (salign > 0) ? salign : 1;
    uint32_t max_size = 0;

    for (uint32_t i = 0; i < nf && fstart + i < env.max_fields; i++) {
        FieldRec& f = env.fields[fstart + i];
        const TypeRec& ft = env.types[f.type_id];
        uint32_t field_align_ov = f.offset;
        bool field_packed = packed || ((f.pad & 1) != 0);
        f.pad = 0;
        // As in gcc, `#pragma pack` beats the attribute for the alignment a bit-field gives its struct.
        uint32_t fal = (field_packed && !(f.bit_width != 0 && pack_align > 0)) ? 1 : (ft.align ? ft.align : 1);
        if (field_align_ov > fal) fal = field_align_ov;
        if (pack_align > 0 && fal > pack_align) fal = pack_align;
        uint32_t fsz = ft.size;
        // Padding bit-fields do not raise the alignment of the struct.
        if (fal > max_align && !(field_is_padding(f) && f.bit_width != 0)) max_align = fal;

        if (is_union) {
            f.offset = 0;
            f.bit_offset = 0;
            if (f.bit_width == 255) { f.bit_width = 0; fsz = 0; }
            if (f.bit_width != 0) {
                fsz = (f.bit_width + 7u) / 8u;
                if (field_packed || pack_align > 0) f.bit_offset = BITS_IN_BYTES;
            }
            if (fsz > max_size) max_size = fsz;
        } else {
            if (f.bit_width != 0) {
                uint32_t unit_bits = (fsz > 0 ? fsz : 4) * 8;
                if (f.bit_width == 255) {
                    // `int : 0` goes to the next int, whatever the packing.
                    const uint32_t full = ft.align ? ft.align : 1;
                    if (cur_bit > 0) { cur_off += (cur_bit + 7) / 8; cur_bit = 0; }
                    cur_off = (cur_off + full - 1) & ~(full - 1);
                    f.offset = cur_off; f.bit_offset = 0; f.bit_width = 0;
                } else {
                    uint32_t bw = f.bit_width;
                    uint32_t total_bit = cur_off * 8 + cur_bit;
                    const uint32_t unit_start_bit = (total_bit / unit_bits) * unit_bits;
                    // `packed` and any `#pragma pack` put bit-fields right behind each other. Otherwise one
                    // may not cross a boundary of its type.
                    const bool contiguous = field_packed || pack_align > 0;
                    if (!contiguous && total_bit + bw > unit_start_bit + unit_bits) total_bit = unit_start_bit + unit_bits;
                    if (field_align_ov > 0) {
                        const uint32_t al = 8u * ((pack_align > 0 && field_align_ov > pack_align) ? pack_align : field_align_ov);
                        total_bit = (total_bit + al - 1u) & ~(al - 1u);
                    }
                    const uint32_t base_byte = contiguous ? total_bit / 8 : (total_bit / unit_bits) * (unit_bits / 8);
                    f.offset = base_byte;
                    f.bit_offset = (uint8_t)(total_bit - base_byte * 8) | (contiguous ? BITS_IN_BYTES : 0);
                    total_bit += bw;
                    cur_off = total_bit / 8;
                    cur_bit = total_bit % 8;
                }
            } else {
                if (cur_bit > 0) { cur_off += (cur_bit + 7) / 8; cur_bit = 0; }
                cur_off = (cur_off + fal - 1) & ~(fal - 1);
                f.offset = cur_off;
                f.bit_offset = 0;
                cur_off += fsz;
            }
        }
    }

    if (!is_union) {
        if (cur_bit > 0) cur_off += (cur_bit + 7) / 8;
        max_size = (cur_off + max_align - 1) & ~(max_align - 1);
    } else {
        max_size = (max_size + max_align - 1) & ~(max_align - 1);
    }

    st.kind        = is_union ? TY_UNION : TY_STRUCT;
    st.is_packed   = packed ? 1 : 0;
    st.align       = (uint16_t)max_align;
    st.size        = max_size;
    if (!d_def_structs) st.base = 0;
    st.is_complete = 1;
    return true;
}

// Parse fields of a deferred struct/union body `{ ... }` into env.fields[] (does NOT compute byte layout yet!)
// Exact C99-promotion zero-recursion integer constant expression evaluator for `[s, e)`:
// Uses ConstEval::ce_int_lit_ct / ce_enum_ct / ce_apply_unary / ce_apply_binary for 100% bit-exact parity!
// Handles INT, CHAR, SYM_ENUMVAL, (), unary + - ~ !, binary * / % + - << >> & ^ | (returns false on anything else).
__device__ __forceinline__ bool is_builtin_sizeof_at(const uint8_t* kinds, uint32_t p, uint32_t lim);
__device__ __forceinline__ bool is_int_keyword(uint8_t k) { return k == TK_INT_KW || k == TK_LONG || k == TK_SHORT || k == TK_CHAR_KW || k == TK_SIGNED || k == TK_UNSIGNED || k == TK_BOOL; }

__device__ inline bool try_eval_simple_int_expr_dev(
    const TokenStreamSoA& ts, const TuEnv& env, uint32_t s, uint32_t e, int64_t& out_val, bool* is_large = nullptr) // is_large: above INT64_MAX, so out_val is negative
{
    if (s >= e || e - s > 64u) return false;
    auto done = [&](int64_t v, uint8_t ct) { out_val = v; if (is_large) *is_large = v < 0 && ct == 3u; return true; };
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const char*     src   = ts.d_src;

    // Fast path for single token `INT` / `ENUMVAL` or unary `-`/`+`/`~` `INT`
    uint8_t k0 = __ldg(kinds + s);
    if (s + 1u == e) {
        if (k0 == TK_INT || k0 == TK_CHAR) return done((int64_t)__ldg(tvals + s), k0 == TK_INT ? 3u : 0u);
        if (k0 == TK_IDENT) {
            int32_t sid = tu_find_sym(env, src, env.sym_hash, __ldg(tvals + s),
                                         src + __ldg(ts.d_off + s), __ldg(ts.d_len + s));
            if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) return done(env.syms[sid].val, ConstEval::ce_enum_ct(env.syms[sid].val, env.syms[sid].type_id));
        }
        return false;
    }
    if (s + 2u == e && (k0 == TK_MINUS || k0 == TK_PLUS || k0 == TK_TILDE)) {
        uint8_t k1 = __ldg(kinds + s + 1u);
        if (k1 == TK_INT || k1 == TK_CHAR) {
            uint64_t uv = __ldg(tvals + s + 1u);
            int64_t v = (int64_t)uv;
            uint8_t ct = (k1 == TK_INT) ? ConstEval::ce_int_lit_ct(uv, ts.d_flags ? __ldg(ts.d_flags + s + 1u) : 0u) : 0u;
            if (k0 == TK_MINUS) ConstEval::ce_apply_unary(31, v, ct);
            else if (k0 == TK_TILDE) ConstEval::ce_apply_unary(32, v, ct);
            return done(v, ct);
        }
    }

    int64_t vstk[16] = {};
    uint8_t cstk[16] = {};
    uint8_t ostk[16] = {}; // op token kind; unary ops encoded with 0x80 bit!
    int vsp = 0, osp = 0;
    bool expect_val = true;

    auto prec_of = [](uint8_t op) -> int {
        if (op & 0x80u) return 7; // unary
        switch (op) {
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 6;
            case TK_PLUS: case TK_MINUS:                  return 5;
            case TK_SHL:  case TK_SHR:                    return 4;
            case TK_AMP:                                  return 3;
            case TK_CARET:                                return 2;
            case TK_PIPE:                                 return 1;
            default:                                      return 0;
        }
    };
    auto apply_top = [&]() -> bool {
        if (osp <= 0) return false;
        uint8_t op = ostk[--osp];
        if (op >> 4 == 8u) { // a cast (0 to 15 are no operators): to the type with this number of bytes << 1 | unsigned, or 0 for _Bool
            if (vsp < 1) return false;
            int64_t& v = vstk[vsp - 1];
            const uint32_t to = op & 0xFu;
            v = to == 0u ? v != 0 : to == 2u ? (int8_t)v : to == 3u ? (uint8_t)v : to == 4u ? (int16_t)v : to == 5u ? (uint16_t)v : to == 8u ? (int32_t)v : to == 9u ? (int64_t)(uint32_t)v : v;
            cstk[vsp - 1] = to >= 14u ? 2u + (to & 1u) : to == 9u ? 1u : 0u;
            return true;
        }
        if (op & 0x80u) {
            if (vsp < 1) return false;
            uint8_t uop = op & 0x7Fu;
            uint8_t co = (uop == TK_MINUS) ? 31 : ((uop == TK_TILDE) ? 32 : ((uop == TK_BANG) ? 33 : 30));
            ConstEval::ce_apply_unary(co, vstk[vsp - 1], cstk[vsp - 1]);
            return true;
        }
        if (vsp < 2) return false;
        int64_t b = vstk[--vsp];
        uint8_t bct = cstk[vsp];
        uint8_t bo = 0;
        switch (op) {
            case TK_STAR:    bo = 2; break;
            case TK_SLASH:   if (b == 0) return false; bo = 3; break;
            case TK_PERCENT: if (b == 0) return false; bo = 4; break;
            case TK_PLUS:    bo = 5; break;
            case TK_MINUS:   bo = 6; break;
            case TK_SHL:     if (b < 0 || b >= 64) return false; bo = 7; break;
            case TK_SHR:     if (b < 0 || b >= 64) return false; bo = 8; break;
            case TK_AMP:     bo = 15; break;
            case TK_CARET:   bo = 16; break;
            case TK_PIPE:    bo = 17; break;
            default: return false;
        }
        ConstEval::ce_apply_binary(bo, vstk[vsp - 1], cstk[vsp - 1], b, bct);
        return true;
    };

    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(kinds + p);
        if (expect_val) {
            if (k == TK_INT || k == TK_CHAR) {
                if (vsp >= 16) return false;
                uint64_t uv = __ldg(tvals + p);
                vstk[vsp] = (int64_t)uv;
                cstk[vsp] = (k == TK_INT) ? ConstEval::ce_int_lit_ct(uv, ts.d_flags ? __ldg(ts.d_flags + p) : 0u) : 0u;
                vsp++;
                expect_val = false;
            } else if (k == TK_IDENT) {
                int32_t sid = tu_find_sym(env, src, env.sym_hash, __ldg(tvals + p),
                                             src + __ldg(ts.d_off + p), __ldg(ts.d_len + p));
                if (sid < 0 || env.syms[sid].kind != SYM_ENUMVAL || vsp >= 16) return false;
                int64_t ev = env.syms[sid].val;
                vstk[vsp] = ev;
                cstk[vsp] = ConstEval::ce_enum_ct(ev, env.syms[sid].type_id);
                vsp++;
                expect_val = false;
            } else if (k == TK_SIZEOF && vsp < 16 && is_builtin_sizeof_at(kinds, p, e)) {
                uint32_t longs = 0u, size = 4u;
                bool pointer = false;
                for (p += 2u; __ldg(kinds + p) != TK_RPAREN; p++) {
                    const uint8_t t = __ldg(kinds + p);
                    if (t == TK_LONG) longs++;
                    else if (t == TK_STAR) pointer = true;
                    else if (t == TK_VOID || t == TK_BOOL || t == TK_CHAR_KW) size = 1u;
                    else if (t == TK_SHORT) size = 2u;
                    else if (t == TK_DOUBLE) size = 8u;
                    else if (t == TK_INT128) size = 16u;
                }
                vstk[vsp] = pointer ? 8 : longs ? (size == 8u ? 16 : 8) : size; // long double, long, others
                cstk[vsp] = ConstEval::ce_type_ct(env.types[TID_U64]);
                vsp++;
                expect_val = false;
            } else if (k == TK_LPAREN && p + 2u < e && is_int_keyword(__ldg(kinds + p + 1u))) {
                uint32_t bytes = 4u, longs = 0u;
                bool is_unsigned = false, is_bool = false;
                for (p++; p < e && __ldg(kinds + p) != TK_RPAREN; p++) {
                    const uint8_t t = __ldg(kinds + p);
                    if (!is_int_keyword(t)) return false;
                    if (t == TK_LONG) longs++;
                    else if (t == TK_UNSIGNED) is_unsigned = true;
                    else if (t == TK_BOOL) is_bool = true;
                    else if (t == TK_SHORT) bytes = 2u;
                    else if (t == TK_CHAR_KW) { bytes = 1u; if (env.compile_flags & CF_UNSIGNED_CHAR) return false; }
                }
                if (osp >= 16) return false;
                ostk[osp++] = (uint8_t)(0x80u | (is_bool ? 0u : longs ? 14u + is_unsigned : bytes << 1 | (uint32_t)is_unsigned));
            } else if (k == TK_LPAREN) {
                if (osp >= 16) return false;
                ostk[osp++] = TK_LPAREN;
            } else if (k == TK_MINUS || k == TK_PLUS || k == TK_TILDE || k == TK_BANG) {
                if (osp >= 16) return false;
                ostk[osp++] = (uint8_t)(k | 0x80u);
            } else {
                return false;
            }
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ostk[osp - 1] != TK_LPAREN) {
                    if (!apply_top()) return false;
                }
                if (osp == 0) return false;
                osp--; // pop '('
            } else {
                int pr = prec_of(k);
                if (pr == 0) return false;
                while (osp > 0 && ostk[osp - 1] != TK_LPAREN && prec_of(ostk[osp - 1]) >= pr) {
                    if (!apply_top()) return false;
                }
                if (osp >= 16) return false;
                ostk[osp++] = k;
                expect_val = true;
            }
        }
    }
    if (expect_val) return false;
    while (osp > 0) {
        if (ostk[osp - 1] == TK_LPAREN) return false;
        if (!apply_top()) return false;
    }
    if (vsp != 1) return false;
    return done(vstk[0], cstk[0]);
}

// Out-of-line zero-recursion function-pointer struct field / typedef parser:
// Matches `(* [const|volatile|restrict] IDENT [ '[' expr ']' ]) ( [void | simple_params [, ...]] )`
// starting at `p` (`kinds[p] == TK_LPAREN`). Kept __noinline__ so `FuncParamRec fp[8]` NEVER inflates caller stack!
static __device__ __noinline__ bool try_parse_fast_fnptr_field_dev(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t ret_tid,
    uint32_t& io_p, uint32_t end_p, bool ro_tags,
    uint32_t& out_ftid, uint32_t& out_nt, bool function = false) // function: `name(...)`, the type of a function, instead of `(*name)(...)`
{
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const char*     src   = ts.d_src;
    uint32_t p = io_p;
    const bool bare = function && p + 2u < end_p && __ldg(kinds + p) == TK_IDENT && __ldg(kinds + p + 1u) == TK_LPAREN;
    if (function) {
        if (!bare && !(p + 4u < end_p && __ldg(kinds + p) == TK_LPAREN && __ldg(kinds + p + 1u) == TK_IDENT && __ldg(kinds + p + 2u) == TK_RPAREN && __ldg(kinds + p + 3u) == TK_LPAREN)) return false;
        if (!bare) p++;
    }
    else {
        if (p + 5u >= end_p || __ldg(kinds + p) != TK_LPAREN || __ldg(kinds + p + 1u) != TK_STAR) return false;
        p += 2u;
    }
    while (p < end_p) {
        uint8_t qk = __ldg(kinds + p);
        if (qk == TK_CONST || qk == TK_VOLATILE || qk == TK_RESTRICT) p++;
        else break;
    }
    if (p >= end_p || __ldg(kinds + p) != TK_IDENT) return false;
    uint32_t nt = p++;
    uint32_t arr_dims[2];
    uint32_t ndims = 0u;
    while (p < end_p && __ldg(kinds + p) == TK_LBRACK) {
        if (ndims >= 2u) return false;
        uint32_t lb = p + 1u, rb = lb;
        int brd = 1;
        while (rb < end_p && brd > 0) {
            uint8_t bk = __ldg(kinds + rb);
            if (bk == TK_LBRACK) brd++;
            else if (bk == TK_RBRACK) brd--;
            if (brd > 0) rb++;
        }
        if (brd != 0 || rb <= lb) return false;
        int64_t av = 0;
        if (!try_eval_simple_int_expr_dev(ts, env, lb, rb, av) || av < 0 || av > 10000000LL) return false;
        arr_dims[ndims++] = (uint32_t)av;
        p = rb + 1u;
    }
    if (bare) p++;
    else {
        if (p + 2u >= end_p || __ldg(kinds + p) != TK_RPAREN || __ldg(kinds + p + 1u) != TK_LPAREN) return false;
        p += 2u; // consume ')' '('
    }

    FuncParamRec fp[8];
    uint32_t np = 0u, pstart = 0u, room = 0u; // room: with more than 8 parameters, how many places all of them have got in env.params
    auto take_params = [&](uint32_t n) { return env.single_threaded ? (env.num_params += n, env.num_params - n) : atomicAdd(&env.num_params, n); };
    bool variadic = false, no_params = false;
    if (p < end_p && __ldg(kinds + p) == TK_RPAREN) {
        p++;
    } else if (p + 1u < end_p && __ldg(kinds + p) == TK_VOID && __ldg(kinds + p + 1u) == TK_RPAREN) {
        no_params = true;
        p += 2u;
    } else {
        while (p < end_p && __ldg(kinds + p) != TK_RPAREN) {
            if (__ldg(kinds + p) == TK_ELLIPSIS) {
                variadic = true; p++;
                if (p < end_p && __ldg(kinds + p) == TK_RPAREN) { p++; break; }
                return false;
            }
            if (np == 8u && !room) {
                room = 9u;
                int depth = 0;
                for (uint32_t q = p; q < end_p && depth >= 0; q++) { const uint8_t k = __ldg(kinds + q); depth += (k == TK_LPAREN) - (k == TK_RPAREN); room += depth == 0 && k == TK_COMMA; }
                pstart = take_params(room);
                for (uint32_t k = 0u; k < 8u; k++) if (pstart + k < env.max_params) env.params[pstart + k] = fp[k];
            }
            if (room && np >= room) return false;
            bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
            int lc = 0;
            uint32_t ctid = UINT32_MAX;
            while (p < end_p) {
                uint8_t pk = __ldg(kinds + p);
                if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_REGISTER || pk == TK_EXTENSION) { p++; continue; }
                if (pk == TK_VOID) { hv = true; p++; continue; }
                if (pk == TK_BOOL) { hb = true; p++; continue; }
                if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
                if (pk == TK_SHORT) { hs = true; p++; continue; }
                if (pk == TK_INT_KW) { hi = true; p++; continue; }
                if (pk == TK_LONG) { lc++; p++; continue; }
                if (pk == TK_FLOAT_KW || pk == TK_FLOAT32) { hf = true; p++; continue; }
                if (pk == TK_DOUBLE || pk == TK_FLOAT64 || pk == TK_FLOAT32X) { hd = true; p++; continue; }
                if (pk == TK_SIGNED) { hsg = true; p++; continue; }
                if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
                if (pk == TK_BUILTIN_VA_LIST) { ctid = TID_VA_LIST; p++; continue; }
                if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1u < end_p && __ldg(kinds + p + 1u) == TK_IDENT) {
                    uint8_t k2 = (p + 2u < end_p) ? __ldg(kinds + p + 2u) : TK_EOF;
                    if (k2 == TK_LBRACE || k2 == TK_ATTRIBUTE || ctid != UINT32_MAX) return false;
                    uint64_t th = __ldg(tvals + p + 1u);
                    uint32_t to = __ldg(ts.d_off + p + 1u);
                    uint32_t tl = __ldg(ts.d_len + p + 1u);
                    uint32_t ttid = 0;
                    if (ro_tags) { if (!tu_lookup_tag_tid(env, src, th, src + to, tl, ttid)) return false; }
                    else ttid = tu_tag_type(env, src, pk, th, to, src + to, tl);
                    ctid = ttid;
                    p += 2u;
                    continue;
                }
                if (pk == TK_IDENT) {
                    uint64_t ih = __ldg(tvals + p);
                    if (ih == decl_fnv1a_cstr("__seg_gs") || ih == decl_fnv1a_cstr("__seg_fs")) return false;
                    if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                        uint32_t td_tid = 0;
                        if (tu_lookup_typedef_tid(env, src, ih, src + __ldg(ts.d_off + p), __ldg(ts.d_len + p), td_tid)) {
                            ctid = td_tid;
                            p++;
                            continue;
                        }
                    }
                    break;
                }
                if (pk == TK_STAR || pk == TK_COMMA || pk == TK_RPAREN || pk == TK_LPAREN) break;
                return false;
            }
            if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) return false;
            uint32_t ptid = (ctid != UINT32_MAX) ? ctid :
                            hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                            hd ? (lc > 0 ? TID_F80 : TID_F64) :
                            hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                            hs ? (hu ? TID_U16 : TID_I16) :
                            (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                            hu ? TID_U32 : TID_I32;
            while (p < end_p && __ldg(kinds + p) == TK_STAR) {
                ptid = tu_make_ptr(env, ptid);
                p++;
                while (p < end_p) {
                    uint8_t qk = __ldg(kinds + p);
                    if (qk == TK_CONST || qk == TK_VOLATILE || qk == TK_RESTRICT) p++;
                    else break;
                }
            }
            uint32_t pnt = UINT32_MAX;
            if (p < end_p && __ldg(kinds + p) == TK_LPAREN && p + 2u < end_p && __ldg(kinds + p + 1u) == TK_STAR) {
                // Function-pointer parameter e.g. `void (*xFree)(void*)` -> decays to pointer (`TID_VOIDPTR`)!
                p += 2u;
                while (p < end_p && (__ldg(kinds + p) == TK_CONST || __ldg(kinds + p) == TK_VOLATILE || __ldg(kinds + p) == TK_RESTRICT)) p++;
                if (p < end_p && __ldg(kinds + p) == TK_IDENT) pnt = p++;
                if (p + 2u >= end_p || __ldg(kinds + p) != TK_RPAREN || __ldg(kinds + p + 1u) != TK_LPAREN) return false;
                p += 2u;
                int fpd = 1;
                while (p < end_p && fpd > 0) {
                    uint8_t fk = __ldg(kinds + p);
                    if (fk == TK_LPAREN) fpd++; else if (fk == TK_RPAREN) fpd--;
                    p++;
                }
                if (fpd != 0) return false;
                ptid = TID_VOIDPTR;
            } else {
                if (p < end_p && __ldg(kinds + p) == TK_IDENT) pnt = p++;
                if (p < end_p && __ldg(kinds + p) == TK_LBRACK) {
                    // Param array decay: `T x[]` or `T x[N]` -> `T *`
                    int brd = 1; p++;
                    while (p < end_p && brd > 0) {
                        uint8_t bk = __ldg(kinds + p);
                        if (bk == TK_LBRACK) brd++;
                        else if (bk == TK_RBRACK) brd--;
                        p++;
                    }
                    if (brd != 0) return false;
                    ptid = tu_make_ptr(env, ptid);
                }
            }
            uint8_t ek = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
            if (ek != TK_COMMA && ek != TK_RPAREN) return false;
            uint8_t ptk = env.types[ptid].kind;
            if (ptk == TY_ARRAY) ptid = tu_make_ptr(env, env.types[ptid].base);
            else if (ptk == TY_FUNC) ptid = tu_make_ptr(env, ptid);
            else if (ptk == TY_VA_LIST) ptid = TID_VOIDPTR;
            FuncParamRec pr{};
            pr.type_id = ptid;
            if (pnt != UINT32_MAX) {
                pr.name_hash = __ldg(tvals + pnt);
                pr.name_off  = __ldg(ts.d_off + pnt);
                pr.name_len  = __ldg(ts.d_len + pnt);
            }
            if (np < 8u) fp[np] = pr;
            else if (pstart + np < env.max_params) env.params[pstart + np] = pr;
            np++;
            if (ek == TK_COMMA) { p++; continue; }
            p++; // consume ')'
            break;
        }
    }

    if (np > 0u && !room) {
        pstart = take_params(np);
        for (uint32_t k = 0u; k < np; k++) {
            if (pstart + k < env.max_params) env.params[pstart + k] = fp[k];
        }
    }
    uint32_t stored_np = (np > 0u && pstart < env.max_params)
        ? ((pstart + np <= env.max_params) ? np : (env.max_params - pstart)) : 0u;
    TypeRec ftr{};
    ftr.kind = TY_FUNC; ftr.is_complete = 1; ftr.size = 8; ftr.align = 8;
    ftr.base = ret_tid;
    ftr.members_start = (stored_np > 0u) ? pstart : 0u;
    ftr.members_count = stored_np;
    ftr.is_variadic = variadic ? 1 : 0;
    ftr.is_packed = no_params ? FN_NO_PARAMS : 0;
    uint32_t fn_tid = tu_alloc_type(env, ftr);
    uint32_t ptr_tid = function ? fn_tid : tu_make_ptr(env, fn_tid);
    for (int d = (int)ndims - 1; d >= 0; d--) {
        ptr_tid = tu_make_array(env, ptr_tid, arr_dims[d], true);
    }
    io_p = p;
    out_ftid = ptr_tid;
    out_nt = nt;
    return true;
}

// Upper bound for the members of the struct body `{ lb ... rb }`: its separators
// outside nested brackets.
__device__ inline uint32_t count_struct_members(const TokenStreamSoA& ts, uint32_t lb, uint32_t rb) {
    uint32_t n = 1u;
    for (uint32_t p = lb + 1u; p < rb; p++) {
        uint8_t k = __ldg(ts.d_kind + p);
        if (k == TK_SEMI || k == TK_COMMA) n++;
        else if (k == TK_LBRACE || k == TK_LPAREN || k == TK_LBRACK) {
            uint32_t m = __ldg(ts.d_match + p);
            if (m != UINT32_MAX && m < rb) p = m; // unmatched: count what is inside too
        }
    }
    return n;
}

static __device__ __noinline__ void parse_struct_body_fields_dev(
    const TokenStreamSoA& ts, const DeferredStructDef& def, TuEnv& env, DeclScratchHdr* ds)
{
    TokCursor cur{&ts, def.lbrace + 1u, def.rbrace + 1u, ds};
    uint32_t fmark = ds ? ds->field_sp : 0;
    uint32_t fcap_tot = ds ? (ds->field_cap ? ds->field_cap : (ds->is_hdr_only ? 0u : FIELD_STACK_CAP)) : 0u;
    uint32_t fcap  = (ds && fmark < fcap_tot) ? (fcap_tot - fmark) : 0u;
    uint32_t want  = count_struct_members(ts, def.lbrace, def.rbrace);
    if (want > fcap) atomicOr(&env.overflow, 1u << TBL_FIELDS);
    uint32_t max_lf = (fcap < want) ? fcap : want;
    FieldRec* fbase_ptr = ds ? (ds->fbuf ? ds->fbuf : (ds->is_hdr_only ? nullptr : ((DeclScratch*)ds)->field_stack)) : nullptr;
    FieldRec* lfields = fbase_ptr ? (fbase_ptr + fmark) : nullptr;
    const uint8_t old_has_pack = ds ? ds->has_pack : 0, old_pack = ds ? ds->pack_align : 0;
    if (ds) { ds->has_pack = 1; ds->pack_align = def.pack_align; }
    int nf = 0;
    if (ds) ds->field_sp = fmark + max_lf;

    while (cur.pos < def.rbrace && cur.kind() != TK_RBRACE) {
        uint32_t f_before = cur.pos;
        if (cur.match(TK_SEMI)) continue;
        if (try_parse_pragma_pack(cur, env)) continue;
        if (cur.kind() == TK_STATIC_ASSERT) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN); cur.match(TK_SEMI); continue;
        }
        // Inline 85% fast-path for simple struct fields!
        {
            const uint8_t* kinds = cur.kinds;
            uint32_t p = cur.pos, end_p = def.rbrace;
            bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
            int lc = 0;
            uint32_t ctid = UINT32_MAX;
            bool ok = true;
            while (p < end_p) {
                uint8_t pk = __ldg(kinds + p);
                if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT) { p++; continue; }
                if (pk == TK_VOID) { hv = true; p++; continue; }
                if (pk == TK_BOOL) { hb = true; p++; continue; }
                if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
                if (pk == TK_SHORT) { hs = true; p++; continue; }
                if (pk == TK_INT_KW) { hi = true; p++; continue; }
                if (pk == TK_LONG) { lc++; p++; continue; }
                if (pk == TK_FLOAT_KW) { hf = true; p++; continue; }
                if (pk == TK_DOUBLE) { hd = true; p++; continue; }
                if (pk == TK_SIGNED) { hsg = true; p++; continue; }
                if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
                if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1 < end_p && __ldg(kinds + p + 1) == TK_IDENT) {
                    uint8_t k2 = (p + 2 < end_p) ? __ldg(kinds + p + 2) : TK_EOF;
                    if (k2 != TK_LBRACE && k2 != TK_ATTRIBUTE && ctid == UINT32_MAX) {
                        ctid = tag_type(cur, env, p + 1, pk, false);
                        p += 2;
                        continue;
                    }
                    ok = false; break;
                }
                if (pk == TK_IDENT) {
                    uint64_t ih = __ldg(cur.vals + p);
                    if (ih == decl_fnv1a_cstr("__seg_gs") || ih == decl_fnv1a_cstr("__seg_fs")) { ok = false; break; }
                    if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                        uint32_t td_tid = 0;
                        if (tu_lookup_typedef_tid(env, cur.src, ih, cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p), td_tid)) {
                            ctid = td_tid;
                            p++;
                            continue;
                        }
                    }
                    break;
                }
                if (pk == TK_STAR || pk == TK_LPAREN) break;
                ok = false; break;
            }
            if (ok && (ctid != UINT32_MAX || hv || hb || hc || hs || hi || hf || hd || hsg || hu || lc > 0)) {
                uint32_t btid = (ctid != UINT32_MAX) ? ctid :
                                hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                                hd ? (lc > 0 ? TID_F80 : TID_F64) :
                                hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                                hs ? (hu ? TID_U16 : TID_I16) :
                                (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                                hu ? TID_U32 : TID_I32;
                uint32_t qtid = btid;
                while (p < end_p && __ldg(kinds + p) == TK_STAR) {
                    qtid = tu_make_ptr(env, qtid);
                    p++;
                    while (p < end_p) {
                        uint8_t qk = __ldg(kinds + p);
                        if (qk == TK_CONST || qk == TK_VOLATILE || qk == TK_RESTRICT) p++;
                        else break;
                    }
                }
                if (p < end_p && __ldg(kinds + p) == TK_IDENT) {
                    uint32_t nt = p++;
                    uint8_t nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
                    if (nk == TK_SEMI) {
                        if ((uint32_t)nf < max_lf && lfields) {
                            FieldRec f{};
                            f.type_id   = qtid;
                            f.name_hash = __ldg(cur.vals + nt);
                            f.name_off  = __ldg(cur.offs + nt);
                            f.name_len  = __ldg(cur.lens + nt);
                            lfields[nf++] = f;
                        }
                        cur.pos = p + 1;
                        continue;
                    }
                    if (nk == TK_LBRACK && p + 3 < end_p &&
                        __ldg(kinds + p + 1) == TK_INT && __ldg(kinds + p + 2) == TK_RBRACK &&
                        __ldg(kinds + p + 3) == TK_SEMI) {
                        uint32_t alen = (uint32_t)__ldg(cur.vals + p + 1);
                        uint32_t atid = tu_make_array(env, qtid, alen, true);
                        if ((uint32_t)nf < max_lf && lfields) {
                            FieldRec f{};
                            f.type_id   = atid;
                            f.name_hash = __ldg(cur.vals + nt);
                            f.name_off  = __ldg(cur.offs + nt);
                            f.name_len  = __ldg(cur.lens + nt);
                            lfields[nf++] = f;
                        }
                        cur.pos = p + 4;
                        continue;
                    }
                } else if (p < end_p && __ldg(kinds + p) == TK_LPAREN) {
                    uint32_t fp_p = p;
                    uint32_t fntid = 0, fnnt = UINT32_MAX;
                    if (try_parse_fast_fnptr_field_dev(ts, env, qtid, fp_p, end_p, false, fntid, fnnt) &&
                        fp_p < end_p && __ldg(kinds + fp_p) == TK_SEMI) {
                        if ((uint32_t)nf < max_lf && lfields) {
                            FieldRec f{};
                            f.type_id   = fntid;
                            f.name_hash = __ldg(cur.vals + fnnt);
                            f.name_off  = __ldg(cur.offs + fnnt);
                            f.name_len  = __ldg(cur.lens + fnnt);
                            lfields[nf++] = f;
                        }
                        cur.pos = fp_p + 1u;
                        continue;
                    }
                }
            }
        }
        uint16_t ff = 0, fa = 0;
        uint32_t base_tid = parse_type_specifiers(cur, env, ff, fa, 2);
        if (cur.match(TK_SEMI)) {
            if ((env.types[base_tid].kind == TY_STRUCT || env.types[base_tid].kind == TY_UNION) && (uint32_t)nf < max_lf && lfields) {
                FieldRec f{}; f.type_id = base_tid; f.is_anon = 1;
                f.offset = fa; f.pad = (ff & SF_PACKED) ? 1 : 0;
                lfields[nf++] = f;
            }
            continue;
        }
        while (cur.pos < def.rbrace && cur.kind() != TK_SEMI && cur.kind() != TK_RBRACE) {
            uint32_t d_before = cur.pos;
            uint32_t name_tok = UINT32_MAX;
            uint16_t dff = ff, dfa = fa;
            uint32_t ftid = base_tid;
            if (cur.kind() != TK_COLON) {
                ftid = parse_declarator(cur, env, base_tid, name_tok, true, 2, nullptr, &dff, &dfa);
            }
            uint8_t bw = 0;
            bool is_bf = false;
            if (cur.match(TK_COLON)) {
                is_bf = true;
                int64_t w = parse_const_expr(cur, env, 2);
                if (w < 0) w = 0;
                if (w > 64) w = 64;
                bw = (uint8_t)w;
            }
            uint8_t ak = cur.kind();
            if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM) {
                skip_gnu_attrs(cur, env, dff, dfa);
            }
            if ((uint32_t)nf < max_lf && lfields) {
                FieldRec f{};
                f.type_id = ftid;
                f.bit_width = is_bf ? (bw == 0 ? 255 : bw) : 0;
                f.offset = dfa; f.pad = (dff & SF_PACKED) ? 1 : 0;
                if (name_tok != UINT32_MAX) {
                    f.name_hash = __ldg(cur.vals + name_tok);
                    f.name_off  = __ldg(cur.offs + name_tok);
                    f.name_len  = __ldg(cur.lens + name_tok);
                } else if (!is_bf && (env.types[ftid].kind == TY_STRUCT || env.types[ftid].kind == TY_UNION)) {
                    f.is_anon = 1;
                }
                lfields[nf++] = f;
            }
            if (!cur.match(TK_COMMA)) break;
            if (cur.pos == d_before) break;
        }
        cur.match(TK_SEMI);
        if (cur.pos == f_before) cur.pos++;
    }

    uint32_t fstart = env.single_threaded ? (env.num_fields += (uint32_t)nf, env.num_fields - (uint32_t)nf)
                                          : atomicAdd(&env.num_fields, (uint32_t)nf);
    for (int i = 0; i < nf; i++) {
        if (fstart + (uint32_t)i < env.max_fields) env.fields[fstart + (uint32_t)i] = lfields[i];
    }
    uint32_t stored_nf = (fstart < env.max_fields) ? ((fstart + (uint32_t)nf <= env.max_fields) ? (uint32_t)nf : (env.max_fields - fstart)) : 0;
    TypeRec& st = env.types[def.tid];
    st.members_start = (stored_nf > 0) ? fstart : 0;
    st.members_count = stored_nf;
    if (ds) { ds->has_pack = old_has_pack; ds->pack_align = old_pack; }
    if (ds) ds->field_sp = fmark;
}

static __device__ __noinline__ void ensure_type_complete(
    TuEnv& env, const TokenStreamSoA* ts, uint32_t tid, void* dscr, int depth)
{
    if (tid >= env.max_types) return;
    if (gpu_stack_low(env.stack_bytes)) { tu_too_deep(env); return; }
    TypeRec& t = env.types[tid];
    if (t.kind == TY_ARRAY) {
        ensure_type_complete(env, ts, t.base, dscr, depth + 1);
        const TypeRec& et = env.types[t.base];
        t.align = et.align ? et.align : 1;
        if (t.is_complete) t.size = et.size * t.array_len;
        return;
    }
    if ((t.kind == TY_STRUCT || t.kind == TY_UNION) && !t.is_complete && t.base > 0 && dscr && ts) {
        DeclScratchHdr* ds = (DeclScratchHdr*)dscr;
        if (!ds->deferred_structs) return;
        DeferredStructDef& def = ds->deferred_structs[t.base - 1u];
        if (def.tid != tid) { ensure_type_complete(env, ts, def.tid, dscr, depth + 1); return; } // it is in this one, see claim_inner_tags()
        if (def.done) return;
        def.done = 1;
        def.parsed = 1;
        t.base = 0;
        parse_struct_body_fields_dev(*ts, def, env, ds);
        for (uint32_t i = 0; i < t.members_count && t.members_start + i < env.max_fields; i++) {
            uint32_t ftid = env.fields[t.members_start + i].type_id;
            if (ftid < env.max_types) {
                uint8_t fk = env.types[ftid].kind;
                if (fk == TY_STRUCT || fk == TY_UNION || fk == TY_ARRAY) {
                    ensure_type_complete(env, ts, ftid, dscr, depth + 1);
                }
            }
        }
        layout_struct_fields_dev(env, tid, def.is_union != 0, (def.sflags & SF_PACKED) != 0, def.salign, true, def.pack_align);
    }
}

__device__ __forceinline__ bool is_builtin_sizeof_at(const uint8_t* kinds, uint32_t p, uint32_t lim) {
    if (p + 3u >= lim || __ldg(kinds + p + 1u) != TK_LPAREN) return false;
    bool has_b = false;
    uint32_t qlim = (p + 12u < lim) ? (p + 12u) : lim;
    for (uint32_t q = p + 2u; q < qlim; q++) {
        uint8_t k = __ldg(kinds + q);
        if (k == TK_RPAREN) return has_b;
        if (k == TK_VOID || k == TK_BOOL || k == TK_CHAR_KW || k == TK_SHORT || k == TK_INT_KW ||
            k == TK_LONG || k == TK_FLOAT_KW || k == TK_DOUBLE || k == TK_INT128 || k == TK_SIGNED || k == TK_UNSIGNED) {
            has_b = true; continue;
        }
        if (k == TK_CONST || k == TK_VOLATILE || k == TK_RESTRICT || k == TK_STAR) continue;
        return false;
    }
    return false;
}

// Can others read the members of a struct later, as far as the token at p in its body [.., rb) goes? 0: yes, 1: only once the
// type in this sizeof or typeof is complete, 2: no, because this has to be done in order: it needs a type in a way that isn't as
// easy to see. 3: yes, but it defines a tag, see claim_inner_tags(). 4: yes, if others get the constants of this enum, see inner_enum().
__device__ inline uint32_t struct_token_order(const uint8_t* kinds, uint32_t p, uint32_t rb) {
    const uint8_t k = __ldg(kinds + p);
    auto kind = [&](uint32_t q) { return q < rb ? __ldg(kinds + q) : (uint8_t)TK_EOF; };
    if (k == TK_BUILTIN_OFFSETOF || k == TK_HASH) return 2u;
    if (k == TK_TYPEOF) {
        uint32_t q = p + 1u;
        if (kind(q++) != TK_LPAREN) return 2u;
        while (kind(q) == TK_CONST) q++;
        const bool tag = kind(q) == TK_STRUCT || kind(q) == TK_UNION;
        q += tag;
        if (kind(q) == TK_IDENT) {
            q++;
            while (kind(q) == TK_STAR) q++;
            if (kind(q) == TK_RPAREN) return tag ? 0u : 1u;
        }
        q = p + 2u;
        for (int depth = 1; depth > 0; q++) { // an expression of numbers
            const uint8_t c = kind(q);
            if (c == TK_LPAREN) depth++;
            else if (c == TK_RPAREN) depth--;
            else if (c != TK_INT && c != TK_CHAR && c != TK_IDENT && !is_int_keyword(c) && c != TK_PLUS && c != TK_MINUS && c != TK_STAR && c != TK_SLASH && c != TK_PERCENT && c != TK_SHL && c != TK_SHR && c != TK_AMP && c != TK_PIPE &&
                     c != TK_CARET && c != TK_TILDE) return 2u;
        }
        return 0u;
    }
    if (k == TK_STRUCT || k == TK_UNION) return kind(p + 1u) == TK_IDENT && kind(p + 2u) == TK_LBRACE ? 3u : 0u;
    if (k == TK_ENUM) {
        const uint8_t k2 = kind(p + 2u);
        if (kind(p + 1u) == TK_LBRACE || (kind(p + 1u) == TK_IDENT && k2 == TK_LBRACE)) return 4u;
        return kind(p + 1u) == TK_IDENT && (k2 == TK_IDENT || k2 == TK_STAR || k2 == TK_CONST || k2 == TK_VOLATILE || k2 == TK_LPAREN || k2 == TK_RPAREN || k2 == TK_COMMA) ? 0u : 2u;
    }
    if ((k == TK_SIZEOF || k == TK_ALIGNOF) && !is_builtin_sizeof_at(kinds, p, rb)) {
        uint32_t q = p + 1u;
        if (kind(q++) != TK_LPAREN) return 2u;
        if (kind(q) == TK_INT || kind(q) == TK_LPAREN) { // of a number: other sizeofs in it are looked at on their own
            for (int depth = 1; depth > 0; q++) {
                const uint8_t c = kind(q);
                if (c == TK_LPAREN) depth++;
                else if (c == TK_RPAREN) depth--;
                else if ((c == TK_SIZEOF || c == TK_ALIGNOF) && kind(q + 1u) == TK_LPAREN) {
                    int in = 0;
                    do { q++; in += (kind(q) == TK_LPAREN) - (kind(q) == TK_RPAREN); } while (in > 0 && q < rb);
                } else if (c == TK_EOF || c == TK_IDENT || c == TK_STRUCT || c == TK_UNION || c == TK_ENUM || c == TK_LBRACE) return 2u;
            }
            return 0u;
        }
        while (kind(q) == TK_CONST) q++;
        if (kind(q) == TK_STRUCT || kind(q) == TK_UNION) q++;
        if (kind(q++) != TK_IDENT) return 2u;
        while (kind(q) == TK_STAR) q++;
        return kind(q) == TK_RPAREN ? 1u : 2u;
    }
    return 0u;
}

// The enum with constants at p, in a struct that ends at rb, as a declaration of its own. False if that isn't as simple.
__device__ inline bool inner_enum(const TokenStreamSoA& ts, uint32_t p, uint32_t rb, PreDeclItem& item) {
    const uint32_t lb = p + (__ldg(ts.d_kind + p + 1u) == TK_IDENT ? 2u : 1u), e = ts.d_match ? __ldg(ts.d_match + lb) : UINT32_MAX;
    if (e >= rb || __ldg(ts.d_kind + e + 1u) == TK_ATTRIBUTE) return false;
    for (uint32_t q = lb + 1u; q < e; q++) {
        const uint8_t k = __ldg(ts.d_kind + q);
        if (k == TK_LBRACE || k == TK_TYPEOF || k == TK_ALIGNOF || k == TK_BUILTIN_OFFSETOF || k == TK_STR || k == TK_ATTRIBUTE || k == TK_STRUCT || k == TK_UNION || k == TK_ENUM || (k == TK_SIZEOF && !is_builtin_sizeof_at(ts.d_kind, q, e))) return false;
    }
    item = {lb, e, lb == p + 2u ? p + 1u : UINT32_MAX, p, ((uint32_t)PRE_ENUM << 24) | (1u << 16) | (1u << 19), e + 1u};
    return true;
}
// A struct whose members are read later also defines the tags in it: whoever needs one of these first finds out where.
// def: the number of its DeferredStructDef
__device__ inline void claim_inner_tags(const TokenStreamSoA& ts, TuEnv& env, uint32_t lb, uint32_t rb, uint32_t def) {
    for (uint32_t p = lb + 1u; p < rb; p++) {
        const uint8_t k = __ldg(ts.d_kind + p);
        if ((k != TK_STRUCT && k != TK_UNION) || struct_token_order(ts.d_kind, p, rb) != 3u) continue;
        const uint32_t off = __ldg(ts.d_off + p + 1u), tid = tu_tag_type(env, ts.d_src, k, __ldg(ts.d_val + p + 1u), off, ts.d_src + off, __ldg(ts.d_len + p + 1u));
        if (tid < env.max_types && !env.types[tid].is_complete) atomicCAS(&env.types[tid].base, 0u, def + 1u);
    }
}

// The type in a sizeof or typeof that struct_token_order() allows: its name, or UINT32_MAX for a pointer. tag: after `struct`
__device__ __forceinline__ uint32_t sizeof_type_name(const uint8_t* kinds, uint32_t p, bool& tag) {
    uint32_t q = p + 2u;
    while (__ldg(kinds + q) == TK_CONST) q++;
    tag = __ldg(kinds + q) != TK_IDENT;
    if (tag) q++;
    return __ldg(kinds + q + 1u) == TK_STAR ? UINT32_MAX : q;
}

// Reads the members of a struct with DeferredStructDef::parsed == STRUCT_WAITS, if all types in its sizeofs are complete.
static constexpr uint8_t STRUCT_WAITS = 2;
__device__ inline bool struct_can_be_read(const TokenStreamSoA& ts, const DeferredStructDef& def, TuEnv& env) {
    for (uint32_t p = def.lbrace + 1u; p < def.rbrace; p++) {
        if (struct_token_order(ts.d_kind, p, def.rbrace) != 1u) continue;
        bool tag;
        const uint32_t n = sizeof_type_name(ts.d_kind, p, tag);
        if (n == UINT32_MAX) continue;
        const char* name = ts.d_src + __ldg(ts.d_off + n);
        uint32_t tid = 0u;
        if (tag ? !tu_lookup_tag_tid(env, ts.d_src, __ldg(ts.d_val + n), name, __ldg(ts.d_len + n), tid) : !tu_lookup_typedef_tid(env, ts.d_src, __ldg(ts.d_val + n), name, __ldg(ts.d_len + n), tid)) return false;
        while (env.types[tid].kind == TY_ARRAY) tid = env.types[tid].base;
        if ((env.types[tid].kind == TY_STRUCT || env.types[tid].kind == TY_UNION) && !env.types[tid].is_complete) return false;
    }
    return true;
}

static __device__ __noinline__ uint32_t parse_struct_or_union(TokCursor& cur, TuEnv& env, bool is_union, uint16_t outer_flags, int depth) {
    cur.pos++; // consume 'struct' or 'union'
    uint16_t sflags = outer_flags, salign = 0;
    {
        uint8_t ak = cur.kind();
        if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM) {
            skip_gnu_attrs(cur, env, sflags, salign);
        }
    }

    uint32_t tid = 0;
    if (cur.kind() == TK_IDENT) {
        tid = tag_type(cur, env, cur.pos, is_union ? TK_UNION : TK_STRUCT, cur.kind(1) == TK_LBRACE || cur.kind(1) == TK_SEMI);
        cur.pos++;
    } else {
        TypeRec tr{};
        tr.kind = is_union ? TY_UNION : TY_STRUCT;
        tr.is_complete = 0; tr.align = 1; tr.size = 0;
        tid = tu_alloc_type(env, tr);
    }

    if (cur.kind() != TK_LBRACE) return tid;

    // Defer top-level struct/union definitions (including anonymous nested structs/unions & builtin sizeof!) to parallel Phase 3B-Struct!
    DeclScratchHdr* ds = (DeclScratchHdr*)cur.dscr;
    if (depth <= 1 && env.single_threaded && ds && ds->deferred_structs && ds->deferred_struct_cnt &&
        !env.types[tid].is_complete && env.types[tid].base == 0) {
        uint32_t lb = cur.pos;
        uint32_t rb = (cur.ts->d_match && cur.ts->d_match[lb] != UINT32_MAX && cur.ts->d_match[lb] < cur.end)
                      ? cur.ts->d_match[lb] : UINT32_MAX;
        if (rb != UINT32_MAX && rb > lb + 4u && rb - lb <= 16384u) {
            bool defer_ok = true;
            const uint8_t* kinds = cur.kinds;
            for (uint32_t p = lb + 1u; p < rb; p++) {
                if (struct_token_order(kinds, p, rb) != 0u) { defer_ok = false; break; }
            }
            if (defer_ok) {
                uint32_t ds_idx = atomicAdd(ds->deferred_struct_cnt, 1u);
                if (ds_idx < ds->max_deferred_structs) {
                    cur.pos = rb + 1u;
                    uint8_t ak = cur.kind();
                    if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM) {
                        skip_gnu_attrs(cur, env, sflags, salign);
                    }
                    ds->deferred_structs[ds_idx] = {
                        ds->cur_tu_id, tid, lb, rb, sflags, salign,
                        is_union ? (uint8_t)1 : (uint8_t)0, 0, 0, env.pack_align
                    };
                    env.types[tid].base = ds_idx + 1u;
                    return tid;
                }
            }
        }
    }

    cur.pos++; // consume '{'
    env.types[tid].base = 0u; // see claim_inner_tags(): here it is

    // Collect fields in per-worker VRAM scratchpad (zero 8KB stack array!)
    uint32_t fmark = ds ? ds->field_sp : 0;
    uint32_t fcap_tot = ds ? (ds->field_cap ? ds->field_cap : (ds->is_hdr_only ? 0u : FIELD_STACK_CAP)) : 0u;
    uint32_t fcap  = (ds && fmark < fcap_tot) ? (fcap_tot - fmark) : 0u;
    uint32_t lb    = cur.pos - 1u;
    uint32_t rb    = cur.ts->d_match ? cur.ts->d_match[lb] : UINT32_MAX;
    uint32_t want  = (rb != UINT32_MAX) ? count_struct_members(*cur.ts, lb, rb) : 256u;
    if (want > fcap && ds && !ds->is_hdr_only) atomicOr(&env.overflow, 1u << TBL_FIELDS);
    uint32_t max_lf = (fcap < want) ? fcap : want;
    FieldRec* fbase_ptr = ds ? (ds->fbuf ? ds->fbuf : (ds->is_hdr_only ? nullptr : ((DeclScratch*)ds)->field_stack)) : nullptr;
    FieldRec* lfields = fbase_ptr ? (fbase_ptr + fmark) : nullptr;
    int nf = 0;
    if (ds) ds->field_sp = fmark + max_lf; // reserve slice across nested struct parses!

    while (cur.pos < cur.end && cur.kind() != TK_RBRACE) {
        uint32_t f_before = cur.pos;
        if (cur.match(TK_SEMI)) continue;
        if (try_parse_pragma_pack(cur, env)) continue;
        if (cur.kind() == TK_STATIC_ASSERT) {
            cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN); cur.match(TK_SEMI); continue;
        }
        // Inline 85% fast-path for simple struct fields (`[const|volatile] <builtin|typedef|struct tag> [*] IDENT ([INT])? ;`)
        // Eliminates BOTH __noinline__ parse_type_specifiers AND __noinline__ parse_declarator on 85% of all struct fields!
        {
            const uint8_t* kinds = cur.kinds;
            uint32_t p = cur.pos, end_p = cur.end;
            bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
            int lc = 0;
            uint32_t ctid = UINT32_MAX;
            bool ok = true;
            while (p < end_p) {
                uint8_t pk = __ldg(kinds + p);
                if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT) { p++; continue; }
                if (pk == TK_VOID) { hv = true; p++; continue; }
                if (pk == TK_BOOL) { hb = true; p++; continue; }
                if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
                if (pk == TK_SHORT) { hs = true; p++; continue; }
                if (pk == TK_INT_KW) { hi = true; p++; continue; }
                if (pk == TK_LONG) { lc++; p++; continue; }
                if (pk == TK_FLOAT_KW) { hf = true; p++; continue; }
                if (pk == TK_DOUBLE) { hd = true; p++; continue; }
                if (pk == TK_SIGNED) { hsg = true; p++; continue; }
                if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
                if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1 < end_p && __ldg(kinds + p + 1) == TK_IDENT) {
                    uint8_t k2 = (p + 2 < end_p) ? __ldg(kinds + p + 2) : TK_EOF;
                    if (k2 != TK_LBRACE && k2 != TK_ATTRIBUTE && ctid == UINT32_MAX) {
                        ctid = tag_type(cur, env, p + 1, pk, false);
                        p += 2;
                        continue;
                    }
                    ok = false; break;
                }
                if (pk == TK_IDENT) {
                    uint64_t ih = __ldg(cur.vals + p);
                    if (ih == decl_fnv1a_cstr("__seg_gs") || ih == decl_fnv1a_cstr("__seg_fs")) { ok = false; break; }
                    if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                        uint32_t td_tid = 0;
                        if (tu_lookup_typedef_tid(env, cur.src, ih, cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p), td_tid)) {
                            ctid = td_tid;
                            p++;
                            continue;
                        }
                    }
                    break;
                }
                if (pk == TK_STAR || pk == TK_LPAREN) break;
                ok = false; break;
            }
            if (ok && (ctid != UINT32_MAX || hv || hb || hc || hs || hi || hf || hd || hsg || hu || lc > 0)) {
                uint32_t btid = (ctid != UINT32_MAX) ? ctid :
                                hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                                hd ? (lc > 0 ? TID_F80 : TID_F64) :
                                hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                                hs ? (hu ? TID_U16 : TID_I16) :
                                (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                                hu ? TID_U32 : TID_I32;
                uint32_t qtid = btid;
                while (p < end_p && __ldg(kinds + p) == TK_STAR) {
                    qtid = tu_make_ptr(env, qtid);
                    p++;
                    while (p < end_p) {
                        uint8_t qk = __ldg(kinds + p);
                        if (qk == TK_CONST || qk == TK_VOLATILE || qk == TK_RESTRICT) p++;
                        else break;
                    }
                }
                if (p < end_p && __ldg(kinds + p) == TK_IDENT) {
                    uint32_t nt = p++;
                    uint8_t nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
                    if (nk == TK_SEMI) {
                        if ((uint32_t)nf < max_lf && lfields) {
                            FieldRec f{};
                            f.type_id   = qtid;
                            f.name_hash = __ldg(cur.vals + nt);
                            f.name_off  = __ldg(cur.offs + nt);
                            f.name_len  = __ldg(cur.lens + nt);
                            lfields[nf++] = f;
                        }
                        cur.pos = p + 1;
                        continue;
                    }
                    if (nk == TK_LBRACK && p + 3 < end_p &&
                        __ldg(kinds + p + 1) == TK_INT && __ldg(kinds + p + 2) == TK_RBRACK &&
                        __ldg(kinds + p + 3) == TK_SEMI) {
                        uint32_t alen = (uint32_t)__ldg(cur.vals + p + 1);
                        uint32_t atid = tu_make_array(env, qtid, alen, true);
                        if ((uint32_t)nf < max_lf && lfields) {
                            FieldRec f{};
                            f.type_id   = atid;
                            f.name_hash = __ldg(cur.vals + nt);
                            f.name_off  = __ldg(cur.offs + nt);
                            f.name_len  = __ldg(cur.lens + nt);
                            lfields[nf++] = f;
                        }
                        cur.pos = p + 4;
                        continue;
                    }
                } else if (p < end_p && __ldg(kinds + p) == TK_LPAREN) {
                    uint32_t fp_p = p;
                    uint32_t fntid = 0, fnnt = UINT32_MAX;
                    if (try_parse_fast_fnptr_field_dev(*cur.ts, env, qtid, fp_p, end_p, false, fntid, fnnt) &&
                        fp_p < end_p && __ldg(kinds + fp_p) == TK_SEMI) {
                        if ((uint32_t)nf < max_lf && lfields) {
                            FieldRec f{};
                            f.type_id   = fntid;
                            f.name_hash = __ldg(cur.vals + fnnt);
                            f.name_off  = __ldg(cur.offs + fnnt);
                            f.name_len  = __ldg(cur.lens + fnnt);
                            lfields[nf++] = f;
                        }
                        cur.pos = fp_p + 1u;
                        continue;
                    }
                }
            }
        }
        uint16_t ff = 0, fa = 0;
        uint32_t base_tid = parse_type_specifiers(cur, env, ff, fa, depth + 1);
        if (cur.match(TK_SEMI)) {
            // Anonymous struct/union member!
            if ((env.types[base_tid].kind == TY_STRUCT || env.types[base_tid].kind == TY_UNION) && (uint32_t)nf < max_lf && lfields) {
                FieldRec f{};
                f.type_id = base_tid; f.is_anon = 1;
                f.offset = fa; f.pad = (ff & SF_PACKED) ? 1 : 0; // stash per-field align/packed until layout!
                lfields[nf++] = f;
            }
            continue;
        }
        while (cur.pos < cur.end && cur.kind() != TK_SEMI && cur.kind() != TK_RBRACE) {
            uint32_t d_before = cur.pos;
            uint32_t name_tok = UINT32_MAX;
            uint16_t dff = ff, dfa = fa;
            uint32_t ftid = base_tid;
            // Inline fast-path for simple struct fields (`[*] IDENT ;` or `[*] IDENT ,`) — skips __noinline__ parse_declarator!
            {
                uint32_t p = cur.pos, end_p = cur.end;
                const uint8_t* kinds = cur.kinds;
                uint32_t qtid = base_tid;
                bool fast_ok = false;
                while (p < end_p && __ldg(kinds + p) == TK_STAR) {
                    qtid = tu_make_ptr(env, qtid);
                    p++;
                    while (p < end_p) {
                        uint8_t pk = __ldg(kinds + p);
                        if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT) p++;
                        else break;
                    }
                }
                if (p < end_p && __ldg(kinds + p) == TK_IDENT) {
                    uint8_t nk = (p + 1 < end_p) ? __ldg(kinds + p + 1) : TK_EOF;
                    if (nk == TK_SEMI || nk == TK_COMMA) {
                        ftid = qtid;
                        name_tok = p;
                        cur.pos = p + 1;
                        fast_ok = true;
                        if ((uint32_t)nf < max_lf && lfields) {
                            FieldRec f{};
                            f.type_id   = ftid;
                            f.offset    = dfa; f.pad = (dff & SF_PACKED) ? 1 : 0;
                            f.name_hash = __ldg(cur.vals + name_tok);
                            f.name_off  = __ldg(cur.offs + name_tok);
                            f.name_len  = __ldg(cur.lens + name_tok);
                            lfields[nf++] = f;
                        }
                        if (nk == TK_COMMA) { cur.pos++; continue; }
                        break;
                    }
                }
                if (fast_ok) break;
            }
            if (cur.kind() != TK_COLON) {
                ftid = parse_declarator(cur, env, base_tid, name_tok, true, depth + 1, nullptr, &dff, &dfa);
            }
            uint8_t bw = 0;
            bool is_bf = false;
            if (cur.match(TK_COLON)) {
                is_bf = true;
                int64_t w = parse_const_expr(cur, env, depth + 1);
                if (w < 0) w = 0;
                if (w > 64) w = 64;
                bw = (uint8_t)w;
            }
            skip_gnu_attrs(cur, env, dff, dfa);
            if ((uint32_t)nf < max_lf && lfields) {
                FieldRec f{};
                f.type_id = ftid;
                f.bit_width = is_bf ? (bw == 0 ? 255 : bw) : 0; // 255 marks zero-width bitfield :0!
                f.offset = dfa; f.pad = (dff & SF_PACKED) ? 1 : 0; // stash per-field align/packed until layout!
                if (name_tok != UINT32_MAX) {
                    f.name_hash = cur.ts->d_val[name_tok];
                    f.name_off  = cur.ts->d_off[name_tok];
                    f.name_len  = cur.ts->d_len[name_tok];
                } else if (!is_bf && (env.types[ftid].kind == TY_STRUCT || env.types[ftid].kind == TY_UNION)) {
                    f.is_anon = 1;
                }
                lfields[nf++] = f;
            }
            if (!cur.match(TK_COMMA)) break;
            if (cur.pos == d_before) break;
        }
        cur.match(TK_SEMI);
        if (cur.pos == f_before) cur.pos++; // progress guarantee!
    }
    cur.match(TK_RBRACE);
    {
        uint8_t ak = cur.kind();
        if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM) {
            skip_gnu_attrs(cur, env, sflags, salign);
        }
    }

    bool packed = (sflags & SF_PACKED) != 0;

    // Layout struct/union fields per System V AMD64 ABI (including bitfields!)
    uint32_t fstart = env.single_threaded ? (env.num_fields += (uint32_t)nf, env.num_fields - (uint32_t)nf)
                                          : atomicAdd(&env.num_fields, (uint32_t)nf);
    for (int i = 0; i < nf; i++) {
        if (env.single_threaded) {
            uint32_t ftid = lfields[i].type_id;
            if (ftid < env.max_types) {
                const TypeRec& ft0 = env.types[ftid];
                if ((!ft0.is_complete && (ft0.kind == TY_STRUCT || ft0.kind == TY_UNION) && ft0.base > 0) ||
                    ft0.kind == TY_ARRAY) {
                    ensure_type_complete(env, cur.ts, ftid, cur.dscr, 0);
                }
            }
        }
        if (fstart + (uint32_t)i < env.max_fields) env.fields[fstart + (uint32_t)i] = lfields[i];
    }
    uint32_t stored_nf = (fstart < env.max_fields) ? ((fstart + (uint32_t)nf <= env.max_fields) ? (uint32_t)nf : (env.max_fields - fstart)) : 0;
    TypeRec& st = env.types[tid];
    st.members_start = (stored_nf > 0) ? fstart : 0;
    st.members_count = stored_nf;
    const uint8_t pack = (ds && ds->has_pack) ? ds->pack_align : env.pack_align;
    if (env.single_threaded) {
        layout_struct_fields_dev(env, tid, is_union, packed, salign, true, pack);
    } else {
        if (!layout_struct_fields_dev(env, tid, is_union, packed, salign, false, pack)) {
            if (ds && ds->deferred_structs && ds->deferred_struct_cnt) {
                uint32_t ds_idx = atomicAdd(ds->deferred_struct_cnt, 1u);
                if (ds_idx < ds->max_deferred_structs) {
                    ds->deferred_structs[ds_idx] = {
                        ds->cur_tu_id, tid, 0, 0, sflags, salign,
                        is_union ? (uint8_t)1 : (uint8_t)0, 0, 1, pack
                    };
                    st.base = ds_idx + 1u;
                } else {
                    layout_struct_fields_dev(env, tid, is_union, packed, salign, true, pack);
                }
            } else {
                layout_struct_fields_dev(env, tid, is_union, packed, salign, true, pack);
            }
        }
    }
    if (ds) ds->field_sp = fmark;
    return tid;
}

// ============================================================
// Declaration Specifiers Parser
// ============================================================
static __device__ __noinline__ uint32_t parse_type_specifiers(
    TokCursor& cur, TuEnv& env, uint16_t& out_flags, uint16_t& out_align, int depth,
    const LocalTypedefTable* ltabs, DeclAttrInfo* attr)
{
    uint16_t fl = 0, al = 0;
    bool has_void = false, has_bool = false, has_char = false, has_short = false;
    bool has_int = false, has_float = false, has_double = false;
    bool has_signed = false, has_unsigned = false, has_int128 = false, has_complex = false, has_atomic = false;
    int  long_cnt = 0;
    uint32_t custom_tid = UINT32_MAX;
    DeclAttrInfo own_attr{};
    if (!attr) attr = &own_attr;
    // The members of a struct in a function see its variables and typedefs, whoever asks.
    LocalTypedefTable of_function;
    if (!ltabs) if (const LocalNames* ln = LocalNames::of(cur)) { of_function = ln->table(); ltabs = &of_function; }

    const uint8_t* kinds = cur.kinds;
    uint32_t pos = cur.pos;
    uint32_t end = cur.end;

    while (pos < end) {
        uint8_t k = __ldg(kinds + pos);
        switch (k) {
            case TK_EXTENSION: pos++; continue;
            case TK_NORETURN: fl |= SF_NORETURN; pos++; continue;
            case TK_THREAD:   fl |= SF_THREAD; pos++; continue;
            case TK_ATTRIBUTE: case TK_ALIGNAS: case TK_ASM:
                cur.pos = pos;
                skip_gnu_attrs(cur, env, fl, al, nullptr, nullptr, attr);
                pos = cur.pos;
                continue;
            case TK_TYPEDEF:  fl |= SF_TYPEDEF; pos++; continue;
            case TK_EXTERN:   fl |= SF_EXTERN;  pos++; continue;
            case TK_STATIC:   fl |= SF_STATIC;  pos++; continue;
            case TK_INLINE:   fl |= SF_INLINE;  pos++; continue;
            case TK_REGISTER: fl |= SF_REGISTER; pos++; continue;
            case TK_CONST:    fl |= SF_CONST;   pos++; continue;
            case TK_VOLATILE: fl |= SF_VOLATILE; pos++; continue;
            case TK_AUTO: case TK_RESTRICT:
                pos++; continue;
            case TK_COMPLEX:  has_complex = true; pos++; continue;
            case TK_VOID:     has_void = true; pos++; continue;
            case TK_BOOL:     has_bool = true; pos++; continue;
            case TK_CHAR_KW:  has_char = true; pos++; continue;
            case TK_SHORT:    has_short = true; pos++; continue;
            case TK_INT_KW:   has_int = true; pos++; continue;
            case TK_LONG:     long_cnt++; pos++; continue;
            case TK_FLOAT_KW: case TK_FLOAT32: has_float = true; pos++; continue;
            case TK_DOUBLE: case TK_FLOAT64: case TK_FLOAT32X: has_double = true; pos++; continue;
            case TK_FLOAT64X: has_double = true; long_cnt = 1; pos++; continue;
            case TK_SIGNED:   has_signed = true; pos++; continue;
            case TK_UNSIGNED: has_unsigned = true; pos++; continue;
            case TK_INT128:   has_int128 = true; pos++; continue;
            case TK_BUILTIN_VA_LIST: custom_tid = TID_VA_LIST; pos++; continue;
            case TK_STRUCT:
            case TK_UNION: {
                // Inline 95% fast-path for forward `struct/union IDENT` (zero __noinline__ call, zero GDDR6 on SMEM hit!)
                if (pos + 1 < end && __ldg(kinds + pos + 1) == TK_IDENT) {
                    uint8_t k2 = (pos + 2 < end) ? __ldg(kinds + pos + 2) : TK_EOF;
                    if (k2 != TK_LBRACE && k2 != TK_ATTRIBUTE) {
                        custom_tid = tag_type(cur, env, pos + 1, k, k2 == TK_SEMI);
                        pos += 2;
                        continue;
                    }
                }
                cur.pos = pos;
                custom_tid = parse_struct_or_union(cur, env, k == TK_UNION, fl, depth + 1);
                pos = cur.pos;
                continue;
            }
            case TK_ENUM: {
                if (pos + 1 < end && __ldg(kinds + pos + 1) == TK_IDENT) {
                    uint8_t k2 = (pos + 2 < end) ? __ldg(kinds + pos + 2) : TK_EOF;
                    if (k2 != TK_LBRACE && k2 != TK_ATTRIBUTE) {
                        custom_tid = tag_type(cur, env, pos + 1, k, false);
                        pos += 2;
                        continue;
                    }
                }
                cur.pos = pos;
                custom_tid = parse_enum_spec(cur, env, depth + 1);
                pos = cur.pos;
                continue;
            }
            case TK_TYPEOF: {
                cur.pos = pos + 1;
                if (cur.kind() == TK_LPAREN) {
                    uint32_t save = cur.pos;
                    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    uint32_t end_p = (cur.pos > save) ? (cur.pos - 1) : save;
                    TokCursor tc{cur.ts, save + 1, end_p, cur.dscr};
                    uint32_t rtid = resolve_expr_type_id(tc, env, ltabs, depth + 1);
                    if (rtid == UINT32_MAX) tu_decl_error(env, cur.ts, pos, ERR_EXPRESSION);
                    custom_tid = (rtid != UINT32_MAX) ? rtid : TID_I64;
                }
                pos = cur.pos;
                continue;
            }
            case TK_IDENT: {
                uint64_t h = __ldg(cur.vals + pos);
                if (h == decl_fnv1a_cstr("__seg_gs")) { fl |= SF_SEG_GS; pos++; continue; }
                if (h == H_ATOMIC) {
                    has_atomic = true;
                    if (pos + 1 < end && __ldg(kinds + pos + 1) == TK_LPAREN && custom_tid == UINT32_MAX) { // _Atomic(type)
                        cur.pos = pos + 2;
                        custom_tid = parse_type_name(cur, env, depth + 1, ltabs);
                        cur.match(TK_RPAREN);
                        pos = cur.pos;
                    } else pos++;
                    continue;
                }
                if (h == decl_fnv1a_cstr("__seg_fs")) { fl |= SF_SEG_FS; pos++; continue; }
                // Only treat as typedef name if we haven't already seen a type specifier!
                if (custom_tid == UINT32_MAX && !has_void && !has_bool && !has_char &&
                    !has_short && !has_int && !has_float && !has_double && !has_signed &&
                    !has_unsigned && long_cnt == 0 && !has_int128 && !has_complex) {
                    uint32_t off = __ldg(cur.offs + pos);
                    uint32_t len = __ldg(cur.lens + pos);
                    if (ltabs) {
                        int32_t ltid = ltabs->find(cur.src, h, cur.src + off, len);
                        if (ltid >= 0) {
                            custom_tid = (uint32_t)ltid;
                            pos++;
                            continue;
                        }
                    }
                    uint32_t td_tid = 0;
                    if (tu_lookup_typedef_tid(env, cur.src, h, cur.src + off, len, td_tid)) {
                        custom_tid = td_tid;
                        pos++;
                        continue;
                    }
                }
                goto done_specs;
            }
            default:
                goto done_specs;
        }
    }
done_specs:
    cur.pos = pos;
    out_flags = fl;
    out_align = al;
    uint32_t res_tid = TID_I32;
    // Old C has `static x;` and `f() {}` without a type, but one name after another starts with a type.
    if (custom_tid == UINT32_MAX && cur.kind() == TK_IDENT && !has_void && !has_bool && !has_char && !has_short && !has_int && !has_float && !has_double &&
        !has_signed && !has_unsigned && long_cnt == 0 && !has_int128 && !has_complex && (cur.kind(1) == TK_IDENT || (cur.kind(1) == TK_STAR && !ltabs))) {
        tu_decl_error(env, cur.ts, cur.pos, ERR_TYPE_NAME);
    }
    if (custom_tid != UINT32_MAX) {
        res_tid = custom_tid;
    } else if (has_void)   res_tid = TID_VOID;
    else if (has_bool)   res_tid = TID_BOOL;
    else if (has_float)  res_tid = TID_F32;
    else if (has_double) res_tid = (long_cnt > 0) ? TID_F80 : TID_F64;
    else if (has_char)   res_tid = (has_unsigned || (!has_signed && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8;
    else if (has_short)  res_tid = has_unsigned ? TID_U16 : TID_I16;
    else if (has_int128) res_tid = has_unsigned ? TID_U128 : TID_I128;
    else if (long_cnt >= 1) res_tid = has_unsigned ? TID_U64 : TID_I64;
    else if (has_unsigned) res_tid = TID_U32;
    else if (has_complex && !has_int && !has_signed) res_tid = TID_F64;
    if (has_complex) res_tid = tu_make_group(env, TY_COMPLEX, res_tid, 2u);
    if (attr->mode_bytes != 0 || attr->vector_bytes != 0) res_tid = tu_apply_type_attrs(env, cur, res_tid, *attr);
    if (has_atomic) {
        ensure_type_complete(env, cur.ts, res_tid, cur.dscr, 0);
        res_tid = tu_make_atomic(env, res_tid);
    }
    if (fl & (SF_SEG_GS | SF_SEG_FS)) {
        if (res_tid < env.max_types && !env.types[res_tid].is_complete &&
            (env.types[res_tid].kind == TY_STRUCT || env.types[res_tid].kind == TY_UNION)) {
            ensure_type_complete(env, cur.ts, res_tid, cur.dscr, 0);
        }
        res_tid = tu_make_addr_space(env, res_tid, (fl & SF_SEG_GS) ? 1 : 2);
    }
    return res_tid;
}

// ============================================================
// C99 Declarator Parser (pointers, arrays, function prototypes, grouped (*p)(...))
// ============================================================
// Uses a clean 2-step wrapper stack so `int (*fp[4])(int, char*)` builds the exact type bottom-up!
// Compact 8-byte DeclSuffix (3x smaller HIP local stack frame on every recursive declarator!)
// True if the expression at the cursor is an integer constant beyond doubt, up to the token `stop` or a comma.
static __device__ __noinline__ bool tu_known_constant(TokCursor cur, TuEnv& env, const LocalTypedefTable* ltabs, uint8_t stop, int64_t& out);

// Queues the check of a _Static_assert with these `(` and `)`. The types it asks for may still be incomplete.
__device__ __forceinline__ void queue_assert(DeferredGlobalInit* queue, uint32_t* queue_cnt, uint32_t queue_cap, uint32_t tu_id, uint32_t lparen, uint32_t rparen) {
    const uint32_t i = atomicAdd(queue_cnt, 1u);
    if (i < queue_cap) queue[i] = {tu_id, lparen - 1u, TID_I32, 0, 0, 0, lparen, rparen, 0, {INIT_ASSERT, 0, 0}};
}
// Handles the `_Static_assert` at token `pos`, and returns the token after it. The types it asks for
// may still be incomplete, so with a queue the check runs along with the initializers.
static __device__ __noinline__ uint32_t tu_static_assert(TuEnv& env, const TokenStreamSoA& ts, uint32_t tu_id, uint32_t pos, uint32_t end,
                                                         DeferredGlobalInit* queue, uint32_t* queue_cnt, uint32_t queue_cap) {
    uint32_t p = pos + 1u;
    if (p < end && __ldg(ts.d_kind + p) == TK_LPAREN) {
        int nest = 1;
        for (p++; p < end && nest > 0; p++) {
            const uint8_t k = __ldg(ts.d_kind + p);
            if (k == TK_LPAREN) nest++;
            else if (k == TK_RPAREN) nest--;
        }
        if (queue && queue_cnt) queue_assert(queue, queue_cnt, queue_cap, tu_id, pos + 1u, p - 1u);
    }
    if (p < end && __ldg(ts.d_kind + p) == TK_SEMI) p++;
    return p;
}
static __device__ __noinline__ void tu_check_assert(TuEnv& env, const TokenStreamSoA& ts, uint32_t lparen, uint32_t rparen, void* dscr, const LocalTypedefTable* ltabs) {
    int64_t v = 0;
    if (tu_known_constant(TokCursor{&ts, lparen + 1u, rparen, dscr}, env, ltabs, TK_COMMA, v) && v == 0) tu_decl_error(env, &ts, lparen - 1u, ERR_ASSERT);
}

// The type of a typedef with an `aligned` attribute. Its size stays what it was.
__device__ inline uint32_t tu_align_type(TuEnv& env, uint32_t tid, uint32_t align) {
    if (align <= env.types[tid].align) return tid;
    TypeRec t = env.types[tid];
    t.align = (uint16_t)align; t.ptr_tid = UINT32_MAX;
    return tu_alloc_type(env, t);
}

struct DeclSuffix {
    uint8_t  kind;   // 1 = array, 2 = func
    uint8_t  flags;  // bit 0 = array_complete / variadic
    uint8_t  fn_style; // for func: FN_*
    uint16_t pcnt;   // for func: param count
    uint32_t data;   // for array: array_len; for func: pstart
    uint32_t vla_start; // kind 1: tokens of a length that is no constant, if vla_end is not 0
    uint32_t vla_end;
};

static __device__ __noinline__ uint32_t parse_declarator(
    TokCursor& cur, TuEnv& env, uint32_t base_tid, uint32_t& out_name_tok, bool allow_abstract, int depth,
    const LocalTypedefTable* ltabs,
    uint16_t* io_flags, uint16_t* io_align, DeclAttrInfo* io_attr)
{
    if (gpu_stack_low(env.stack_bytes)) { tu_too_deep(env); return base_tid; }
    uint16_t df = 0, da = 0;
    uint16_t& rf = io_flags ? *io_flags : df;
    uint16_t& ra = io_align ? *io_align : da;
    uint8_t k0 = cur.kind();
    if (k0 == TK_ATTRIBUTE || k0 == TK_EXTENSION || k0 == TK_NORETURN || k0 == TK_THREAD || k0 == TK_ALIGNAS || k0 == TK_ASM) {
        skip_gnu_attrs(cur, env, rf, ra, io_attr ? &io_attr->asm_off : nullptr, io_attr ? &io_attr->asm_len : nullptr, io_attr);
    }

    // 1. Leading pointer stars `* [const|volatile|restrict|__attribute__(...)]*`
    uint32_t cur_tid = base_tid;
    while (cur.match(TK_STAR)) {
        cur_tid = tu_make_ptr(env, cur_tid);
        while (true) {
            uint8_t pk = cur.kind();
            if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT) cur.pos++;
            else if (pk == TK_IDENT && cur.tok_val() == H_ATOMIC) { cur_tid = tu_make_atomic(env, cur_tid); cur.pos++; }
            else if (pk == TK_ATTRIBUTE || pk == TK_EXTENSION || pk == TK_NORETURN || pk == TK_ALIGNAS) {
                skip_gnu_attrs(cur, env, rf, ra, io_attr ? &io_attr->asm_off : nullptr, io_attr ? &io_attr->asm_len : nullptr, io_attr);
            }
            else break;
        }
    }

    // 2. Direct declarator core: either `( nested_declarator )` or `IDENT` or empty (abstract)
    bool has_grouped = false;
    uint32_t group_start = 0, group_end = 0;

    uint8_t ck = cur.kind();
    if (ck == TK_IDENT) {
        out_name_tok = cur.pos++;
        // Zero-stack fast-path: simple scalar/pointer var or param (e.g. `int x`, `struct foo *p`)!
        uint8_t nk = cur.kind();
        if (nk != TK_LBRACK && nk != TK_LPAREN) return cur_tid;
    } else if (ck == TK_LPAREN) {
        // Disambiguate `(int a, ...)` (function params on abstract declarator) vs `(*fp)(...)` (grouped declarator)
        uint32_t next_pos = cur.pos + 1;
        bool is_func_params = false;
        if (allow_abstract) {
            if (next_pos < cur.end && cur.kinds[next_pos] == TK_RPAREN) {
                is_func_params = true;
            } else {
                TokCursor probe{cur.ts, next_pos, cur.end};
                while (probe.kind() == TK_ATTRIBUTE) { probe.pos++; probe.skip_balanced(TK_LPAREN, TK_RPAREN); } // `(__attribute__((ms_abi)) *f)(int)`
                if (is_type_start(probe, env) || probe.kind() == TK_ELLIPSIS) is_func_params = true;
            }
        }
        if (!is_func_params) {
            has_grouped = true;
            group_start = cur.pos + 1;
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            group_end = cur.pos - 1;
            if (cur.kinds[group_start] == TK_ATTRIBUTE) {
                TokCursor attrs{cur.ts, group_start, group_end, cur.dscr};
                uint16_t gf = 0, ga = 0;
                skip_gnu_attrs(attrs, env, gf, ga);
                rf |= gf & SF_MS_ABI;
            }
        }
    } else if (ck != TK_LBRACK) {
        // Abstract scalar/pointer with no suffixes -> return immediately!
        return cur_tid;
    }

    // 3. Suffixes: `[N]` arrays and `(params...)` functions
    DeclSuffix sufs[12];
    int nsuf = 0;

    while (cur.pos < cur.end && nsuf < 12) {
        if (cur.kind() == TK_LBRACK) {
            cur.pos++;
            while (cur.kind() == TK_STATIC || cur.kind() == TK_CONST || cur.kind() == TK_RESTRICT || cur.kind() == TK_VOLATILE) cur.pos++;
            DeclSuffix sf{};
            sf.kind = 1;
            if (cur.kind() == TK_RBRACK) {
                sf.flags = 0; sf.data = 0;
                cur.pos++;
            } else if (cur.kind() == TK_STAR && cur.kind(1) == TK_RBRACK) {
                sf.flags = 0; sf.data = 0;
                cur.pos += 2;
            } else {
                const uint32_t len_s = cur.pos;
                LocalNames* ln = LocalNames::of(cur);
                LocalTypedefTable lt{};
                if (ln && !ltabs) lt = ln->table();
                ConstEval ev{cur, env, depth + 2, ltabs ? ltabs : ln ? &lt : nullptr};
                int64_t len = ev.eval_cond();
                if (ev.failed || cur.kind() != TK_RBRACK) { // C99 6.7.5.2p4: a variable length
                    int nest = 0;
                    for (cur.pos = len_s; cur.pos < cur.end && !(nest == 0 && cur.kind() == TK_RBRACK); cur.pos++) {
                        if (cur.kind() == TK_LBRACK) nest++;
                        else if (cur.kind() == TK_RBRACK) nest--;
                    }
                    len = 0;
                    sf.vla_start = len_s;
                    sf.vla_end   = cur.pos;
                }
                if (len < 0 || len > 0xFFFFFFFFll) {
                    int64_t v = 0;
                    if (tu_known_constant(TokCursor{cur.ts, len_s, cur.end, cur.dscr}, env, ltabs, TK_RBRACK, v) && (v < 0 || v > 0xFFFFFFFFll)) tu_decl_error(env, cur.ts, len_s, ERR_ARRAY_SIZE);
                    if (len < 0) len = 0;
                }
                sf.flags = 1;
                sf.data = (uint32_t)len;
                cur.match(TK_RBRACK);
            }
            sufs[nsuf++] = sf;
        } else if (cur.kind() == TK_LPAREN) {
            cur.pos++;
            DeclSuffix sf{};
            sf.kind = 2;
            DeclScratchHdr* ds = (DeclScratchHdr*)cur.dscr;
            uint32_t pmark = ds ? ds->param_sp : 0;
            uint32_t pcap_tot = ds ? (ds->param_cap ? ds->param_cap : (ds->is_hdr_only ? 0u : 256u)) : 0u;
            uint32_t pcap  = (ds && pmark < pcap_tot) ? (pcap_tot - pmark) : 0u;
            uint32_t max_lp = (pcap < 32u) ? pcap : 32u;
            FuncParamRec* pbase_ptr = ds ? (ds->pbuf ? ds->pbuf : (ds->is_hdr_only ? nullptr : ((DeclScratch*)ds)->param_stack)) : nullptr;
            FuncParamRec* lp = pbase_ptr ? (pbase_ptr + pmark) : nullptr;
            // A list that does not fit the stack of parameters goes straight to the pool.
            uint32_t n_listed = 1u;
            {
                int nest = 0;
                for (uint32_t p = cur.pos; p < cur.end && nest >= 0; p++) {
                    const uint8_t k = __ldg(cur.kinds + p);
                    if (k == TK_LPAREN || k == TK_LBRACE) nest++;
                    else if (k == TK_RPAREN || k == TK_RBRACE) nest--;
                    else if (k == TK_COMMA && nest == 0) n_listed++;
                }
            }
            const bool in_pool = n_listed > max_lp;
            uint32_t pstart = 0;
            if (in_pool) {
                pstart = env.single_threaded ? (env.num_params += n_listed, env.num_params - n_listed) : atomicAdd(&env.num_params, n_listed);
                const bool fits = pstart + n_listed <= env.max_params; // if not, the batch is compiled again with a larger pool
                lp = fits ? env.params + pstart : nullptr;
                max_lp = fits ? n_listed : 0u;
            } else if (ds) ds->param_sp = pmark + max_lp;
            int np = 0;
            bool variadic = false;

            if (cur.kind() == TK_IDENT && (cur.kind(1) == TK_COMMA || cur.kind(1) == TK_RPAREN) && !is_type_start(cur, env, ltabs)) sf.fn_style = FN_OLD_STYLE;
            if (cur.kind() == TK_VOID && cur.kind(1) == TK_RPAREN) {
                cur.pos += 2; // (void) -> 0 params
                sf.fn_style = FN_NO_PARAMS;
            } else if (cur.kind() == TK_RPAREN) {
                cur.pos++; // () -> unspecified/0 params
            } else {
                const uint8_t* kinds = cur.kinds;
                uint32_t end_p = cur.end;
                while (cur.pos < end_p && __ldg(kinds + cur.pos) != TK_RPAREN) {
                    if (cur.match(TK_ELLIPSIS)) { variadic = true; break; }
                    // Inline 85% fast-path for simple parameters (`[const|volatile] <builtin|typedef|struct tag> [*] [IDENT] [,|)]`)
                    // Eliminates 2 __noinline__ recursive calls per parameter!
                    uint32_t p = cur.pos;
                    uint32_t ptid = UINT32_MAX;
                    uint32_t pntok = UINT32_MAX;
                    bool fast_param = false;
                    {
                        bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
                        int lc = 0;
                        uint32_t ctid = UINT32_MAX;
                        bool ok = true;
                        while (p < end_p) {
                            uint8_t pk = __ldg(kinds + p);
                            if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_REGISTER) { p++; continue; }
                            if (pk == TK_VOID) { hv = true; p++; continue; }
                            if (pk == TK_BOOL) { hb = true; p++; continue; }
                            if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
                            if (pk == TK_SHORT) { hs = true; p++; continue; }
                            if (pk == TK_INT_KW) { hi = true; p++; continue; }
                            if (pk == TK_LONG) { lc++; p++; continue; }
                            if (pk == TK_FLOAT_KW || pk == TK_FLOAT32) { hf = true; p++; continue; }
                            if (pk == TK_DOUBLE || pk == TK_FLOAT64 || pk == TK_FLOAT32X) { hd = true; p++; continue; }
                            if (pk == TK_FLOAT64X) { hd = true; lc = 1; p++; continue; }
                            if (pk == TK_SIGNED) { hsg = true; p++; continue; }
                            if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
                            if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1 < end_p && __ldg(kinds + p + 1) == TK_IDENT) {
                                uint8_t k2 = (p + 2 < end_p) ? __ldg(kinds + p + 2) : TK_EOF;
                                if (k2 != TK_LBRACE && k2 != TK_ATTRIBUTE && ctid == UINT32_MAX) {
                                    ctid = tag_type(cur, env, p + 1, pk, false);
                                    p += 2;
                                    continue;
                                }
                                ok = false; break;
                            }
                            if (pk == TK_IDENT && ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                                uint32_t td_tid = 0;
                                if (tu_lookup_typedef_tid(env, cur.src, __ldg(cur.vals + p), cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p), td_tid)) {
                                    ctid = td_tid;
                                    p++;
                                    continue;
                                }
                                break;
                            }
                            if (pk == TK_STAR || pk == TK_IDENT || pk == TK_COMMA || pk == TK_RPAREN) break;
                            ok = false; break;
                        }
                        if (ok) {
                            uint32_t pbase = (ctid != UINT32_MAX) ? ctid :
                                             hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                                             hd ? (lc > 0 ? TID_F80 : TID_F64) :
                                             hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                                             hs ? (hu ? TID_U16 : TID_I16) :
                                             (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                                             hu ? TID_U32 : TID_I32;
                            while (p < end_p && __ldg(kinds + p) == TK_STAR) {
                                pbase = tu_make_ptr(env, pbase);
                                p++;
                                while (p < end_p) {
                                    uint8_t qk = __ldg(kinds + p);
                                    if (qk == TK_CONST || qk == TK_VOLATILE || qk == TK_RESTRICT) p++;
                                    else break;
                                }
                            }
                            if (p < end_p && __ldg(kinds + p) == TK_IDENT) {
                                pntok = p++;
                            }
                            uint8_t endk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
                            if (endk == TK_COMMA || endk == TK_RPAREN) {
                                ptid = pbase;
                                cur.pos = p;
                                fast_param = true;
                            }
                        }
                    }
                    if (!fast_param) {
                        uint16_t pf = 0, pa = 0;
                        uint32_t pbase = parse_type_specifiers(cur, env, pf, pa, depth + 1);
                        pntok = UINT32_MAX;
                        ptid = parse_declarator(cur, env, pbase, pntok, true, depth + 1);
                        uint8_t ak = cur.kind();
                        if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM) {
                            skip_gnu_attrs(cur, env, pf, pa);
                        }
                    }
                    // Parameter array/function decay (C99 §6.7.5.3)
                    uint8_t pk = env.types[ptid].kind;
                    if (pk == TY_ARRAY) ptid = tu_make_ptr(env, env.types[ptid].base);
                    else if (pk == TY_FUNC) ptid = tu_make_ptr(env, ptid);
                    else if (pk == TY_VA_LIST) ptid = TID_VOIDPTR;
                    if ((uint32_t)np < max_lp && lp) {
                        FuncParamRec pr{};
                        pr.type_id = ptid;
                        if (pntok != UINT32_MAX) {
                            pr.name_hash = __ldg(cur.vals + pntok);
                            pr.name_off  = __ldg(cur.offs + pntok);
                            pr.name_len  = __ldg(cur.lens + pntok);
                        }
                        lp[np++] = pr;
                    }
                    if (!cur.match(TK_COMMA)) break;
                }
                cur.match(TK_RPAREN);
            }
            if (!in_pool) {
                pstart = env.single_threaded ? (env.num_params += (uint32_t)np, env.num_params - (uint32_t)np)
                                             : atomicAdd(&env.num_params, (uint32_t)np);
                for (int k = 0; k < np; k++) {
                    if (pstart + (uint32_t)k < env.max_params) env.params[pstart + (uint32_t)k] = lp[k];
                }
            }
            if (ds) ds->param_sp = pmark;
            uint32_t stored_np = (pstart < env.max_params) ? ((pstart + (uint32_t)np <= env.max_params) ? (uint32_t)np : (env.max_params - pstart)) : 0;
            sf.data = (stored_np > 0) ? pstart : 0;
            sf.pcnt = (uint16_t)stored_np;
            sf.flags = variadic ? 1 : 0;
            sufs[nsuf++] = sf;
        } else {
            break;
        }
    }

    // Apply suffixes RIGHT-TO-LEFT so `int a[4][8]` becomes array(4, array(8, int))!
    uint32_t wrapped = cur_tid;
    for (int i = nsuf - 1; i >= 0; i--) {
        if (sufs[i].kind == 1) {
            if (env.single_threaded && (sufs[i].flags & 1) != 0) {
                uint8_t wk = env.types[wrapped].kind;
                if ((wk == TY_STRUCT || wk == TY_UNION) && !env.types[wrapped].is_complete && env.types[wrapped].base > 0) {
                    ensure_type_complete(env, cur.ts, wrapped, (DeclScratchHdr*)cur.dscr, 0);
                }
            }
            wrapped = tu_make_array(env, wrapped, sufs[i].data, (sufs[i].flags & 1) != 0);
            if (sufs[i].vla_end != 0u) {
                TypeRec& vt = env.types[wrapped];
                vt.is_vla = VLA_TOKENS;
                vt.members_start = sufs[i].vla_start;
                vt.members_count = sufs[i].vla_end;
            }
        } else if (sufs[i].kind == 2) {
            TypeRec ft{};
            ft.kind = TY_FUNC; ft.is_complete = 1; ft.size = 8; ft.align = 8;
            ft.base = wrapped;
            ft.members_start = sufs[i].data;
            ft.members_count = sufs[i].pcnt;
            ft.is_variadic = (sufs[i].flags & 1) ? 1 : 0;
            ft.is_packed = sufs[i].fn_style;
            ft.is_atomic = (rf & SF_MS_ABI) ? 1 : 0; // see ty_is_ms_abi()
            wrapped = tu_alloc_type(env, ft);
        }
    }

    if (has_grouped) {
        TokCursor gcur{cur.ts, group_start, group_end, cur.dscr};
        wrapped = parse_declarator(gcur, env, wrapped, out_name_tok, allow_abstract, depth + 1, ltabs, io_flags, io_align, io_attr);
    }
    return wrapped;
}

static __device__ __noinline__ uint32_t parse_type_name(TokCursor& cur, TuEnv& env, int depth,
    const LocalTypedefTable* ltabs) {
    uint16_t fl = 0, al = 0;
    uint32_t base = parse_type_specifiers(cur, env, fl, al, depth + 1, ltabs);
    uint32_t dummy = UINT32_MAX;
    return parse_declarator(cur, env, base, dummy, true, depth + 1, ltabs);
}

// ============================================================
// Global Constant / Aggregate / Designated Initializer Emitter (.data / .rela.data)
// ============================================================
#include "gpu_init_list.hpp"

// Remembers the first initializer of the file that can't be compiled; the host reports it.
__device__ __noinline__ static void tu_init_error(TuEnv& env, const TokCursor& cur) {
    if (tu_was_too_deep(env, false)) return; // it will run again
    const uint32_t len = cur.tok_len() ? cur.tok_len() : 1u;
    if (env.single_threaded) {
        if (env.init_error_len != 0u) return;
        env.init_error_len = len;
    } else if (atomicCAS(&env.init_error_len, 0u, len) != 0u) return;
    env.init_error_off = cur.tok_off();
}

struct GlobalInitVal {
    int64_t  ival;
    double   fval;
    bool     is_float;
    bool     has_reloc;
    uint32_t reloc_target;
    uint8_t  reloc_tkind;
    uint64_t ival_hi; // of a 128-bit integer
    F80      x;       // a long double
};

// Next character of a string literal, for elements of elem_size bytes.
__device__ __noinline__ static uint32_t next_str_char(const char* s, uint32_t& i, uint32_t end, uint32_t elem_size) {
    const uint32_t c = (unsigned char)s[i++];
    if (c == '\\') return (uint32_t)decode_escape_char(s, i, end);
    if (elem_size == 1u || c < 0xC0u) return c;
    const uint32_t more = (c >= 0xF0u) ? 3u : (c >= 0xE0u) ? 2u : 1u; // UTF-8
    uint32_t v = c & (0x3Fu >> more);
    for (uint32_t k = 0; k < more && i < end; k++) v = (v << 6) | ((unsigned char)s[i++] & 0x3Fu);
    return v;
}

// Calls f(index, character) for the string literals at the cursor, which it steps over. Returns their
// length without the terminating zero.
template <class F>
__device__ __forceinline__ uint32_t for_each_str_char(TokCursor& cur, uint32_t elem_size, F&& f) {
    uint32_t n = 0;
    while (cur.kind() == TK_STR) {
        const char* s = cur.tok_str();
        const uint32_t len = cur.tok_len(), end = len ? len - 1u : 0u;
        uint32_t i = (cur.tok_flags() & TF_WIDE) ? 2u : 1u;
        while (i < end) {
            const uint32_t c = next_str_char(s, i, end, elem_size);
            if (elem_size == 2u && c > 0xFFFFu && c <= 0x10FFFFu) { // UTF-16
                f(n++, 0xD800u + ((c - 0x10000u) >> 10));
                f(n++, 0xDC00u + ((c - 0x10000u) & 0x3FFu));
            } else f(n++, c);
        }
        cur.pos++;
    }
    return n;
}

// Element type of the string literals at the cursor, or type of a character constant with a prefix.
// One prefix is enough for all adjacent strings (C99 6.4.5p4).
__device__ __noinline__ static uint32_t str_elem_tid(const TokCursor& cur) {
    uint32_t n = 0;
    do {
        if (!(cur.tok_flags(n) & TF_WIDE)) continue;
        const char prefix = *cur.tok_str(n);
        return prefix == 'L' ? ((cur.tok_flags(n) & TF_WCHAR16) ? TID_U16 : TID_I32) : prefix == 'U' ? TID_U32 : TID_U16;
    } while (cur.kind(++n) == TK_STR);
    return TID_I8;
}

static __device__ __noinline__ bool const_strcmp(TokCursor& cur, int64_t& out) {
    TokCursor c = cur;
    char text[2][64];
    c.pos++;
    if (!c.match(TK_LPAREN)) return false;
    for (int i = 0; i < 2; i++) {
        if (i == 1 && !c.match(TK_COMMA)) return false;
        int nest = 0;
        while (c.match(TK_LPAREN)) nest++;
        if (c.kind() != TK_STR || str_elem_tid(c) != TID_I8) return false;
        char* t = text[i];
        const uint32_t n = for_each_str_char(c, 1u, [t](uint32_t k, uint32_t ch) { if (k < 63u) t[k] = (char)ch; });
        if (n > 63u) return false;
        t[n] = 0;
        while (c.kind() == TK_STR) c.pos++;
        while (nest > 0 && c.match(TK_RPAREN)) nest--;
        if (nest) return false;
    }
    if (!c.match(TK_RPAREN)) return false;
    uint32_t k = 0;
    while (text[0][k] && text[0][k] == text[1][k]) k++;
    out = (int64_t)(uint8_t)text[0][k] - (int64_t)(uint8_t)text[1][k];
    out = (out > 0) - (out < 0);
    cur.pos = c.pos;
    return true;
}

// Stores the adjacent string literals at the cursor as one. out_len counts elements and includes the
// terminating zero; out_elem is their type.
__device__ __noinline__ static uint32_t emit_string_to_rodata(TokCursor& cur, TuEnv& env, uint32_t& out_len, uint32_t& out_elem) {
    out_elem = str_elem_tid(cur);
    const uint32_t size = env.types[out_elem].size;
    TokCursor count = cur;
    out_len = for_each_str_char(count, size, [](uint32_t, uint32_t) {}) + 1u;
    const uint32_t off = tu_alloc_rodata(env, out_len * size, size);
    auto put = [&](uint32_t i, uint32_t c) {
        for (uint32_t b = 0; b < size; b++) if (off + i * size + b < env.rodata_cap) env.rodata[off + i * size + b] = (uint8_t)(c >> (b * 8u));
    };
    for_each_str_char(cur, size, put);
    put(out_len - 1u, 0u);
    return off;
}

#include "gpu_expr_type.hpp"

#include "gpu_static_eval.hpp"

// Evaluates the initializer at the cursor for an object of type tid, and steps over it.
static __device__ __noinline__ GlobalInitVal eval_global_scalar_init(TokCursor& cur, TuEnv& env, uint32_t tid, const LocalTypedefTable* ltabs = nullptr) {
    const uint32_t start = cur.pos;
    StaticEval ev{cur, env, ltabs, false};
    const StaticVal v = ev.convert(ev.ternary(0), tid);
    const uint8_t k = cur.kind();
    if (ev.failed || !(k == TK_COMMA || k == TK_RBRACE || k == TK_SEMI || k == TK_RPAREN || k == TK_EOF)) {
        cur.pos = start;
        tu_init_error(env, cur);
        skip_init_expr(cur);
        return {};
    }
    return {v.i, v.f, ty_is_float(env.types[tid]), v.has_sym, v.target, v.tkind, v.hi, v.x};
}

__device__ inline void write_data_scalar(TuEnv& env, uint32_t data_off, uint32_t tid, const GlobalInitVal& v, uint8_t target_sec = SEC_DATA) {
    const TypeRec& t = env.types[tid];
    uint8_t* dst = env.data + data_off;
    if (data_off + t.size > env.data_cap) return;

    if (v.has_reloc && (t.size == 8 || t.size == 4)) {
        uint32_t ridx = env.single_threaded ? (env.num_data_relocs++) : atomicAdd(&env.num_data_relocs, 1u);
        if (ridx < env.max_data_relocs) {
            uint8_t rtype = (t.size == 8) ? R_X86_64_64 : R_X86_64_32S;
            env.data_relocs[ridx] = {data_off, v.reloc_target, (int32_t)v.ival, rtype, v.reloc_tkind, target_sec, 0};
        }
        for (uint32_t i = 0; i < t.size; i++) dst[i] = 0;
        return;
    }
    if (t.kind == TY_F32) {
        float fv = v.is_float ? (float)v.fval : (float)v.ival;
        uint32_t bits; memcpy(&bits, &fv, 4);
        memcpy(dst, &bits, 4);
    } else if (t.kind == TY_F80) {
        memcpy(dst, &v.x.man, 8);
        memcpy(dst + 8, &v.x.se, 2);
    } else if (ty_is_int128(t) || t.kind == TY_F128) {
        memcpy(dst, &v.ival, 8);
        memcpy(dst + 8, &v.ival_hi, 8);
    } else if (t.kind == TY_F64) {
        double dv = v.is_float ? v.fval : (double)v.ival;
        uint64_t bits; memcpy(&bits, &dv, 8);
        memcpy(dst, &bits, 8);
    } else {
        uint64_t u = (uint64_t)v.ival;
        if (t.kind == TY_BOOL) u = (u != 0) ? 1 : 0;
        for (uint32_t i = 0; i < t.size && i < 8; i++) dst[i] = (uint8_t)((u >> (i * 8)) & 0xFF);
    }
}

// The length of an array is no part of the question.
__device__ static bool same_aggregate(const TuEnv& env, uint32_t a, uint32_t b) {
    if (a == b) return true;
    const TypeRec& x = env.types[a];
    const TypeRec& y = env.types[b];
    if (x.kind != y.kind) return false;
    if (x.kind == TY_ARRAY) return x.base == y.base || same_aggregate(env, x.base, y.base);
    return (x.kind == TY_STRUCT || x.kind == TY_UNION) && x.members_count != 0 && x.members_start == y.members_start;
}

// Steps over `(T)` and parentheses in front of a braced list that is the whole initializer, as in
// `(T){...}` or `((T){...})`. Returns the number of parentheses that are left to close.
__device__ __noinline__ static int strip_literal_prefix(TokCursor& cur, TuEnv& env, uint32_t tid, const LocalTypedefTable* ltabs) {
    TokCursor p = cur;
    int parens = 0;
    while (p.kind() == TK_LPAREN) {
        TokCursor inner{p.ts, p.pos + 1u, p.end, p.dscr};
        if (is_type_start(inner, env, ltabs)) {
            p.pos++;
            const uint32_t lit = parse_type_name(p, env, 1, ltabs);
            if (!p.match(TK_RPAREN) || p.kind() != TK_LBRACE || !same_aggregate(env, lit, tid)) return 0;
            const uint32_t brace = p.pos;
            p.skip_balanced(TK_LBRACE, TK_RBRACE);
            for (int k = 0; k < parens; k++) if (!p.match(TK_RPAREN)) return 0;
            const uint8_t after = p.kind();
            if (after != TK_COMMA && after != TK_RBRACE && after != TK_SEMI && after != TK_EOF) return 0;
            cur.pos = brace;
            return parens;
        }
        p.pos++;
        parens++;
        if (p.kind() == TK_STR && env.types[tid].kind == TY_ARRAY && ty_is_int(env.types[env.types[tid].base])) { // char s[] = ("abc")
            cur.pos = p.pos;
            return parens;
        }
    }
    return 0;
}

// Writes initializers into env.data.
struct GlobalInitEmitter {
    TokCursor&               cur;
    TuEnv&                   env;
    uint8_t                  sec;
    const LocalTypedefTable* ltabs;
    uint32_t                 first_reloc; // of this object

    __device__ int  strip_literal(uint32_t tid) { return strip_literal_prefix(cur, env, tid, ltabs); }
    __device__ bool whole(uint32_t) const { return false; }
    __device__ void touch(uint32_t) {}
    __device__ void skip() { if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE); else skip_init_expr(cur); }
    __device__ void fail() { tu_init_error(env, cur); }
    __device__ void too_deep() { tu_too_deep(env); }

    __device__ __forceinline__ void put_int(uint32_t off, const TypeRec& t, uint64_t u) {
        if (t.kind == TY_BOOL) u = u != 0;
        if (off + t.size > env.data_cap) return;
        for (uint32_t b = 0; b < t.size; b++) env.data[off + b] = (uint8_t)(u >> (b * 8u));
    }

    // Plain numbers up to the next `,` or `}`, which make up most of all tables.
    __device__ uint32_t flat_prefix(uint32_t tid, uint32_t data_off) {
        const TypeRec& t = env.types[tid];
        const TypeRec& et = env.types[t.base];
        const uint32_t esz = et.size;
        const bool elem_is_int = ty_is_int(et);
        uint32_t idx = 0;
        // Tight register-only inner loop for flat integer literal arrays (metasound_data.h, dcadata.c, vvc/data.c!)
        if (elem_is_int && (esz == 1 || esz == 2 || esz == 4 || esz == 8)) {
            const uint8_t*  kinds = cur.kinds;
            const uint64_t* vals  = cur.vals;
            uint32_t p = cur.pos, end_p = cur.end;
            uint32_t alen = t.is_complete ? t.array_len : UINT32_MAX;
            bool is_bool = (et.kind == TY_BOOL);
            uint8_t* dbase = env.data;
            uint32_t dcap  = env.data_cap;
            while (p < end_p) {
                uint8_t k0 = __ldg(kinds + p);
                if (k0 == TK_RBRACE) break;
                uint64_t u;
                uint32_t np;
                if (k0 == TK_INT) {
                    uint8_t k1 = (p + 1 < end_p) ? __ldg(kinds + p + 1) : TK_EOF;
                    if (k1 != TK_COMMA && k1 != TK_RBRACE) break;
                    u = __ldg(vals + p);
                    np = (k1 == TK_COMMA) ? (p + 2) : (p + 1);
                } else if (k0 == TK_MINUS && p + 1 < end_p && __ldg(kinds + p + 1) == TK_INT) {
                    uint8_t k2 = (p + 2 < end_p) ? __ldg(kinds + p + 2) : TK_EOF;
                    if (k2 != TK_COMMA && k2 != TK_RBRACE) break;
                    u = (uint64_t)(-(int64_t)__ldg(vals + p + 1));
                    np = (k2 == TK_COMMA) ? (p + 3) : (p + 2);
                } else {
                    break;
                }
                if (idx < alen) {
                    uint32_t eoff = data_off + idx * esz;
                    if (is_bool) u = (u != 0) ? 1 : 0;
                    if (eoff + esz <= dcap) {
                        if (esz == 1)      dbase[eoff] = (uint8_t)u;
                        else if (esz == 2) { dbase[eoff] = (uint8_t)u; dbase[eoff + 1] = (uint8_t)(u >> 8); }
                        else if (esz == 4) { uint32_t v32 = (uint32_t)u; memcpy(dbase + eoff, &v32, 4); }
                        else               { memcpy(dbase + eoff, &u, 8); }
                    }
                }
                idx++;
                p = np;
            }
            cur.pos = p;
        } else if (ty_is_float(et)) {
            // Tight register-only inner loop for flat float/double literal arrays (on2avcdata.c!)
            const uint8_t*  kinds = cur.kinds;
            const uint64_t* vals  = cur.vals;
            uint32_t p = cur.pos, end_p = cur.end;
            uint32_t alen = t.is_complete ? t.array_len : UINT32_MAX;
            uint8_t* dbase = env.data;
            uint32_t dcap  = env.data_cap;
            bool is_f32 = (et.kind == TY_F32);
            while (p < end_p) {
                uint8_t k0 = __ldg(kinds + p);
                if (k0 == TK_RBRACE) break;
                bool neg = false;
                uint32_t vp = p;
                if (k0 == TK_MINUS || k0 == TK_PLUS) {
                    neg = (k0 == TK_MINUS);
                    vp = p + 1;
                    if (vp >= end_p) break;
                    k0 = __ldg(kinds + vp);
                }
                if (k0 != TK_FLOAT && k0 != TK_INT) break;
                uint8_t k1 = (vp + 1 < end_p) ? __ldg(kinds + vp + 1) : TK_EOF;
                if (k1 != TK_COMMA && k1 != TK_RBRACE) break;
                uint64_t raw = __ldg(vals + vp);
                double dv;
                if (k0 == TK_FLOAT) memcpy(&dv, &raw, 8);
                else dv = (double)(int64_t)raw;
                if (neg) dv = -dv;
                if (idx < alen) {
                    uint32_t eoff = data_off + idx * esz;
                    if (eoff + esz <= dcap) {
                        if (is_f32) {
                            float fv = (float)dv;
                            uint32_t b32; memcpy(&b32, &fv, 4);
                            memcpy(dbase + eoff, &b32, 4);
                        } else {
                            uint64_t b64; memcpy(&b64, &dv, 8);
                            memcpy(dbase + eoff, &b64, 8);
                        }
                    }
                }
                idx++;
                p = (k1 == TK_COMMA) ? (vp + 2) : (vp + 1);
            }
            cur.pos = p;
        }
        return idx;
    }

    __device__ __noinline__ void value(const InitChild& c, bool fresh) {
        ensure_type_complete(env, cur.ts, c.tid, cur.dscr, 0);
        const TypeRec& t = env.types[c.tid];
        if (c.bit_width == 0) {
            if (!fresh) zero(c.off, t.size);
            const uint32_t neg = (cur.kind() == TK_MINUS) ? 1u : 0u;
            const uint8_t after = cur.kind(neg + 1u);
            if (cur.kind(neg) == TK_INT && (after == TK_COMMA || after == TK_RBRACE) && ty_is_int(t)) {
                const uint64_t u = cur.tok_val(neg);
                put_int(c.off, t, neg ? 0ull - u : u);
                cur.pos += neg + 1u;
                return;
            }
            write_data_scalar(env, c.off, c.tid, eval_global_scalar_init(cur, env, c.tid, ltabs), sec);
            return;
        }
        const GlobalInitVal v = eval_global_scalar_init(cur, env, c.tid, ltabs);
        if (v.has_reloc) { fail(); return; }
        // A packed field can reach one byte further than its type is wide.
        const uint64_t mask = (c.bit_width >= 64) ? ~0ull : ((1ull << c.bit_width) - 1ull);
        const uint64_t val = (uint64_t)v.ival & mask;
        const uint32_t bit_off = c.bit_offset & ~BITS_IN_BYTES;
        for (uint32_t b = 0; b < (bit_off + c.bit_width + 7u) / 8u && c.off + b < env.data_cap; b++) {
            const int sh = (int)(b * 8u) - (int)bit_off;
            const uint8_t m = (uint8_t)(sh >= 0 ? mask >> sh : mask << -sh), x = (uint8_t)(sh >= 0 ? val >> sh : val << -sh);
            env.data[c.off + b] = (uint8_t)((env.data[c.off + b] & ~m) | x);
        }
    }

    __device__ __noinline__ void string(const InitChild& c, bool fresh) {
        const TypeRec& t = env.types[c.tid];
        const TypeRec& et = env.types[t.base];
        if (!fresh) zero(c.off, t.size);
        const uint32_t n = t.is_complete ? t.array_len : UINT32_MAX;
        LongStrings* const strings = cur.ts->strings;
        if (strings && et.size == 1u && n != UINT32_MAX && cur.kind(LongStrings::TOKENS) == TK_STR) {
            const uint32_t stop = cur.after_strings(cur.pos);
            const uint32_t at = stop - cur.pos > LongStrings::TOKENS ? atomicAdd(&strings->n, 1u) : LongStrings::MAX;
            if (at < LongStrings::MAX) {
                strings->at[at] = {&env, cur.pos, stop, c.off, n};
                cur.pos = stop;
                return;
            }
        }
        for_each_str_char(cur, et.size, [&](uint32_t k, uint32_t ch) { if (k < n) put_int(c.off + k * et.size, et, ch); });
    }

    // Calls f(string) for the long strings in this part of the data.
    template <class F>
    __device__ __forceinline__ void for_strings_in(uint32_t off, uint32_t size, F&& f) {
        LongStrings* const strings = cur.ts->strings;
        if (!strings) return;
        for (uint32_t i = 0u, n = strings->n; i < n && i < LongStrings::MAX; i++) {
            LongString& s = strings->at[i];
            if (s.env == &env && s.off >= off && s.off < off + size) f(s);
        }
    }

    __device__ __noinline__ void zero(uint32_t off, uint32_t size) {
        for_strings_in(off, size, [](LongString& s) { s.env = nullptr; });
        for (uint32_t b = 0; b < size && off + b < env.data_cap; b++) env.data[off + b] = 0;
        for_relocs_in(off, size, [&](RelocRec& r) { r.type = 0; }); // R_X86_64_NONE
    }

    __device__ __noinline__ void replicate(uint32_t off, uint32_t size, uint32_t n) {
        for (uint32_t b = 0; b < size * n && off + size + b < env.data_cap; b++) env.data[off + size + b] = env.data[off + b];
        for_strings_in(off, size, [&](const LongString& s) {
            for (uint32_t k = 1u; k <= n; k++) {
                const uint32_t at = atomicAdd(&cur.ts->strings->n, 1u);
                if (at >= LongStrings::MAX) { tu_init_error(env, cur); return; }
                LongString copy = s;
                copy.off += k * size;
                cur.ts->strings->at[at] = copy;
            }
        });
        for_relocs_in(off, size, [&](const RelocRec& r) {
            for (uint32_t k = 1; k <= n; k++) {
                const uint32_t i = env.single_threaded ? env.num_data_relocs++ : atomicAdd(&env.num_data_relocs, 1u);
                if (i >= env.max_data_relocs) return;
                env.data_relocs[i] = r;
                env.data_relocs[i].offset += k * size;
            }
        });
    }

    template <class F>
    __device__ __forceinline__ void for_relocs_in(uint32_t off, uint32_t size, F&& f) {
        const uint32_t n = (env.num_data_relocs < env.max_data_relocs) ? env.num_data_relocs : env.max_data_relocs;
        for (uint32_t i = first_reloc; i < n; i++) {
            RelocRec& r = env.data_relocs[i];
            if (r.type != 0 && r.offset >= off && r.offset < off + size && r.src_sec == sec) f(r);
        }
    }
};

// Finds how far an initializer reaches, for arrays without a length.
struct InitExtent {
    TokCursor&               cur;
    TuEnv&                   env;
    const LocalTypedefTable* ltabs;
    uint32_t                 end;

    __device__ int  strip_literal(uint32_t tid) { return strip_literal_prefix(cur, env, tid, ltabs); }
    __device__ bool whole(uint32_t) const { return false; }
    __device__ uint32_t flat_prefix(uint32_t, uint32_t) const { return 0; }
    __device__ void value(const InitChild&, bool) { skip_init_expr(cur); }
    __device__ void zero(uint32_t, uint32_t) {}
    __device__ void replicate(uint32_t, uint32_t, uint32_t) {}
    __device__ void skip() { if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE); else skip_init_expr(cur); }
    __device__ void touch(uint32_t e) { if (e > end) end = e; }
    __device__ void fail() { tu_init_error(env, cur); }
    __device__ void too_deep() { tu_too_deep(env); }
    __device__ void string(const InitChild& c, bool) {
        const TypeRec& t = env.types[c.tid];
        const uint32_t esz = env.types[t.base].size;
        const uint32_t n = for_each_str_char(cur, esz, [](uint32_t, uint32_t) {});
        if (!t.is_complete) touch(c.off + (n + 1u) * esz);
    }
};

static __device__ __noinline__ void emit_global_init(TokCursor& cur, TuEnv& env, uint32_t data_off, uint32_t tid, int depth, uint8_t target_sec, const LocalTypedefTable* ltabs) {
    ensure_type_complete(env, cur.ts, tid, cur.dscr, 0);
    GlobalInitEmitter e{cur, env, target_sec, ltabs, env.num_data_relocs};
    InitList<GlobalInitEmitter>{e, cur, env}.object({tid, data_off, 0, 0}, true, depth);
}

// Initializes one member of the struct at `struct_off`, bit-field or not.
static __device__ __noinline__ void emit_global_field_init(TokCursor& cur, TuEnv& env, uint32_t struct_off, const FieldRec& f, int depth, uint8_t target_sec, const LocalTypedefTable* ltabs) {
    ensure_type_complete(env, cur.ts, f.type_id, cur.dscr, 0);
    GlobalInitEmitter e{cur, env, target_sec, ltabs, env.num_data_relocs};
    InitList<GlobalInitEmitter>{e, cur, env}.object({f.type_id, struct_off + f.offset, f.bit_offset, f.bit_width}, true, depth);
}

// Length of `T a[] = <initializer at the cursor>`.
__device__ __noinline__ static uint32_t count_init_array_len(TokCursor cur, TuEnv& env, uint32_t elem_tid, const LocalTypedefTable* ltabs) {
    ensure_type_complete(env, cur.ts, elem_tid, cur.dscr, 0);
    const uint32_t esz = env.types[elem_tid].size;
    if (esz == 0u) return 1u;
    InitExtent e{cur, env, ltabs, 0u};
    InitList<InitExtent>{e, cur, env}.object({tu_make_array(env, elem_tid, 0u, false), 0u, 0, 0}, true, 0);
    return (e.end + esz - 1u) / esz;
}

// Bytes that the initializer at the cursor needs beyond the struct, for a flexible array member
// (`struct { int n; int a[]; } x = {2, {1, 2}};`, GNU C).
// Does the value `{ ... }` at lb of a struct name only direct members, each as `.name =`? Then it can be written member by
// member. Else, as for a member of an unnamed union, all of it has to be written in one go.
__device__ inline bool names_direct_members(const TokenStreamSoA& ts, const TuEnv& env, const TypeRec& t, uint32_t lb, uint32_t rb) {
    bool first = true; // token of a member
    for (uint32_t p = lb + 1u, depth = 0u; p < rb; p++) {
        const uint8_t k = __ldg(ts.d_kind + p);
        if (first && k == TK_IDENT && __ldg(ts.d_kind + p + 1u) == TK_COLON) return false;
        if (first && k == TK_DOT) {
            if (__ldg(ts.d_kind + p + 1u) != TK_IDENT || __ldg(ts.d_kind + p + 2u) != TK_ASSIGN) return false;
            const uint64_t h = __ldg(ts.d_val + p + 1u);
            const uint32_t l = __ldg(ts.d_len + p + 1u);
            uint32_t m = 0u;
            while (m < t.members_count && (env.fields[t.members_start + m].name_hash != h || env.fields[t.members_start + m].name_len != l)) m++;
            if (m == t.members_count) return false;
        }
        first = false;
        if (k == TK_LBRACE) { p = __ldg(ts.d_match + p); continue; }
        if (k == TK_LPAREN) depth++;
        else if (k == TK_RPAREN) depth--;
        else if (k == TK_COMMA && depth == 0u) first = true;
    }
    return true;
}

static __device__ __noinline__ uint32_t struct_flex_extra_bytes(TokCursor cur, TuEnv& env, uint32_t struct_tid) {
    const TypeRec& t = env.types[struct_tid];
    if (t.kind != TY_STRUCT || t.members_count == 0 || cur.kind() != TK_LBRACE) return 0;
    const TypeRec& last = env.types[env.fields[t.members_start + t.members_count - 1].type_id];
    if (last.kind != TY_ARRAY || last.is_complete || last.array_len != 0) return 0;
    InitExtent e{cur, env, nullptr, 0u};
    InitList<InitExtent>{e, cur, env}.object({struct_tid, 0u, 0, 0}, true, 0);
    return (e.end > t.size) ? e.end - t.size : 0u;
}

// ============================================================
// Phase 3 Kernel: Per-TU Top-Level Declaration Pass (skips function bodies in O(1)!)
// Fast native GPU handler for Linux 6.12 EXPORT_SYMBOL* file-scope asm(...)!
// Matches: `.section ".export_symbol","a" ; __export_symbol_<sym>: ; .asciz "<lic>" ; .asciz "<ns>" ; .balign 8 ; .quad <sym> ; .previous`
// Emits the byte-exact `.export_symbol` custom section + R_X86_64_64 relocation directly on GPU with ZERO GAS!
static __device__ __noinline__ bool try_emit_export_symbol_dev(
    TuEnv& env, const char* d_src, const char* txt, uint32_t len)
{
    uint32_t p = 0;
    auto skip_ws = [&]() {
        while (p < len && (txt[p] == ' ' || txt[p] == '\t' || txt[p] == '\n' || txt[p] == '\r')) p++;
    };
    auto skip_sep = [&]() {
        while (p < len && (txt[p] == ' ' || txt[p] == '\t' || txt[p] == '\n' || txt[p] == '\r' || txt[p] == ';')) p++;
    };
    auto match_lit = [&](const char* lit) -> bool {
        uint32_t q = p;
        for (uint32_t i = 0; lit[i]; i++) {
            if (q >= len || txt[q] != lit[i]) return false;
            q++;
        }
        p = q;
        return true;
    };
    auto parse_qstr = [&](uint32_t& out_s, uint32_t& out_l) -> bool {
        skip_ws();
        if (p >= len || txt[p] != '"') return false;
        p++;
        out_s = p;
        while (p < len && txt[p] != '"') {
            if (txt[p] == '\\') return false;
            p++;
        }
        if (p >= len) return false;
        out_l = p - out_s;
        p++;
        return true;
    };

    skip_sep();
    if (!match_lit(".section")) return false;
    skip_ws();
    if (!match_lit("\".export_symbol\"")) return false;
    skip_ws();
    if (p >= len || txt[p] != ',') return false;
    p++; skip_ws();
    if (!match_lit("\"a\"")) return false;
    skip_sep();

    uint32_t lbl_s = p;
    if (!match_lit("__export_symbol_")) return false;
    uint32_t sym_s = p;
    while (p < len && (is_ident_cont_ch((unsigned char)txt[p]) || txt[p] == '$' || txt[p] == '.')) p++;
    uint32_t sym_l = p - sym_s;
    uint32_t lbl_l = p - lbl_s;
    if (sym_l == 0) return false;
    skip_ws();
    if (p >= len || txt[p] != ':') return false;
    p++;
    skip_sep();

    uint32_t lic_s = 0, lic_l = 0, ns_s = 0, ns_l = 0;
    if (!match_lit(".asciz") || !parse_qstr(lic_s, lic_l)) return false;
    skip_sep();
    if (!match_lit(".asciz") || !parse_qstr(ns_s, ns_l)) return false;
    skip_sep();
    if (!match_lit(".balign")) return false;
    skip_ws();
    if (!match_lit("8")) return false;
    skip_sep();
    if (!match_lit(".quad")) return false;
    skip_ws();
    uint32_t sym2_s = p;
    while (p < len && (is_ident_cont_ch((unsigned char)txt[p]) || txt[p] == '$' || txt[p] == '.')) p++;
    uint32_t sym2_l = p - sym2_s;
    if (sym2_l != sym_l || !dev_streq(txt + sym_s, sym_l, txt + sym2_s, sym2_l)) return false;
    skip_sep();
    if (!match_lit(".previous")) return false;
    skip_sep();
    if (p != len) return false;

    uint64_t sh = fnv1a_hash(txt + sym_s, sym_l);
    int32_t tsid = tu_find_sym(env, d_src, env.sym_hash, sh, txt + sym_s, sym_l);
    if (tsid < 0 || !env.cdata_items || env.num_cdata_items >= env.max_cdata_items) return false;
    if (env.num_data_relocs >= env.max_data_relocs) return false;

    uint32_t sec_nm_off = tu_alloc_synth(env, 15);
    if (sec_nm_off == UINT32_MAX) return false;
    const char* s_es = ".export_symbol";
    for (uint32_t i = 0; i < 14; i++) env.synth_names[sec_nm_off + i] = s_es[i];
    env.synth_names[sec_nm_off + 14] = '\0';
    uint8_t vsec = tu_get_or_add_custom_sec(env, d_src, 0x80000000u | sec_nm_off, 14, false, true, false, 8);
    if (vsec < SEC_FIRST_CUSTOM) return false;

    uint32_t str_bytes = (lic_l + 1u) + (ns_l + 1u);
    uint32_t ref_off   = (str_bytes + 7u) & ~7u;
    uint32_t total_sz  = ref_off + 8u;
    uint32_t doff = tu_alloc_data(env, total_sz, 8);
    if (doff == UINT32_MAX) return false;
    for (uint32_t i = 0; i < total_sz; i++) env.data[doff + i] = 0;
    for (uint32_t i = 0; i < lic_l; i++) env.data[doff + i] = (uint8_t)txt[lic_s + i];
    env.data[doff + lic_l] = 0;
    for (uint32_t i = 0; i < ns_l; i++) env.data[doff + lic_l + 1u + i] = (uint8_t)txt[ns_s + i];
    env.data[doff + lic_l + 1u + ns_l] = 0;

    uint32_t ridx = env.num_data_relocs++;
    env.data_relocs[ridx] = RelocRec{doff + ref_off, (uint32_t)tsid, 0, R_X86_64_64, REL_SYM, vsec, 0};
    env.syms[tsid].is_referenced |= 4u;

    uint32_t l_off = tu_alloc_synth(env, lbl_l + 1u);
    if (l_off == UINT32_MAX) return false;
    for (uint32_t i = 0; i < lbl_l; i++) env.synth_names[l_off + i] = txt[lbl_s + i];
    env.synth_names[l_off + lbl_l] = '\0';

    SymRec es{};
    es.name_hash  = fnv1a_hash(txt + lbl_s, lbl_l);
    es.name_off   = 0x80000000u | l_off;
    es.name_len   = lbl_l;
    es.kind       = SYM_VAR;
    es.linkage    = LINK_STATIC;
    es.section    = vsec;
    es.is_defined = 1;
    es.type_id    = TID_U8;
    es.val        = (int64_t)doff;
    int32_t esid = tu_add_sym(env, env.sym_hash, es);
    if (esid < 0) return false;

    uint32_t cd_i = env.num_cdata_items++;
    env.cdata_items[cd_i] = CustomDataItem{(uint32_t)esid, doff, total_sz, 8u, 0u, (uint8_t)(vsec - SEC_FIRST_CUSTOM), {0, 0, 0}};
    return true;
}

// Fast native GPU handler for Linux 6.12 initcall file-scope asm(...)!
// Matches: `.section ".initcall<lvl>.init", "a" ; <lbl>: ; .long <sym> - . ; .previous`
// Emits exact 4-byte R_X86_64_PC32 entry directly on GPU with ZERO GAS!
static __device__ __noinline__ bool try_emit_initcall_dev(
    TuEnv& env, const char* d_src, const char* txt, uint32_t len)
{
    uint32_t p = 0;
    auto skip_ws = [&]() {
        while (p < len && (txt[p] == ' ' || txt[p] == '\t' || txt[p] == '\n' || txt[p] == '\r')) p++;
    };
    auto skip_sep = [&]() {
        while (p < len && (txt[p] == ' ' || txt[p] == '\t' || txt[p] == '\n' || txt[p] == '\r' || txt[p] == ';')) p++;
    };
    auto match_lit = [&](const char* lit) -> bool {
        uint32_t q = p;
        for (uint32_t i = 0; lit[i]; i++) {
            if (q >= len || txt[q] != lit[i]) return false;
            q++;
        }
        p = q;
        return true;
    };
    auto parse_qstr = [&](uint32_t& out_s, uint32_t& out_l) -> bool {
        skip_ws();
        if (p >= len || txt[p] != '"') return false;
        p++;
        out_s = p;
        while (p < len && txt[p] != '"') {
            if (txt[p] == '\\') return false;
            p++;
        }
        if (p >= len) return false;
        out_l = p - out_s;
        p++;
        return true;
    };

    skip_sep();
    if (!match_lit(".section")) return false;
    uint32_t sec_s = 0, sec_l = 0;
    if (!parse_qstr(sec_s, sec_l) || sec_l < 10) return false;
    // Match `.initcall*.init` (or any `"a"` single-PC32 initcall section)
    if (!dev_streq_cstr(txt + sec_s, 9, ".initcall")) return false;
    skip_ws();
    if (p >= len || txt[p] != ',') return false;
    p++; skip_ws();
    if (!match_lit("\"a\"")) return false;
    skip_sep();

    uint32_t lbl_s = p;
    while (p < len && (is_ident_cont_ch((unsigned char)txt[p]) || txt[p] == '$' || txt[p] == '.')) p++;
    uint32_t lbl_l = p - lbl_s;
    if (lbl_l == 0) return false;
    skip_ws();
    if (p >= len || txt[p] != ':') return false;
    p++;
    skip_sep();

    if (!match_lit(".long")) return false;
    skip_ws();
    uint32_t sym_s = p;
    while (p < len && (is_ident_cont_ch((unsigned char)txt[p]) || txt[p] == '$' || txt[p] == '.')) p++;
    uint32_t sym_l = p - sym_s;
    if (sym_l == 0) return false;
    skip_ws();
    if (p >= len || txt[p] != '-') return false;
    p++; skip_ws();
    if (p >= len || txt[p] != '.') return false;
    p++;
    skip_sep();
    if (!match_lit(".previous")) return false;
    skip_sep();
    if (p != len) return false;

    uint64_t sh = fnv1a_hash(txt + sym_s, sym_l);
    int32_t tsid = tu_find_sym(env, d_src, env.sym_hash, sh, txt + sym_s, sym_l);
    if (tsid < 0 || !env.cdata_items || env.num_cdata_items >= env.max_cdata_items) return false;
    if (env.num_data_relocs >= env.max_data_relocs) return false;

    uint32_t sec_nm_off = tu_alloc_synth(env, sec_l + 1u);
    if (sec_nm_off == UINT32_MAX) return false;
    for (uint32_t i = 0; i < sec_l; i++) env.synth_names[sec_nm_off + i] = txt[sec_s + i];
    env.synth_names[sec_nm_off + sec_l] = '\0';
    uint8_t vsec = tu_get_or_add_custom_sec(env, d_src, 0x80000000u | sec_nm_off, sec_l, false, true, false, 4);
    if (vsec < SEC_FIRST_CUSTOM) return false;

    uint32_t doff = tu_alloc_data(env, 4, 4);
    if (doff == UINT32_MAX) return false;
    for (uint32_t i = 0; i < 4; i++) env.data[doff + i] = 0;

    uint32_t ridx = env.num_data_relocs++;
    env.data_relocs[ridx] = RelocRec{doff, (uint32_t)tsid, 0, R_X86_64_PC32, REL_SYM, vsec, 0};
    env.syms[tsid].is_referenced |= 4u;

    uint32_t l_off = tu_alloc_synth(env, lbl_l + 1u);
    if (l_off == UINT32_MAX) return false;
    for (uint32_t i = 0; i < lbl_l; i++) env.synth_names[l_off + i] = txt[lbl_s + i];
    env.synth_names[l_off + lbl_l] = '\0';

    SymRec es{};
    es.name_hash  = fnv1a_hash(txt + lbl_s, lbl_l);
    es.name_off   = 0x80000000u | l_off;
    es.name_len   = lbl_l;
    es.kind       = SYM_VAR;
    es.linkage    = LINK_STATIC;
    es.section    = vsec;
    es.is_defined = 1;
    es.type_id    = TID_U32;
    es.val        = (int64_t)doff;
    int32_t esid = tu_add_sym(env, env.sym_hash, es);
    if (esid < 0) return false;

    uint32_t cd_i = env.num_cdata_items++;
    env.cdata_items[cd_i] = CustomDataItem{(uint32_t)esid, doff, 4u, 4u, 0u, (uint8_t)(vsec - SEC_FIRST_CUSTOM), {0, 0, 0}};
    return true;
}

// ============================================================
// 32-Thread Warp-Cooperative Decl Pass + Phase 3A/3B Parallel Function Decls
// ============================================================
struct WarpDeclSmem {
    uint32_t cmd; // 0=DONE, 1=FLAT_NUMERIC, 2=FLAT_STRUCT_OR_ND, 3=INT_EXPR_ARRAY, 4=REF_SCAN, 5=SCAN_BATCH, 6=GENERAL_BRACED_ARR
    uint32_t p0, p1, p2, p3, p4, p5;
    uint32_t is_2d;      // 0=struct, 1=2D numeric, 2=3D numeric
    uint32_t nfields;    // struct members OR inner_len (D1 for 2D, D2 for 3D)
    uint32_t d1_len;     // D1 for 3D numeric arrays
    uint32_t foff[8];
    uint8_t  fkind[8];
    uint8_t  fsz[8];
    uint32_t out_ok;
    uint32_t out_count;  // or next_pos for SCAN_BATCH
    uint32_t out_extra0; // scanned_decls for SCAN_BATCH
    uint32_t out_extra1;
    uint32_t elem_s[32];
    uint32_t elem_e[32];
    // 32-entry batched deferred function buffer (~1.1 KB SMEM -> 32x MLP on tu_find_sym + SymRec + FuncJob writes!)
    uint32_t fb_n;
    uint32_t fb_start[32];
    uint32_t fb_end[32];
    uint32_t fb_ntok[32];
    uint32_t fb_body_e[32];
    uint32_t fb_meta[32]; // (end_kind << 16) | qflags
    uint64_t fb_nh[32];
    int32_t  fb_sid[32];
    // SMEM-persisted lane-0 cross-dispatch state (eliminates ~100 caller-saved register spills across __noinline__ calls!)
    uint32_t st_start_pos;
    uint32_t st_base_tid, st_decl_tid;
    int32_t  st_sid;
    uint32_t st_doff, st_sz, st_al, st_lbrace, st_rbrace;
    uint32_t gs_fidx, gs_top, gs_nfields, gs_fstart, gs_end_rb;
    uint32_t gs_cur_lb, gs_cur_rb, gs_cur_foff, gs_cur_ftid;
    uint16_t st_flags, st_align_ov, st_dflags;
    uint8_t  state, st_vsec, st_in_decl_list, st_is_incomp, st_tried_expr, st_skip_defer, gs_pure_lit, pad0;
    DeclAttrInfo st_base_attr;
};

// `.field = ` in an initializer that is done member by member. A member that may have a value already is cleared.
static __device__ __noinline__ void go_to_field(TokCursor& cur, TuEnv& env, WarpDeclSmem& ws, uint32_t field) {
    if (ws.gs_top < ws.gs_fidx) ws.gs_top = ws.gs_fidx;
    ws.gs_fidx = field;
    if (field >= ws.gs_top) return;
    const FieldRec& f = env.fields[ws.gs_fstart + field];
    if (f.bit_width == 0u) GlobalInitEmitter{cur, env, ws.st_vsec, nullptr, 0u}.zero(ws.st_doff + f.offset, env.types[f.type_id].size);
}

__device__ __forceinline__ void warp_store_numeric_val(
    uint8_t* dbase, uint32_t dcap, uint32_t eoff, uint8_t kind, uint32_t esz,
    bool is_float_tok, uint64_t raw_val, bool neg)
{
    if (eoff + esz > dcap) return;
    if (kind == TY_F32) {
        double dv;
        if (is_float_tok) memcpy(&dv, &raw_val, 8);
        else dv = (double)(int64_t)raw_val;
        if (neg) dv = -dv;
        float fv = (float)dv;
        uint32_t b32; memcpy(&b32, &fv, 4);
        memcpy(dbase + eoff, &b32, 4);
    } else if (kind == TY_F64 || kind == TY_F80) {
        double dv;
        if (is_float_tok) memcpy(&dv, &raw_val, 8);
        else dv = (double)(int64_t)raw_val;
        if (neg) dv = -dv;
        uint64_t b64; memcpy(&b64, &dv, 8);
        memcpy(dbase + eoff, &b64, 8);
    } else {
        uint64_t u;
        if (is_float_tok) {
            double dv; memcpy(&dv, &raw_val, 8);
            if (neg) dv = -dv;
            u = (uint64_t)(int64_t)dv;
        } else {
            u = neg ? (uint64_t)(-(int64_t)raw_val) : raw_val;
        }
        if (kind == TY_BOOL) u = (u != 0) ? 1 : 0;
        if (esz == 1)      dbase[eoff] = (uint8_t)u;
        else if (esz == 2) {
            if ((eoff & 1u) == 0) *(uint16_t*)(dbase + eoff) = (uint16_t)u;
            else { dbase[eoff] = (uint8_t)u; dbase[eoff + 1] = (uint8_t)(u >> 8); }
        } else if (esz == 4) {
            uint32_t v32 = (uint32_t)u; memcpy(dbase + eoff, &v32, 4);
        } else if (esz == 8) {
            memcpy(dbase + eoff, &u, 8);
        }
    }
}

static __device__ __noinline__ void warp_exec_flat_numeric(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, uint32_t lane)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    uint32_t doff   = ws.p2;
    uint32_t alen   = ws.p3;
    uint32_t esz    = ws.p4;
    uint8_t  ekind  = (uint8_t)ws.p5;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint8_t* dbase = env.data;
    uint32_t dcap  = env.data_cap;

    uint32_t idx = 0;
    uint32_t ok = 1;
    uint32_t below = (1u << lane) - 1u;

    for (uint32_t p = lbrace + 1; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool in_r = (pos < rbrace);
        uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
        uint8_t kp = in_r ? ((pos > lbrace + 1) ? __ldg(kinds + pos - 1) : TK_LBRACE) : TK_EOF;
        uint8_t kn = in_r ? ((pos + 1 < rbrace) ? __ldg(kinds + pos + 1) : TK_RBRACE) : TK_EOF;
        bool is_num = false;
        bool bad = false;
        if (in_r) {
            if (k0 == TK_INT || k0 == TK_FLOAT) {
                if ((kp == TK_LBRACE || kp == TK_COMMA || kp == TK_MINUS || kp == TK_PLUS) &&
                    (kn == TK_COMMA || kn == TK_RBRACE)) {
                    is_num = true;
                } else bad = true;
            } else if (k0 == TK_MINUS || k0 == TK_PLUS) {
                if (!((kp == TK_LBRACE || kp == TK_COMMA) && (kn == TK_INT || kn == TK_FLOAT))) bad = true;
            } else if (k0 == TK_COMMA) {
                if (!(kp == TK_INT || kp == TK_FLOAT)) bad = true;
            } else {
                bad = true;
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0; break; }
        uint32_t num_mask = __ballot_sync(0xFFFFFFFFu, is_num);
        if (is_num) {
            uint32_t my_idx = idx + __popc(num_mask & below);
            if (my_idx < alen) {
                warp_store_numeric_val(dbase, dcap, doff + my_idx * esz, ekind, esz,
                                       k0 == TK_FLOAT, __ldg(tvals + pos), kp == TK_MINUS);
            }
        }
        idx += __popc(num_mask);
    }
    if (lane == 0) { ws.out_ok = ok; ws.out_count = idx; }
}

static __device__ __noinline__ void warp_exec_flat_struct_or_2d(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, uint32_t lane)
{
    uint32_t lbrace  = ws.p0;
    uint32_t rbrace  = ws.p1;
    uint32_t doff    = ws.p2;
    uint32_t alen    = ws.p3;
    uint32_t esz     = ws.p4;     // outer stride (struct size, or D1*ssz for 2D, or D1*D2*ssz for 3D)
    uint8_t  skind   = (uint8_t)ws.p5;
    uint32_t mode    = ws.is_2d;  // 0=struct, 1=2D, 2=3D
    uint32_t nfields = ws.nfields;// struct fields, or D1 (2D), or D2 (3D)
    uint32_t d1_len  = ws.d1_len; // D1 (3D)
    uint32_t ssz     = ws.fsz[0]; // scalar size (2D/3D)
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint8_t* dbase = env.data;
    uint32_t dcap  = env.data_cap;

    int      cur_depth = 0;
    uint32_t cur_i0    = 0;
    uint32_t cur_i1    = 0;
    uint32_t cur_fidx  = 0;
    uint32_t ok        = 1;
    uint32_t below     = (1u << lane) - 1u;
    int      leaf_d    = (mode == 2u) ? 2 : 1;

    for (uint32_t p = lbrace + 1; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool in_r = (pos < rbrace);
        uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
        uint8_t kp = in_r ? ((pos > lbrace + 1) ? __ldg(kinds + pos - 1) : TK_LBRACE) : TK_EOF;
        uint8_t kn = in_r ? ((pos + 1 < rbrace) ? __ldg(kinds + pos + 1) : TK_RBRACE) : TK_EOF;

        int delta = in_r ? ((k0 == TK_LBRACE) ? 1 : ((k0 == TK_RBRACE) ? -1 : 0)) : 0;
        int pfx = delta;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
            if ((int)lane >= off) pfx += v;
        }
        int depth = cur_depth + pfx;

        bool is_num = false;
        bool bad = false;
        if (in_r) {
            if (k0 == TK_LBRACE) {
                if (depth < 1 || depth > leaf_d) bad = true;
            } else if (k0 == TK_RBRACE) {
                if (depth < 0 || depth >= leaf_d) bad = true;
            } else if (k0 == TK_INT || k0 == TK_FLOAT) {
                if (depth == leaf_d &&
                    (kp == TK_LBRACE || kp == TK_COMMA || kp == TK_MINUS || kp == TK_PLUS) &&
                    (kn == TK_COMMA || kn == TK_RBRACE)) {
                    is_num = true;
                } else bad = true;
            } else if (k0 == TK_MINUS || k0 == TK_PLUS) {
                if (!(depth == leaf_d && (kp == TK_LBRACE || kp == TK_COMMA) && (kn == TK_INT || kn == TK_FLOAT))) bad = true;
            } else if (k0 == TK_COMMA) {
                if (depth < 0 || depth > leaf_d) bad = true;
            } else {
                bad = true;
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0; break; }

        uint32_t lb1_mask = __ballot_sync(0xFFFFFFFFu, in_r && k0 == TK_LBRACE && depth == 1);
        uint32_t lb2_mask = (mode == 2u) ? __ballot_sync(0xFFFFFFFFu, in_r && k0 == TK_LBRACE && depth == 2) : lb1_mask;
        uint32_t num_mask = __ballot_sync(0xFFFFFFFFu, is_num);
        if (is_num) {
            uint32_t lb1_before = lb1_mask & below;
            uint32_t lb2_before = lb2_mask & below;
            uint32_t i0 = cur_i0 + __popc(lb1_before) - 1u;
            uint32_t f_idx;
            if (lb2_before != 0u) {
                uint32_t last_lb = 31u - __clz(lb2_before);
                f_idx = __popc(num_mask & below & ~((1u << last_lb) - 1u));
            } else {
                f_idx = cur_fidx + __popc(num_mask & below);
            }
            if (mode == 2u) {
                uint32_t i1;
                if (lb1_before != 0u) {
                    uint32_t last_lb1 = 31u - __clz(lb1_before);
                    i1 = __popc(lb2_before & ~((1u << last_lb1) - 1u)) - 1u;
                } else {
                    i1 = cur_i1 + __popc(lb2_before) - 1u;
                }
                if (i0 < alen && i1 < d1_len && f_idx < nfields) {
                    uint32_t eoff = doff + i0 * esz + (i1 * nfields + f_idx) * ssz;
                    warp_store_numeric_val(dbase, dcap, eoff, skind, ssz,
                                           k0 == TK_FLOAT, __ldg(tvals + pos), kp == TK_MINUS);
                }
            } else {
                if (i0 < alen && f_idx < nfields) {
                    uint32_t eoff = (mode == 1u) ? (doff + i0 * esz + f_idx * ssz)
                                                 : (doff + i0 * esz + ws.foff[f_idx]);
                    uint8_t  fk   = (mode == 1u) ? skind : ws.fkind[f_idx];
                    uint32_t fz   = (mode == 1u) ? ssz   : (uint32_t)ws.fsz[f_idx];
                    warp_store_numeric_val(dbase, dcap, eoff, fk, fz,
                                           k0 == TK_FLOAT, __ldg(tvals + pos), kp == TK_MINUS);
                }
            }
        }
        cur_depth = __shfl_sync(0xFFFFFFFFu, depth, 31);
        cur_i0 += __popc(lb1_mask);
        if (mode == 2u) {
            if (lb1_mask != 0u) {
                uint32_t last_lb1 = 31u - __clz(lb1_mask);
                cur_i1 = __popc(lb2_mask & ~((1u << last_lb1) - 1u));
            } else {
                cur_i1 += __popc(lb2_mask);
            }
        }
        if (lb2_mask != 0u) {
            uint32_t last_lb2 = 31u - __clz(lb2_mask);
            cur_fidx = __popc(num_mask & ~((1u << last_lb2) - 1u));
        } else {
            cur_fidx += __popc(num_mask);
        }
    }
    if (cur_depth != 0) ok = 0;
    if (lane == 0) { ws.out_ok = ok; ws.out_count = cur_i0; }
}

static __device__ __noinline__ void warp_exec_int_expr_array(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, DeclScratch* dscr, uint32_t lane,
    bool keep_mt = false, DeferredFuncDecl* all_deferred = nullptr)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    uint32_t doff   = ws.p2;
    uint32_t alen   = ws.p3;
    uint32_t esz    = ws.p4;
    uint8_t  ekind  = (uint8_t)ws.p5;
    const uint8_t* kinds = ts.d_kind;
    uint8_t* dbase = env.data;
    uint32_t dcap  = env.data_cap;

    // Step 0: 32-lane parallel scan to pre-complete any deferred struct referenced by offsetof/sizeof/alignof!
    if (!keep_mt) {
        uint64_t last_chk_h = 0;
        for (uint32_t sp0 = lbrace + 1u; sp0 < rbrace; sp0 += 32u) {
            uint32_t pos = sp0 + lane;
            uint8_t k = (pos < rbrace) ? __ldg(kinds + pos) : TK_EOF;
            bool is_sz = (pos + 2u < rbrace) && (k == TK_BUILTIN_OFFSETOF || k == TK_SIZEOF || k == TK_ALIGNOF);
            uint32_t m = __ballot_sync(0xFFFFFFFFu, is_sz);
            if (m != 0u && lane == 0) {
                while (m != 0u) {
                    int b = __ffs(m) - 1;
                    m &= m - 1u;
                    uint32_t sp = sp0 + (uint32_t)b;
                    if (sp + 2u < rbrace && __ldg(kinds + sp + 1u) == TK_LPAREN) {
                        uint8_t k2 = __ldg(kinds + sp + 2u);
                        if (k2 == TK_IDENT) {
                            uint64_t h = __ldg(ts.d_val + sp + 2u);
                            if (h != last_chk_h) {
                                last_chk_h = h;
                                uint32_t ttid = 0;
                                if (tu_lookup_typedef_tid(env, ts.d_src, h, ts.d_src + __ldg(ts.d_off + sp + 2u), __ldg(ts.d_len + sp + 2u), ttid)) {
                                    ensure_type_complete(env, &ts, ttid, (DeclScratchHdr*)dscr, 0);
                                }
                            }
                        } else if ((k2 == TK_STRUCT || k2 == TK_UNION) && sp + 3u < rbrace && __ldg(kinds + sp + 3u) == TK_IDENT) {
                            uint64_t h = __ldg(ts.d_val + sp + 3u);
                            if (h != last_chk_h) {
                                last_chk_h = h;
                                uint32_t ttid = 0;
                                if (tu_lookup_tag_tid(env, ts.d_src, h, ts.d_src + __ldg(ts.d_off + sp + 3u), __ldg(ts.d_len + sp + 3u), ttid)) {
                                    ensure_type_complete(env, &ts, ttid, (DeclScratchHdr*)dscr, 0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    DeclHotCache* saved_hc = nullptr;
    if (lane == 0 && !keep_mt) {
        saved_hc = env.hot_cache;
        env.hot_cache       = nullptr;
        env.single_threaded = 0;
        env.sym_hash_ro     = 1;
    }
    __syncwarp();

    uint32_t p = lbrace + 1;
    uint32_t base_idx = 0;
    uint32_t ok = 1;

    while (p < rbrace && ok) {
        uint32_t batch_n = 0;
        uint32_t cur_es = p;
        int cur_pd = 0;
        while (p < rbrace && batch_n < 32u) {
            uint32_t pos = p + lane;
            bool in_r = (pos < rbrace);
            uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
            int delta = in_r ? ((k0 == TK_LPAREN) ? 1 : ((k0 == TK_RPAREN) ? -1 : 0)) : 0;
            int pfx = delta;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
                if ((int)lane >= off) pfx += v;
            }
            int pd = cur_pd + pfx;
            bool bad_tok = in_r && (k0 == TK_LBRACE || k0 == TK_RBRACE ||
                                    (pd == 0 && (k0 == TK_LBRACK || k0 == TK_RBRACK || k0 == TK_ASSIGN)));
            if (__ballot_sync(0xFFFFFFFFu, bad_tok) != 0u) { ok = 0; break; }
            uint32_t cmask = __ballot_sync(0xFFFFFFFFu, in_r && pd == 0 && k0 == TK_COMMA);
            uint32_t adv = 32u;
            if (cmask != 0u) {
                uint32_t rem = cmask;
                while (rem != 0u && batch_n < 32u) {
                    int b = __ffs(rem) - 1;
                    rem &= rem - 1u;
                    uint32_t cpos = p + (uint32_t)b;
                    if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = cpos; }
                    cur_es = cpos + 1u;
                    batch_n++;
                    if (batch_n == 32u) {
                        adv = (uint32_t)b + 1u;
                        cur_pd = 0;
                        break;
                    }
                }
            }
            if (batch_n < 32u) {
                cur_pd = __shfl_sync(0xFFFFFFFFu, pd, 31);
                p += 32u;
                if (p >= rbrace) {
                    if (cur_es < rbrace) {
                        if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = rbrace; }
                        batch_n++;
                    }
                    p = rbrace;
                }
            } else {
                p += adv;
            }
        }
        if (!ok) break;
        __syncwarp();
        bool lane_ok = true;
        int64_t val = 0;
        if (lane < batch_n) {
            uint32_t es = ws.elem_s[lane];
            uint32_t ee = ws.elem_e[lane];
            DeclScratchHdr dsh{};
            dsh.deferred_arr = all_deferred;
            dsh.is_hdr_only  = 1u;
            TokCursor ec{&ts, es, ee, all_deferred ? &dsh : nullptr};
            ConstEval cev{ec, env, 1, nullptr};
            if (!cev.try_fast_eval_int_const(val, false) || ec.pos != ee) {
                ec.pos = es;
                val = cev.eval_cond();
                lane_ok = (ec.pos == ee);
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, !lane_ok) != 0u) { ok = 0; break; }
        if (lane < batch_n) {
            uint32_t my_idx = base_idx + lane;
            if (my_idx < alen) {
                warp_store_numeric_val(dbase, dcap, doff + my_idx * esz, ekind, esz, false, (uint64_t)val, false);
            }
        }
        base_idx += batch_n;
    }
    if (lane == 0) {
        if (!keep_mt) {
            env.single_threaded = 1;
            env.sym_hash_ro     = 0;
            env.hot_cache       = saved_hc;
        }
        ws.out_ok = ok;
        ws.out_count = base_idx;
    }
}

static __device__ __noinline__ void warp_exec_ref_scan(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, uint32_t lane)
{
    uint32_t gi_start = ws.p0;
    uint32_t gi_end   = ws.p1;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const DeclHotCache* hc = env.hot_cache;
    // 2-register per-lane non-ref cache (skips repeated `(u64)` typedefs in HWEIGHT64 in 1 cycle!)
    uint64_t skip_h0 = 0, skip_h1 = 0;

    // 32-lane parallel SMEM filter + 32-lane parallel tu_find_sym_ro (32x MLP on HWEIGHT64/big arrays!)
    for (uint32_t p = gi_start; p < gi_end; p += 32u) {
        uint32_t pos = p + lane;
        uint8_t k0 = (pos < gi_end) ? __ldg(kinds + pos) : TK_EOF;
        uint8_t pk = (uint8_t)__shfl_up_sync(0xFFFFFFFFu, (uint32_t)k0, 1);
        if (lane == 0) pk = (pos > gi_start) ? __ldg(kinds + pos - 1u) : TK_EOF;
        bool is_id = (pos < gi_end) && (k0 == TK_IDENT) && (pk != TK_DOT && pk != TK_ARROW);
        if (is_id) {
            uint64_t rh = __ldg(tvals + pos);
            if (rh == skip_h0 || rh == skip_h1) continue;
            uint32_t rl = __ldg(ts.d_len + pos);
            bool resolved = false;
            if (hc) {
                uint32_t cs = (uint32_t)(rh & (DHC_SYM_CAP - 1u));
                uint32_t meta = hc->sym_meta[cs];
                if (hc->sym_h[cs] == rh && (meta >> 8) == rl) {
                    uint8_t sk = (uint8_t)(meta & 0xFFu);
                    if (sk != SYM_TYPEDEF && sk != SYM_ENUMVAL && sk != 0xFFu) {
                        int32_t rsid = hc->sym_id[cs];
                        if (rsid >= 0 && !(env.syms[rsid].is_referenced & 1u)) env.syms[rsid].is_referenced |= 1u;
                    } else {
                        skip_h1 = skip_h0; skip_h0 = rh;
                    }
                    resolved = true;
                }
            }
            if (!resolved) {
                int32_t rsid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, rh,
                                              ts.d_src + __ldg(ts.d_off + pos), rl);
                if (rsid >= 0) {
                    uint8_t sk = env.syms[rsid].kind;
                    if (sk == SYM_TYPEDEF || sk == SYM_ENUMVAL) { skip_h1 = skip_h0; skip_h0 = rh; }
                    else if (!(env.syms[rsid].is_referenced & 1u)) env.syms[rsid].is_referenced |= 1u;
                } else {
                    skip_h1 = skip_h0; skip_h0 = rh;
                }
            }
        }
    }
    if (lane == 0) ws.out_ok = 1;
}

// General 32-Lane Warp-Parallel Braced-Array Initializer (`CMD = 6`)!
// Crushes ANY giant `T arr[N] = { { ... }, { ... }, ... }` (codec_descriptors, avcodec_options, tiff, plane8_lut, core.c, static_ltree!)
static __device__ __noinline__ void warp_exec_general_braced_array(
    const TokenStreamSoA& ts,
    TuEnv& env,
    WarpDeclSmem& ws,
    DeclScratch* dscr,
    uint32_t lane,
    bool keep_mt = false,
    DeferredFuncDecl* all_deferred = nullptr,
    bool is_slice = false)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    uint32_t doff   = ws.p2;
    uint32_t alen   = ws.p3; // UINT32_MAX if incomplete array
    uint32_t esz    = ws.p4;
    uint32_t etid   = ws.p5;
    uint8_t  vsec   = ws.st_vsec;
    uint32_t al     = ws.st_al;
    const uint8_t* kinds = ts.d_kind;

    // Step 0: 32-lane parallel scan to pre-complete any deferred struct referenced by offsetof/sizeof/alignof!
    if (!keep_mt) {
        uint64_t last_chk_h = 0;
        for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
            uint32_t pos = p + lane;
            uint8_t k = (pos < rbrace) ? __ldg(kinds + pos) : TK_EOF;
            bool is_sz = (pos + 2u < rbrace) && (k == TK_BUILTIN_OFFSETOF || k == TK_SIZEOF || k == TK_ALIGNOF);
            uint32_t m = __ballot_sync(0xFFFFFFFFu, is_sz);
            if (m != 0u && lane == 0) {
                while (m != 0u) {
                    int b = __ffs(m) - 1;
                    m &= m - 1u;
                    uint32_t sp = p + (uint32_t)b;
                    if (sp + 2u < rbrace && __ldg(kinds + sp + 1u) == TK_LPAREN) {
                        uint8_t k2 = __ldg(kinds + sp + 2u);
                        if (k2 == TK_IDENT) {
                            uint64_t h = __ldg(ts.d_val + sp + 2u);
                            if (h != last_chk_h) {
                                last_chk_h = h;
                                uint32_t ttid = 0;
                                if (tu_lookup_typedef_tid(env, ts.d_src, h, ts.d_src + __ldg(ts.d_off + sp + 2u), __ldg(ts.d_len + sp + 2u), ttid)) {
                                    ensure_type_complete(env, &ts, ttid, (DeclScratchHdr*)dscr, 0);
                                }
                            }
                        } else if ((k2 == TK_STRUCT || k2 == TK_UNION) && sp + 3u < rbrace && __ldg(kinds + sp + 3u) == TK_IDENT) {
                            uint64_t h = __ldg(ts.d_val + sp + 3u);
                            if (h != last_chk_h) {
                                last_chk_h = h;
                                uint32_t ttid = 0;
                                if (tu_lookup_tag_tid(env, ts.d_src, h, ts.d_src + __ldg(ts.d_off + sp + 3u), __ldg(ts.d_len + sp + 3u), ttid)) {
                                    ensure_type_complete(env, &ts, ttid, (DeclScratchHdr*)dscr, 0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Step 1: Lane 0 fast O(nelems) d_match validation & incomplete-array length count!
    uint32_t ok = is_slice ? 1u : 0u;
    uint32_t max_idx = 0;
    uint32_t eff_alen = alen;
    uint32_t eff_doff = doff;
    DeclHotCache* saved_hc = nullptr;
    if (lane == 0 && !is_slice) {
        ok = 1;
        uint32_t p = lbrace + 1u;
        uint32_t cur_idx = 0, nelems = 0;
        while (p < rbrace) {
            uint8_t kp = __ldg(kinds + p);
            if (kp == TK_LBRACK) {
                uint32_t q = p + 1u;
                uint32_t qlim = (p + 64u < rbrace) ? (p + 64u) : rbrace;
                int brd = 1;
                bool has_ell = false;
                while (q < qlim && brd > 0) {
                    uint8_t qk = __ldg(kinds + q);
                    if (qk == TK_LBRACK) brd++;
                    else if (qk == TK_RBRACK) brd--;
                    else if (qk == TK_ELLIPSIS) has_ell = true;
                    if (brd > 0) q++;
                }
                if (brd != 0 || has_ell || q + 2u >= rbrace || __ldg(kinds + q + 1u) != TK_ASSIGN) { ok = 0; break; }
                TokCursor ic{&ts, p + 1u, q, (DeclScratchHdr*)dscr};
                int64_t idx_v = parse_const_expr(ic, env, 0);
                if (idx_v < 0 || idx_v >= 1000000LL) { ok = 0; break; }
                cur_idx = (uint32_t)idx_v;
                p = q + 2u;
                kp = __ldg(kinds + p);
            }
            if (kp != TK_LBRACE) { ok = 0; break; }
            uint32_t er = (ts.d_match && ts.d_match[p] != UINT32_MAX && ts.d_match[p] < rbrace) ? ts.d_match[p] : UINT32_MAX;
            if (er == UINT32_MAX) { ok = 0; break; }
            p = er + 1u;
            cur_idx++;
            if (cur_idx > max_idx) max_idx = cur_idx;
            nelems++;
            if (p < rbrace && __ldg(kinds + p) == TK_COMMA) p++;
        }
        uint32_t min_el = (rbrace - lbrace > 2048u) ? 2u : 4u;
        if (nelems < min_el) ok = 0;
        if (ok && eff_alen == UINT32_MAX) {
            eff_alen = max_idx ? max_idx : 1u;
            uint32_t total_sz = eff_alen * esz;
            if (total_sz == 0) total_sz = 8u;
            eff_doff = tu_alloc_data(env, total_sz, al);
            ws.p2 = eff_doff;
            ws.p3 = eff_alen;
        }
        if (ok && !keep_mt) {
            saved_hc = env.hot_cache;
            env.hot_cache       = nullptr;
            env.single_threaded = 0;
            env.sym_hash_ro     = 1;
        }
    }
    ok       = __shfl_sync(0xFFFFFFFFu, ok, 0);
    eff_alen = __shfl_sync(0xFFFFFFFFu, eff_alen, 0);
    eff_doff = __shfl_sync(0xFFFFFFFFu, eff_doff, 0);
    if (!ok) {
        if (lane == 0) { ws.out_ok = 0; ws.out_count = 0; }
        return;
    }

    // Step 2: Process 32 braced elements per batch across ALL 32 LANES in parallel!
    uint32_t p_cur = is_slice ? lbrace : (lbrace + 1u);
    uint32_t cur_idx = 0;
    while (true) {
        uint32_t batch_n = 0;
        if (lane == 0) {
            while (p_cur < rbrace && batch_n < 32u) {
                uint32_t save_p = p_cur;
                uint32_t save_idx = cur_idx;
                if (__ldg(kinds + p_cur) == TK_LBRACK) {
                    uint32_t q = p_cur + 1u;
                    int brd = 1;
                    while (q < rbrace && brd > 0) {
                        uint8_t qk = __ldg(kinds + q);
                        if (qk == TK_LBRACK) brd++;
                        else if (qk == TK_RBRACK) brd--;
                        if (brd > 0) q++;
                    }
                    TokCursor ic{&ts, p_cur + 1u, q, nullptr};
                    cur_idx = (uint32_t)parse_const_expr(ic, env, 0);
                    p_cur = q + 2u;
                }
                // Check for duplicate index within the same 32-element batch (preserves C99 last-write-wins!)
                bool dup = false;
                for (uint32_t j = 0; j < batch_n; j++) {
                    if (ws.fb_ntok[j] == cur_idx) { dup = true; break; }
                }
                if (dup) {
                    p_cur = save_p;
                    cur_idx = save_idx;
                    break;
                }
                uint32_t er = ts.d_match[p_cur];
                ws.elem_s[batch_n]  = p_cur;
                ws.elem_e[batch_n]  = er;
                ws.fb_ntok[batch_n] = cur_idx;
                batch_n++;
                cur_idx++;
                p_cur = er + 1u;
                if (p_cur < rbrace && __ldg(kinds + p_cur) == TK_COMMA) p_cur++;
            }
        }
        batch_n = __shfl_sync(0xFFFFFFFFu, batch_n, 0);
        if (batch_n == 0u) break;
        __syncwarp();
        if (lane < batch_n) {
            uint32_t eidx = ws.fb_ntok[lane];
            if (eidx < eff_alen) {
                DeclScratchHdr dsh{};
                dsh.deferred_arr = all_deferred;
                dsh.is_hdr_only  = 1u;
                TokCursor ec{&ts, ws.elem_s[lane], ws.elem_e[lane] + 1u, all_deferred ? &dsh : nullptr};
                emit_global_init(ec, env, eff_doff + eidx * esz, etid, 1, vsec);
            }
        }
        __syncwarp();
    }

    if (lane == 0) {
        if (!keep_mt) {
            env.single_threaded = 1;
            env.sym_hash_ro     = 0;
            env.hot_cache       = saved_hc;
        }
        ws.out_ok           = 1;
        ws.out_count        = max_idx;
    }
}

// 32-Lane Warp-Parallel String-Pointer Array Initializer (`CMD = 7`)!
// Crushes `const char *const arr[] = { "s1", "s2", ..., 0 };` (e.g., FFmpeg tiff.c 1,500 strings -> 1 atomic, 32x decode!)
static __device__ __noinline__ void warp_exec_str_ptr_array(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, uint32_t lane)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    uint32_t doff   = ws.p2;
    uint32_t alen   = ws.p3;
    uint8_t  vsec   = ws.st_vsec;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const uint16_t* flags = ts.d_flags;
    const char*     src   = ts.d_src;

    uint32_t ok = 1u;
    uint32_t total_ro_bytes = 0u;
    uint32_t total_relocs   = 0u;
    uint32_t total_elems    = 0u;

    // Pass 1: 32-lane validation + exact decoded byte length & reloc count (zero writes on fallback!)
    for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool in_r = (pos < rbrace);
        uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
        uint8_t kp = in_r ? ((pos > lbrace + 1u) ? __ldg(kinds + pos - 1u) : TK_LBRACE) : TK_EOF;
        uint8_t kn = in_r ? ((pos + 1u < rbrace) ? __ldg(kinds + pos + 1u) : TK_RBRACE) : TK_EOF;
        bool is_str  = false;
        bool is_zero = false;
        bool bad     = false;
        uint32_t dec_len = 0u;
        if (in_r) {
            if (k0 == TK_STR) {
                if ((__ldg(flags + pos) & TF_WIDE) == 0 &&
                    (kp == TK_LBRACE || kp == TK_COMMA) &&
                    (kn == TK_COMMA || kn == TK_RBRACE)) {
                    is_str = true;
                    const char* s = src + __ldg(ts.d_off + pos);
                    uint32_t l = __ldg(ts.d_len + pos);
                    uint32_t i = 1u, e = (l > 0u) ? (l - 1u) : 0u;
                    uint32_t dl = 0u;
                    while (i < e) {
                        if (s[i] == '\\') { i++; decode_escape_char(s, i, e); } else i++;
                        dl++;
                    }
                    dec_len = dl + 1u;
                } else bad = true;
            } else if (k0 == TK_INT) {
                if (__ldg(tvals + pos) == 0ULL &&
                    (kp == TK_LBRACE || kp == TK_COMMA) &&
                    (kn == TK_COMMA || kn == TK_RBRACE)) {
                    is_zero = true;
                } else bad = true;
            } else if (k0 == TK_COMMA) {
                if (!(kp == TK_STR || kp == TK_INT)) bad = true;
            } else {
                bad = true;
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0u; break; }
        uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_str);
        uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_str || is_zero);
        uint32_t bsum = dec_len;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) bsum += __shfl_down_sync(0xFFFFFFFFu, bsum, off);
        bsum = __shfl_sync(0xFFFFFFFFu, bsum, 0);
        total_ro_bytes += bsum;
        total_relocs   += __popc(smask);
        total_elems    += __popc(emask);
    }

    if (!ok || total_elems == 0u || total_elems > alen || total_relocs == 0u) {
        if (lane == 0) { ws.out_ok = 0u; ws.out_count = 0u; }
        return;
    }

    uint32_t base_ro = 0u, base_rel = 0u;
    if (lane == 0) {
        base_ro  = tu_alloc_rodata(env, total_ro_bytes, 1u);
        base_rel = env.single_threaded
                   ? (env.num_data_relocs += total_relocs, env.num_data_relocs - total_relocs)
                   : atomicAdd(&env.num_data_relocs, total_relocs);
    }
    base_ro  = __shfl_sync(0xFFFFFFFFu, base_ro, 0);
    base_rel = __shfl_sync(0xFFFFFFFFu, base_rel, 0);

    // Pass 2: 32-lane parallel string decode into env.rodata + parallel R_X86_64_64 REL_RODATA emit!
    uint32_t ro_cur = 0u, rel_cur = 0u, elem_cur = 0u;
    uint32_t below = (1u << lane) - 1u;
    for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool in_r = (pos < rbrace);
        uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
        bool is_str  = in_r && (k0 == TK_STR);
        bool is_zero = in_r && (k0 == TK_INT);
        uint32_t dec_len = 0u;
        const char* s = nullptr;
        uint32_t sl = 0u;
        if (is_str) {
            s  = src + __ldg(ts.d_off + pos);
            sl = __ldg(ts.d_len + pos);
            uint32_t i = 1u, e = (sl > 0u) ? (sl - 1u) : 0u;
            uint32_t dl = 0u;
            while (i < e) {
                if (s[i] == '\\') { i++; decode_escape_char(s, i, e); } else i++;
                dl++;
            }
            dec_len = dl + 1u;
        }
        uint32_t pfx = dec_len;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
            if ((int)lane >= off) pfx += v;
        }
        uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_str);
        uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_str || is_zero);
        if (is_str) {
            uint32_t my_ro   = base_ro + ro_cur + (pfx - dec_len);
            uint32_t my_rel  = base_rel + rel_cur + __popc(smask & below);
            uint32_t my_elem = elem_cur + __popc(emask & below);
            uint32_t i = 1u, e = (sl > 0u) ? (sl - 1u) : 0u;
            uint32_t w = 0u;
            while (i < e) {
                int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (unsigned char)s[i++];
                if (my_ro + w < env.rodata_cap) env.rodata[my_ro + w] = (uint8_t)ch;
                w++;
            }
            if (my_ro + w < env.rodata_cap) env.rodata[my_ro + w] = 0;
            if (my_rel < env.max_data_relocs) {
                env.data_relocs[my_rel] = {doff + my_elem * 8u, my_ro, 0, R_X86_64_64, REL_RODATA, vsec, 0};
            }
        }
        ro_cur   += __shfl_sync(0xFFFFFFFFu, pfx, 31);
        rel_cur  += __popc(smask);
        elem_cur += __popc(emask);
    }
    if (lane == 0) { ws.out_ok = 1u; ws.out_count = total_elems; }
}

// 32-Lane Warp-Parallel Incomplete-Array Element Counter (`CMD = 8`)!
// Counts exact element count of BOTH flat arrays `T arr[] = { e0, e1, ... };` AND positional braced arrays `{ { ... }, { ... } };` (hqxvlc.c!) in <1 cycle/tok!
static __device__ __noinline__ void warp_exec_count_flat_array(
    const TokenStreamSoA& ts, WarpDeclSmem& ws, uint32_t lane)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    const uint8_t* kinds = ts.d_kind;
    if (rbrace <= lbrace + 1u) {
        if (lane == 0) { ws.out_ok = 1u; ws.out_count = 1u; }
        return;
    }
    if (__ldg(kinds + lbrace + 1u) == TK_LBRACE && ts.d_depth) {
        int32_t d1 = __ldg(ts.d_depth + lbrace) + 1;
        uint32_t elems = 0u;
        uint32_t ok = 1u;
        for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
            uint32_t pos = p + lane;
            bool in_r = (pos < rbrace);
            uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
            int32_t d  = in_r ? __ldg(ts.d_depth + pos) : 0;
            bool bad = in_r && (d < d1 || (d == d1 && k0 != TK_LBRACE && k0 != TK_COMMA));
            if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0u; break; }
            elems += __popc(__ballot_sync(0xFFFFFFFFu, in_r && d == d1 && k0 == TK_LBRACE));
        }
        if (lane == 0) {
            ws.out_ok    = (ok && elems > 0u) ? 1u : 0u;
            ws.out_count = elems ? elems : 1u;
        }
        return;
    }
    int cur_pd = 0;
    uint32_t commas = 0u;
    uint32_t ok = 1u;
    for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool in_r = (pos < rbrace);
        uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
        int delta = in_r ? ((k0 == TK_LPAREN) ? 1 : ((k0 == TK_RPAREN) ? -1 : 0)) : 0;
        int pfx = delta;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
            if ((int)lane >= off) pfx += v;
        }
        int pd = cur_pd + pfx;
        bool bad = in_r && (pd < 0 || k0 == TK_LBRACE || k0 == TK_RBRACE ||
                            (pd == 0 && (k0 == TK_LBRACK || k0 == TK_RBRACK || k0 == TK_ASSIGN)));
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0u; break; }
        commas += __popc(__ballot_sync(0xFFFFFFFFu, in_r && pd == 0 && k0 == TK_COMMA));
        cur_pd = __shfl_sync(0xFFFFFFFFu, pd, 31);
    }
    if (cur_pd != 0) ok = 0u;
    if (lane == 0) {
        uint8_t last_k = __ldg(kinds + rbrace - 1u);
        uint32_t cnt = commas + ((last_k == TK_COMMA) ? 0u : 1u);
        ws.out_ok    = ok;
        ws.out_count = cnt ? cnt : 1u;
    }
}

// 32-Lane Warp-Parallel Designated Flat Array Initializer (`{ [idx_expr] = val_expr, ... }`)!
// Crushes Linux `inat_escape_table_2_1`, `x86_cap_flags`, `sdev_bflags_name`, `sof_timestamping_names` (~32x faster!)
// submode: 0 = int/enum scalar (`ws.p4=esz, ws.p5=ekind`), 1 = `char*` string ptr, 2 = `char[N]` string array (`ws.p4=esz`)
static __device__ __noinline__ void warp_exec_designated_flat_array(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, uint32_t lane,
    uint32_t submode, DeferredFuncDecl* all_deferred = nullptr)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    uint32_t doff   = ws.p2;
    uint32_t alen   = ws.p3;
    uint32_t esz    = ws.p4;
    uint8_t  ekind  = (uint8_t)ws.p5;
    uint8_t  vsec   = ws.st_vsec;
    const uint8_t* kinds = ts.d_kind;
    uint8_t* dbase = env.data;
    uint32_t dcap  = env.data_cap;

    // Pass 0: quick 32-lane sanity check (no nested braces or GNU range `...` designators!)
    uint32_t ok = 1u;
    for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool bad = (pos < rbrace) &&
                   (__ldg(kinds + pos) == TK_LBRACE || __ldg(kinds + pos) == TK_RBRACE ||
                    __ldg(kinds + pos) == TK_ELLIPSIS);
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0u; break; }
    }
    if (!ok) {
        if (lane == 0) ws.out_ok = 0u;
        return;
    }

    uint32_t p = lbrace + 1u;
    while (p < rbrace && ok) {
        uint32_t batch_n = 0u;
        uint32_t cur_es  = p;
        int cur_pd = 0;
        while (p < rbrace && batch_n < 32u) {
            uint32_t pos = p + lane;
            bool in_r = (pos < rbrace);
            uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
            int delta = in_r ? ((k0 == TK_LPAREN || k0 == TK_LBRACK) ? 1 :
                                ((k0 == TK_RPAREN || k0 == TK_RBRACK) ? -1 : 0)) : 0;
            int pfx = delta;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
                if ((int)lane >= off) pfx += v;
            }
            int pd = cur_pd + pfx;
            if (__ballot_sync(0xFFFFFFFFu, in_r && pd < 0) != 0u) { ok = 0u; break; }
            uint32_t cmask = __ballot_sync(0xFFFFFFFFu, in_r && pd == 0 && k0 == TK_COMMA);
            uint32_t adv = 32u;
            if (cmask != 0u) {
                uint32_t rem = cmask;
                while (rem != 0u && batch_n < 32u) {
                    int b = __ffs(rem) - 1;
                    rem &= rem - 1u;
                    uint32_t cpos = p + (uint32_t)b;
                    if (cpos > cur_es) {
                        if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = cpos; }
                        batch_n++;
                    }
                    cur_es = cpos + 1u;
                    if (batch_n == 32u) { adv = (uint32_t)b + 1u; cur_pd = 0; break; }
                }
            }
            if (batch_n < 32u) {
                cur_pd = __shfl_sync(0xFFFFFFFFu, pd, 31);
                p += 32u;
                if (p >= rbrace) {
                    if (cur_es < rbrace) {
                        if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = rbrace; }
                        batch_n++;
                    }
                    p = rbrace;
                }
            } else {
                p += adv;
            }
        }
        if (!ok || batch_n == 0u) break;
        __syncwarp();

        // All 32 lanes IN PARALLEL evaluate `[idx_expr] = val_expr`!
        bool lane_ok = true;
        uint32_t my_idx = UINT32_MAX;
        uint32_t my_vs = 0u, my_ee = 0u;
        int64_t my_val = 0;
        if (lane < batch_n) {
            uint32_t es = ws.elem_s[lane];
            uint32_t ee = ws.elem_e[lane];
            my_ee = ee;
            if (es >= ee || __ldg(kinds + es) != TK_LBRACK) {
                lane_ok = false;
            } else {
                uint32_t q = es + 1u;
                int brd = 1;
                while (q < ee && brd > 0) {
                    uint8_t qk = __ldg(kinds + q);
                    if (qk == TK_LBRACK) brd++;
                    else if (qk == TK_RBRACK) brd--;
                    if (brd > 0) q++;
                }
                if (brd != 0 || q + 2u >= ee || __ldg(kinds + q + 1u) != TK_ASSIGN) {
                    lane_ok = false;
                } else {
                    DeclScratchHdr dsh{};
                    dsh.deferred_arr = all_deferred;
                    dsh.is_hdr_only  = 1u;
                    TokCursor ic{&ts, es + 1u, q, all_deferred ? &dsh : nullptr};
                    ConstEval icev{ic, env, 1, nullptr};
                    int64_t iv = 0;
                    if (!icev.try_fast_eval_int_const(iv, false) || ic.pos != q) {
                        ic.pos = es + 1u;
                        iv = icev.eval_cond();
                        if (ic.pos != q) lane_ok = false;
                    }
                    if (lane_ok && (iv < 0 || iv >= 1000000LL)) lane_ok = false;
                    if (lane_ok) {
                        my_idx = (uint32_t)iv;
                        my_vs  = q + 2u;
                        if (submode == 0u) {
                            TokCursor vc{&ts, my_vs, ee, all_deferred ? &dsh : nullptr};
                            ConstEval vcev{vc, env, 1, nullptr};
                            if (!vcev.try_fast_eval_int_const(my_val, false) || vc.pos != ee) {
                                vc.pos = my_vs;
                                my_val = vcev.eval_cond();
                                if (vc.pos != ee) lane_ok = false;
                            }
                        } else {
                            // Verify every token in [my_vs, ee) is TK_STR (or single 0 for char* NULL)!
                            uint8_t vk0 = __ldg(kinds + my_vs);
                            if (vk0 == TK_STR) {
                                for (uint32_t tp = my_vs + 1u; tp < ee; tp++) {
                                    if (__ldg(kinds + tp) != TK_STR) { lane_ok = false; break; }
                                }
                            } else if (!(submode == 1u && my_vs + 1u == ee && vk0 == TK_INT && __ldg(ts.d_val + my_vs) == 0ULL)) {
                                lane_ok = false;
                            }
                        }
                    }
                }
            }
            ws.fb_ntok[lane] = my_idx;
        }
        if (__ballot_sync(0xFFFFFFFFu, !lane_ok) != 0u) { ok = 0u; break; }
        __syncwarp();
        // Check intra-batch duplicate index (preserves C99 last-write-wins!)
        bool has_dup = false;
        if (lane < batch_n) {
            for (uint32_t j = 0; j < lane; j++) {
                if (ws.fb_ntok[j] == my_idx) { has_dup = true; break; }
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, has_dup) != 0u) { ok = 0u; break; }

        // Commit writes IN PARALLEL across all 32 lanes!
        if (lane < batch_n && my_idx < alen) {
            if (submode == 0u) {
                warp_store_numeric_val(dbase, dcap, doff + my_idx * esz, ekind, esz, false, (uint64_t)my_val, false);
            } else if (submode == 2u) {
                // `char[N]` inline string copy
                uint32_t eoff = doff + my_idx * esz;
                uint32_t w = 0u;
                for (uint32_t tp = my_vs; tp < my_ee; tp++) {
                    const char* s = ts.d_src + __ldg(ts.d_off + tp);
                    uint32_t l = __ldg(ts.d_len + tp);
                    uint32_t i = (__ldg(ts.d_flags + tp) & TF_WIDE) ? 2u : 1u;
                    uint32_t e = (l > 0u) ? (l - 1u) : 0u;
                    while (i < e) {
                        int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (unsigned char)s[i++];
                        if (w < esz && eoff + w < dcap) dbase[eoff + w] = (uint8_t)ch;
                        w++;
                    }
                }
            } else if (__ldg(kinds + my_vs) == TK_STR) {
                // `char*` rodata string + REL_RODATA reloc
                TokCursor sc{&ts, my_vs, my_ee, nullptr};
                uint32_t slen = 0u;
                uint32_t selem = TID_I8;
                uint32_t ro_off = emit_string_to_rodata(sc, env, slen, selem);
                uint32_t ridx = atomicAdd(&env.num_data_relocs, 1u);
                if (ridx < env.max_data_relocs) {
                    env.data_relocs[ridx] = {doff + my_idx * 8u, ro_off, 0, R_X86_64_64, REL_RODATA, vsec, 0};
                }
            }
        }
        __syncwarp();
    }
    if (lane == 0) ws.out_ok = ok;
}

// 32-Lane Warp-Parallel Cast/Paren-Wrapped Float Array Initializer (`mode = 14`)!
// Crushes FFmpeg `aacsbr.c` `sbr_qmf_window_us[] = { ((float)(-0.00055f)), ... }` (6.2 ms -> 0.1 ms)!
static __device__ __noinline__ void warp_exec_float_expr_array(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, uint32_t lane)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    uint32_t doff   = ws.p2;
    uint32_t alen   = ws.p3;
    uint32_t esz    = ws.p4;
    uint8_t  ekind  = (uint8_t)ws.p5;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint8_t* dbase = env.data;
    uint32_t dcap  = env.data_cap;

    uint32_t ok = 1u;
    for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool bad = (pos < rbrace) &&
                   (__ldg(kinds + pos) == TK_LBRACE || __ldg(kinds + pos) == TK_RBRACE ||
                    __ldg(kinds + pos) == TK_LBRACK || __ldg(kinds + pos) == TK_ASSIGN);
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0u; break; }
    }
    if (!ok) { if (lane == 0) ws.out_ok = 0u; return; }

    uint32_t p = lbrace + 1u;
    uint32_t idx = 0u;
    while (p < rbrace && ok) {
        uint32_t batch_n = 0u;
        uint32_t cur_es  = p;
        int cur_pd = 0;
        while (p < rbrace && batch_n < 32u) {
            uint32_t pos = p + lane;
            bool in_r = (pos < rbrace);
            uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
            int delta = in_r ? ((k0 == TK_LPAREN) ? 1 : ((k0 == TK_RPAREN) ? -1 : 0)) : 0;
            int pfx = delta;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
                if ((int)lane >= off) pfx += v;
            }
            int pd = cur_pd + pfx;
            if (__ballot_sync(0xFFFFFFFFu, in_r && pd < 0) != 0u) { ok = 0u; break; }
            uint32_t cmask = __ballot_sync(0xFFFFFFFFu, in_r && pd == 0 && k0 == TK_COMMA);
            uint32_t adv = 32u;
            if (cmask != 0u) {
                uint32_t rem = cmask;
                while (rem != 0u && batch_n < 32u) {
                    int b = __ffs(rem) - 1;
                    rem &= rem - 1u;
                    uint32_t cpos = p + (uint32_t)b;
                    if (cpos > cur_es) {
                        if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = cpos; }
                        batch_n++;
                    }
                    cur_es = cpos + 1u;
                    if (batch_n == 32u) { adv = (uint32_t)b + 1u; cur_pd = 0; break; }
                }
            }
            if (batch_n < 32u) {
                cur_pd = __shfl_sync(0xFFFFFFFFu, pd, 31);
                p += 32u;
                if (p >= rbrace) {
                    if (cur_es < rbrace) {
                        if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = rbrace; }
                        batch_n++;
                    }
                    p = rbrace;
                }
            } else {
                p += adv;
            }
        }
        if (!ok || batch_n == 0u) break;
        __syncwarp();

        bool lane_ok = true;
        uint64_t raw = 0ULL;
        if (lane < batch_n) {
            uint32_t s = ws.elem_s[lane], e = ws.elem_e[lane];
            double   vstk[8] = {};
            uint8_t  ostk[8] = {}; // TK_LPAREN, TK_PLUS/TK_MINUS/TK_STAR/TK_SLASH, unary 0x80|TK_MINUS/TK_PLUS/TK_FLOAT_KW
            int vsp = 0, osp = 0;
            bool expect_val = true;
            auto fprec = [](uint8_t o) -> int {
                if (o & 0x80u) return 3;
                if (o == TK_STAR || o == TK_SLASH) return 2;
                if (o == TK_PLUS || o == TK_MINUS) return 1;
                return 0;
            };
            auto fapply = [&]() -> bool {
                if (osp <= 0) return false;
                uint8_t o = ostk[--osp];
                if (o & 0x80u) {
                    if (vsp < 1) return false;
                    uint8_t uo = o & 0x7Fu;
                    if (uo == TK_MINUS) vstk[vsp - 1] = -vstk[vsp - 1];
                    else if (uo == TK_FLOAT_KW) vstk[vsp - 1] = (double)(float)vstk[vsp - 1];
                    return true;
                }
                if (vsp < 2) return false;
                double b = vstk[--vsp];
                double a = vstk[vsp - 1];
                if (o == TK_PLUS) vstk[vsp - 1] = a + b;
                else if (o == TK_MINUS) vstk[vsp - 1] = a - b;
                else if (o == TK_STAR) vstk[vsp - 1] = a * b;
                else if (o == TK_SLASH) { if (b == 0.0) return false; vstk[vsp - 1] = a / b; }
                else return false;
                return true;
            };
            uint32_t q = s;
            while (q < e && lane_ok) {
                uint8_t k = __ldg(kinds + q);
                if (expect_val) {
                    if (k == TK_FLOAT || k == TK_INT) {
                        if (vsp >= 8) { lane_ok = false; break; }
                        double dv = 0.0;
                        uint64_t tv = __ldg(tvals + q);
                        if (k == TK_FLOAT) memcpy(&dv, &tv, 8);
                        else dv = (double)(int64_t)tv;
                        vstk[vsp++] = dv;
                        expect_val = false;
                        q++;
                    } else if (k == TK_MINUS || k == TK_PLUS) {
                        if (osp >= 8) { lane_ok = false; break; }
                        ostk[osp++] = (uint8_t)(k | 0x80u);
                        q++;
                    } else if (k == TK_LPAREN) {
                        // Check `(float)` / `(double)` cast vs grouping `(`
                        uint32_t c = q + 1u;
                        while (c < e && (__ldg(kinds + c) == TK_CONST || __ldg(kinds + c) == TK_VOLATILE)) c++;
                        uint8_t ck = (c < e) ? __ldg(kinds + c) : TK_EOF;
                        if ((ck == TK_FLOAT_KW || ck == TK_DOUBLE || ck == TK_FLOAT32 || ck == TK_FLOAT64) &&
                            c + 1u < e && __ldg(kinds + c + 1u) == TK_RPAREN) {
                            if (ck == TK_FLOAT_KW || ck == TK_FLOAT32) {
                                if (osp >= 8) { lane_ok = false; break; }
                                ostk[osp++] = (uint8_t)(TK_FLOAT_KW | 0x80u);
                            }
                            q = c + 2u;
                        } else {
                            if (osp >= 8) { lane_ok = false; break; }
                            ostk[osp++] = TK_LPAREN;
                            q++;
                        }
                    } else {
                        lane_ok = false;
                    }
                } else {
                    if (k == TK_RPAREN) {
                        while (osp > 0 && ostk[osp - 1] != TK_LPAREN) {
                            if (!fapply()) { lane_ok = false; break; }
                        }
                        if (!lane_ok || osp == 0) { lane_ok = false; break; }
                        osp--;
                        q++;
                    } else {
                        int pr = fprec(k);
                        if (pr == 0) { lane_ok = false; break; }
                        while (osp > 0 && ostk[osp - 1] != TK_LPAREN && fprec(ostk[osp - 1]) >= pr) {
                            if (!fapply()) { lane_ok = false; break; }
                        }
                        if (!lane_ok || osp >= 8) { lane_ok = false; break; }
                        ostk[osp++] = k;
                        expect_val = true;
                        q++;
                    }
                }
            }
            if (lane_ok && !expect_val) {
                while (osp > 0) {
                    if (ostk[osp - 1] == TK_LPAREN || !fapply()) { lane_ok = false; break; }
                }
            } else {
                lane_ok = false;
            }
            if (lane_ok && vsp == 1) {
                double dv = vstk[0];
                memcpy(&raw, &dv, 8);
            } else {
                lane_ok = false;
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, !lane_ok) != 0u) { ok = 0u; break; }
        if (lane < batch_n && idx + lane < alen) {
            warp_store_numeric_val(dbase, dcap, doff + (idx + lane) * esz, ekind, esz, true, raw, false);
        }
        idx += batch_n;
        __syncwarp();
    }
    if (lane == 0) { ws.out_ok = ok; ws.out_count = idx; }
}

// 32-Lane Warp-Parallel Symbol/Function-Pointer Array Initializer (`mode = 13`)!
// Crushes Linux `sys_call_table[]`, `struct attribute *attrs[] = { &dev_attr_..., NULL }`, and designated `[__NR_...] = __x64_sys_...`!
// 2-pass zero-write validation + single atomicAdd for relocs -> 100% exact on fallback, 32x MLP on tu_find_sym_ro!
static __device__ __noinline__ void warp_exec_sym_ptr_array(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, uint32_t lane)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    uint32_t doff   = ws.p2;
    uint32_t alen   = ws.p3;
    uint8_t  vsec   = ws.st_vsec;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const char*     src   = ts.d_src;

    uint32_t ok = 1u;
    for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool bad = (pos < rbrace) &&
                   (__ldg(kinds + pos) == TK_LBRACE || __ldg(kinds + pos) == TK_RBRACE ||
                    __ldg(kinds + pos) == TK_ELLIPSIS);
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0u; break; }
    }
    if (!ok) {
        if (lane == 0) ws.out_ok = 0u;
        return;
    }

    auto parse_ptr_elem = [&](uint32_t vs, uint32_t ee, int32_t& out_sid) -> bool {
        out_sid = -1;
        // Strip outer matching parens `( ... )` and leading `( [const] void * )` casts
        for (int it = 0; it < 6 && vs < ee; it++) {
            if (__ldg(kinds + vs) == TK_LPAREN && __ldg(kinds + ee - 1u) == TK_RPAREN) {
                int pd = 0; bool enc = true;
                for (uint32_t q = vs; q < ee - 1u; q++) {
                    uint8_t qk = __ldg(kinds + q);
                    if (qk == TK_LPAREN) pd++;
                    else if (qk == TK_RPAREN) { pd--; if (pd == 0) { enc = false; break; } }
                }
                if (enc) { vs++; ee--; continue; }
            }
            if (__ldg(kinds + vs) == TK_LPAREN) {
                uint32_t q = vs + 1u;
                while (q < ee && (__ldg(kinds + q) == TK_CONST || __ldg(kinds + q) == TK_VOLATILE)) q++;
                if (q + 2u < ee && __ldg(kinds + q) == TK_VOID && __ldg(kinds + q + 1u) == TK_STAR) {
                    q += 2u;
                    while (q < ee && (__ldg(kinds + q) == TK_CONST || __ldg(kinds + q) == TK_VOLATILE)) q++;
                    if (q < ee && __ldg(kinds + q) == TK_RPAREN) { vs = q + 1u; continue; }
                }
            }
            break;
        }
        if (vs >= ee) return false;
        uint8_t k0 = __ldg(kinds + vs);
        if (vs + 1u == ee && k0 == TK_INT && __ldg(tvals + vs) == 0ULL) return true; // NULL
        if (k0 == TK_AMP) { vs++; if (vs >= ee) return false; k0 = __ldg(kinds + vs); }
        if (vs + 1u == ee && k0 == TK_IDENT) {
            int32_t sid = tu_find_sym_ro(env, src, env.sym_hash, __ldg(tvals + vs),
                                         src + __ldg(ts.d_off + vs), __ldg(ts.d_len + vs));
            if (sid >= 0 && (env.syms[sid].kind == SYM_VAR || env.syms[sid].kind == SYM_FUNC)) {
                out_sid = sid;
                return true;
            }
        }
        return false;
    };

    uint32_t total_relocs = 0u;
    uint32_t base_rel = 0u;
    uint32_t below = (1u << lane) - 1u;

    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) {
            if (!ok) {
                if (lane == 0) ws.out_ok = 0u;
                return;
            }
            if (total_relocs == 0u) {
                if (lane == 0) ws.out_ok = 1u;
                return;
            }
            if (lane == 0) {
                base_rel = env.single_threaded
                           ? (env.num_data_relocs += total_relocs, env.num_data_relocs - total_relocs)
                           : atomicAdd(&env.num_data_relocs, total_relocs);
            }
            base_rel = __shfl_sync(0xFFFFFFFFu, base_rel, 0);
        }

        uint32_t p = lbrace + 1u;
        uint32_t cur_idx = 0u;
        int64_t  max_seen_idx = -1;
        uint32_t rel_cur = 0u;

        while (p < rbrace && ok) {
            uint32_t batch_n = 0u;
            uint32_t cur_es  = p;
            int cur_pd = 0;
            while (p < rbrace && batch_n < 32u) {
                uint32_t pos = p + lane;
                bool in_r = (pos < rbrace);
                uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
                int delta = in_r ? ((k0 == TK_LPAREN || k0 == TK_LBRACK) ? 1 :
                                    ((k0 == TK_RPAREN || k0 == TK_RBRACK) ? -1 : 0)) : 0;
                int pfx = delta;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
                    if ((int)lane >= off) pfx += v;
                }
                int pd = cur_pd + pfx;
                if (__ballot_sync(0xFFFFFFFFu, in_r && pd < 0) != 0u) { ok = 0u; break; }
                uint32_t cmask = __ballot_sync(0xFFFFFFFFu, in_r && pd == 0 && k0 == TK_COMMA);
                uint32_t adv = 32u;
                if (cmask != 0u) {
                    uint32_t rem = cmask;
                    while (rem != 0u && batch_n < 32u) {
                        int b = __ffs(rem) - 1;
                        rem &= rem - 1u;
                        uint32_t cpos = p + (uint32_t)b;
                        if (cpos > cur_es) {
                            if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = cpos; }
                            batch_n++;
                        }
                        cur_es = cpos + 1u;
                        if (batch_n == 32u) { adv = (uint32_t)b + 1u; cur_pd = 0; break; }
                    }
                }
                if (batch_n < 32u) {
                    cur_pd = __shfl_sync(0xFFFFFFFFu, pd, 31);
                    p += 32u;
                    if (p >= rbrace) {
                        if (cur_es < rbrace) {
                            if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = rbrace; }
                            batch_n++;
                        }
                        p = rbrace;
                    }
                } else {
                    p += adv;
                }
            }
            if (!ok || batch_n == 0u) break;
            __syncwarp();

            bool lane_ok = true;
            uint32_t my_desig = UINT32_MAX;
            int32_t  my_sid   = -1;
            if (lane < batch_n) {
                uint32_t es = ws.elem_s[lane];
                uint32_t ee = ws.elem_e[lane];
                uint32_t vs = es;
                if (es < ee && __ldg(kinds + es) == TK_LBRACK) {
                    uint32_t q = es + 1u;
                    int brd = 1;
                    while (q < ee && brd > 0) {
                        uint8_t qk = __ldg(kinds + q);
                        if (qk == TK_LBRACK) brd++;
                        else if (qk == TK_RBRACK) brd--;
                        if (brd > 0) q++;
                    }
                    if (brd != 0 || q + 2u >= ee || __ldg(kinds + q + 1u) != TK_ASSIGN) {
                        lane_ok = false;
                    } else {
                        int64_t iv = 0;
                        if (!try_eval_simple_int_expr_dev(ts, env, es + 1u, q, iv) || iv < 0 || iv >= 1000000LL) {
                            lane_ok = false;
                        } else {
                            my_desig = (uint32_t)iv;
                            vs = q + 2u;
                        }
                    }
                }
                if (lane_ok) {
                    if (!parse_ptr_elem(vs, ee, my_sid)) lane_ok = false;
                }
                ws.fb_ntok[lane] = my_desig;
            }
            if (__ballot_sync(0xFFFFFFFFu, !lane_ok) != 0u) { ok = 0u; break; }
            __syncwarp();

            // Resolve exact sequential/designated element indices + enforce strictly increasing indices (zero dup relocs!)
            uint32_t idx_ok = 1u;
            if (lane == 0) {
                uint32_t ci = cur_idx;
                for (uint32_t j = 0u; j < batch_n; j++) {
                    if (ws.fb_ntok[j] != UINT32_MAX) ci = ws.fb_ntok[j];
                    if ((int64_t)ci <= max_seen_idx) { idx_ok = 0u; break; }
                    max_seen_idx = (int64_t)ci;
                    ws.fb_ntok[j] = ci;
                    ci++;
                }
                cur_idx = ci;
            }
            if (!__shfl_sync(0xFFFFFFFFu, idx_ok, 0)) { ok = 0u; break; }
            __syncwarp();

            uint32_t my_idx = (lane < batch_n) ? ws.fb_ntok[lane] : UINT32_MAX;
            bool emit_rel = (lane < batch_n) && (my_sid >= 0) && (my_idx < alen);
            uint32_t rmask = __ballot_sync(0xFFFFFFFFu, emit_rel);
            if (pass == 0) {
                total_relocs += __popc(rmask);
            } else if (emit_rel) {
                uint32_t my_rel = base_rel + rel_cur + __popc(rmask & below);
                if (my_rel < env.max_data_relocs) {
                    env.data_relocs[my_rel] = {doff + my_idx * 8u, (uint32_t)my_sid, 0, R_X86_64_64, REL_SYM, vsec, 0};
                }
                if (!(env.syms[my_sid].is_referenced & 1u)) env.syms[my_sid].is_referenced |= 1u;
            }
            rel_cur += __popc(rmask);
            __syncwarp();
        }
    }
    if (lane == 0) ws.out_ok = ok;
}

// Phase 3B-Init Warp Executor: executes ONE DeferredGlobalInit using all 32 lanes (called on all cores)
// Requires: env.single_threaded == 0, env.sym_hash_ro == 1, env.hot_cache == nullptr, Phase 3B-Struct & 3B-Func COMPLETE!
static __device__ __noinline__ void run_deferred_global_init_warp(
    const TokenStreamSoA& ts,
    const DeferredGlobalInit& di,
    TuEnv& env,
    WarpDeclSmem& ws,
    uint32_t lane,
    DeferredFuncDecl* all_deferred = nullptr,
    uint32_t* out_mode_fb = nullptr)
{
    DeclScratchHdr dsh{};
    dsh.deferred_arr = all_deferred;
    dsh.is_hdr_only  = 1u;
    void* dsh_ptr = all_deferred ? (void*)&dsh : nullptr;
    if (di.pad[0] == INIT_ASSERT) {
        if (lane == 0) tu_check_assert(env, ts, di.lbrace, di.rbrace, dsh_ptr, nullptr);
        return;
    }
    const TypeRec& vt = env.types[di.decl_tid];
    // Multi-warp pre-validated positional braced-array slice (pad[0] == 1): run 32-lane general braced array directly!
    if (di.pad[0] == 1u && vt.kind == TY_ARRAY) {
        const TypeRec& et = env.types[vt.base];
        if (lane == 0) {
            ws.p0 = di.lbrace; ws.p1 = di.rbrace; ws.p2 = di.doff;
            ws.p3 = vt.is_complete ? vt.array_len : UINT32_MAX;
            ws.p4 = et.size; ws.p5 = vt.base;
            ws.st_vsec = di.vsec; ws.st_al = di.al;
            ws.out_ok = 0u; ws.out_count = 0u;
        }
        __syncwarp();
        warp_exec_general_braced_array(ts, env, ws, nullptr, lane, true, all_deferred, true);
        if (lane == 0 && out_mode_fb) *out_mode_fb = (6u << 8) | 0u;
        __syncwarp();
        if (lane == 0) { ws.p0 = di.lbrace; ws.p1 = di.rbrace; }
        __syncwarp();
        warp_exec_ref_scan(ts, env, ws, lane);
        return;
    }
    const bool braces = __ldg(ts.d_kind + di.lbrace) == TK_LBRACE; // else a string or an expression
    if (braces && vt.kind == TY_ARRAY) {
        const TypeRec& et = env.types[vt.base];
        uint32_t mode = 0u; // 1=flat_num, 2=flat_struct_nd, 6=general_braced, 7=str_ptr
        if (lane == 0) {
            ws.p0 = di.lbrace; ws.p1 = di.rbrace; ws.p2 = di.doff;
            ws.p3 = vt.is_complete ? vt.array_len : UINT32_MAX;
            ws.st_vsec = di.vsec; ws.st_al = di.al;
            ws.out_ok = 0u; ws.out_count = 0u;
            if ((ty_is_int(et) || ty_is_float(et)) &&
                (et.size == 1 || et.size == 2 || et.size == 4 || et.size == 8 || et.size == 16)) {
                mode = 1u; ws.p4 = et.size; ws.p5 = et.kind;
            } else if (et.kind == TY_PTR &&
                       (env.types[et.base].kind == TY_I8 || env.types[et.base].kind == TY_U8)) {
                mode = 7u; ws.p4 = 8u; ws.p5 = 0u;
            } else if (et.kind == TY_PTR) {
                mode = 13u; ws.p4 = 8u; ws.p5 = 0u;
            } else if (et.kind == TY_STRUCT && et.members_count > 0 && et.members_count <= 8) {
                bool f_ok = true;
                for (uint32_t k = 0; k < et.members_count; k++) {
                    const FieldRec& f = env.fields[et.members_start + k];
                    const TypeRec& ft = env.types[f.type_id];
                    if (f.bit_width > 0 || field_is_padding(f) || (!ty_is_int(ft) && !ty_is_float(ft)) || ft.size == 0 || ft.size > 8) {
                        f_ok = false; break;
                    }
                    ws.foff[k] = f.offset; ws.fkind[k] = ft.kind; ws.fsz[k] = (uint8_t)ft.size;
                }
                if (f_ok) { mode = 2u; ws.is_2d = 0; ws.nfields = et.members_count; ws.p4 = et.size; ws.p5 = 0; }
            } else if (et.kind == TY_ARRAY && et.is_complete && et.array_len > 0) {
                const TypeRec& st = env.types[et.base];
                if ((ty_is_int(st) || ty_is_float(st)) &&
                    (st.size == 1 || st.size == 2 || st.size == 4 || st.size == 8)) {
                    mode = 2u; ws.is_2d = 1; ws.nfields = et.array_len; ws.fsz[0] = (uint8_t)st.size;
                    ws.p4 = et.size; ws.p5 = st.kind;
                } else if (st.kind == TY_ARRAY && st.is_complete && st.array_len > 0) {
                    const TypeRec& st3 = env.types[st.base];
                    if ((ty_is_int(st3) || ty_is_float(st3)) &&
                        (st3.size == 1 || st3.size == 2 || st3.size == 4 || st3.size == 8)) {
                        mode = 2u; ws.is_2d = 2; ws.d1_len = et.array_len; ws.nfields = st.array_len;
                        ws.fsz[0] = (uint8_t)st3.size; ws.p4 = et.size; ws.p5 = st3.kind;
                    }
                }
            }
            if (mode == 0u && et.size > 0) {
                uint8_t fk1 = __ldg(ts.d_kind + di.lbrace + 1u);
                if (fk1 == TK_LBRACE || fk1 == TK_LBRACK) {
                    mode = 6u; ws.p4 = et.size; ws.p5 = vt.base;
                }
            }
            ws.cmd = mode;
        }
        __syncwarp();
        mode = ws.cmd;
        uint32_t actual_mode = mode;
        bool done = false;
        bool need_ref = false;

        if (mode == 1u) {
            warp_exec_flat_numeric(ts, env, ws, lane);
            __syncwarp();
            if (ws.out_ok) done = true;
            else if (ty_is_float(et) && (et.size == 4 || et.size == 8)) {
                actual_mode = 14u;
                warp_exec_float_expr_array(ts, env, ws, lane);
                __syncwarp();
                if (ws.out_ok) done = true;
            } else if (ty_is_int(et) && et.size > 0 && et.size <= 8) {
                uint8_t fk1 = (di.lbrace + 1u < di.rbrace) ? __ldg(ts.d_kind + di.lbrace + 1u) : TK_EOF;
                if (fk1 == TK_LBRACK) {
                    actual_mode = 10u;
                    warp_exec_designated_flat_array(ts, env, ws, lane, 0u, all_deferred);
                } else {
                    actual_mode = 3u;
                    warp_exec_int_expr_array(ts, env, ws, nullptr, lane, true, all_deferred);
                }
                __syncwarp();
                if (ws.out_ok) { done = true; need_ref = true; }
            }
        } else if (mode == 7u) {
            uint8_t fk1 = (di.lbrace + 1u < di.rbrace) ? __ldg(ts.d_kind + di.lbrace + 1u) : TK_EOF;
            if (fk1 == TK_LBRACK) {
                actual_mode = 11u;
                warp_exec_designated_flat_array(ts, env, ws, lane, 1u, all_deferred);
                __syncwarp();
                if (ws.out_ok) { done = true; need_ref = true; }
            } else {
                warp_exec_str_ptr_array(ts, env, ws, lane);
                __syncwarp();
                if (ws.out_ok) done = true;
            }
            if (!done) {
                actual_mode = 13u;
                warp_exec_sym_ptr_array(ts, env, ws, lane);
                __syncwarp();
                if (ws.out_ok) done = true;
            }
        } else if (mode == 13u) {
            warp_exec_sym_ptr_array(ts, env, ws, lane);
            __syncwarp();
            if (ws.out_ok) done = true;
        } else if (mode == 2u) {
            uint8_t fk1 = (di.lbrace + 1u < di.rbrace) ? __ldg(ts.d_kind + di.lbrace + 1u) : TK_EOF;
            if (fk1 == TK_LBRACK && et.kind == TY_ARRAY && et.is_complete &&
                (env.types[et.base].kind == TY_I8 || env.types[et.base].kind == TY_U8)) {
                actual_mode = 12u;
                warp_exec_designated_flat_array(ts, env, ws, lane, 2u, all_deferred);
                __syncwarp();
                if (ws.out_ok) { done = true; need_ref = true; }
            } else {
                warp_exec_flat_struct_or_2d(ts, env, ws, lane);
                __syncwarp();
                if (ws.out_ok) {
                    done = true;
                } else if (et.size > 0 && (fk1 == TK_LBRACE || fk1 == TK_LBRACK)) {
                    actual_mode = 6u;
                    if (lane == 0) { ws.p4 = et.size; ws.p5 = vt.base; ws.out_ok = 0u; }
                    __syncwarp();
                    warp_exec_general_braced_array(ts, env, ws, nullptr, lane, true, all_deferred);
                    __syncwarp();
                    if (ws.out_ok) { done = true; need_ref = true; }
                }
            }
        } else if (mode == 6u) {
            warp_exec_general_braced_array(ts, env, ws, nullptr, lane, true, all_deferred);
            __syncwarp();
            if (ws.out_ok) { done = true; need_ref = true; }
        }

        if (!done) {
            if (lane == 0) {
                TokCursor ec{&ts, di.lbrace, di.rbrace + 1u, dsh_ptr};
                emit_global_init(ec, env, di.doff, di.decl_tid, 0, di.vsec);
            }
            need_ref = true;
        }
        if (lane == 0 && out_mode_fb) *out_mode_fb = (actual_mode << 8) | (done ? 0u : 1u);
        __syncwarp();
        if (need_ref) {
            if (lane == 0) { ws.p0 = di.lbrace; ws.p1 = di.rbrace + 1u; }
            __syncwarp();
            warp_exec_ref_scan(ts, env, ws, lane);
        }
        return;
    }

    // TY_STRUCT: unwrap giant array fields with 32-lane warp fast-paths (e.g. twinvqdec.c `tab` 195K tokens!)
    bool by_member = false; // worth it for a large one only
    if (lane == 0) by_member = braces && vt.kind == TY_STRUCT && vt.members_count > 0 && di.rbrace > di.lbrace + 64u && names_direct_members(ts, env, vt, di.lbrace, di.rbrace);
    if (__ballot_sync(0xFFFFFFFFu, by_member) != 0u) {
        if (lane == 0) {
            ws.st_doff = di.doff; ws.st_decl_tid = di.decl_tid; ws.st_vsec = di.vsec;
            ws.st_lbrace = di.lbrace; ws.st_rbrace = di.rbrace;
            ws.gs_fidx = ws.gs_top = 0u; ws.gs_nfields = vt.members_count; ws.gs_fstart = vt.members_start;
            ws.gs_end_rb = di.rbrace; ws.gs_pure_lit = 1u;
            ws.p0 = di.lbrace + 1u; // cursor pos
            ws.cmd = 0u;
        }
        __syncwarp();
        TokCursor cur{&ts, di.lbrace + 1u, di.rbrace + 1u, dsh_ptr};
        while (true) {
            if (lane == 0) {
                ws.cmd = 0u;
                while (cur.pos < ws.gs_end_rb && cur.kind() != TK_RBRACE && (ws.gs_fidx < ws.gs_nfields || cur.kind() == TK_DOT)) {
                    if (cur.kind() == TK_DOT || (cur.kind() == TK_IDENT && cur.kind(1) == TK_COLON)) { // .field = value, or field: value
                        if (cur.kind(1) == TK_IDENT && cur.kind(2) == TK_ASSIGN) {
                            uint64_t fh = cur.tok_val(1);
                            uint32_t fl = cur.tok_len(1);
                            uint32_t found = ws.gs_nfields;
                            for (uint32_t k = 0; k < ws.gs_nfields; k++) {
                                const FieldRec& cf = env.fields[ws.gs_fstart + k];
                                if (cf.name_hash == fh && cf.name_len == fl) { found = k; break; }
                            }
                            if (found < ws.gs_nfields) {
                                go_to_field(cur, env, ws, found);
                                cur.pos += 3u;
                            } else {
                                ws.gs_pure_lit = 0u;
                                cur.pos = ws.st_lbrace;
                                emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                                cur.pos = ws.gs_end_rb;
                                break;
                            }
                        } else {
                            ws.gs_pure_lit = 0u;
                            cur.pos = ws.st_lbrace;
                            emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                            cur.pos = ws.gs_end_rb;
                            break;
                        }
                    }
                    while (ws.gs_fidx < ws.gs_nfields && field_is_padding(env.fields[ws.gs_fstart + ws.gs_fidx])) ws.gs_fidx++;
                    if (ws.gs_fidx >= ws.gs_nfields) break;
                    const FieldRec& f = env.fields[ws.gs_fstart + ws.gs_fidx];
                    const TypeRec& ft = env.types[f.type_id];
                    uint32_t flb = cur.pos;
                    uint32_t frb = (cur.kind() == TK_LBRACE && ts.d_match && ts.d_match[flb] != UINT32_MAX && ts.d_match[flb] < ws.gs_end_rb)
                                   ? ts.d_match[flb] : UINT32_MAX;
                    if (ft.kind == TY_ARRAY && frb != UINT32_MAX && frb > flb + 64u) {
                        const TypeRec& et = env.types[ft.base];
                        if ((ty_is_int(et) || ty_is_float(et)) &&
                            (et.size == 1 || et.size == 2 || et.size == 4 || et.size == 8 || et.size == 16)) {
                            ws.gs_cur_lb = flb; ws.gs_cur_rb = frb;
                            ws.gs_cur_foff = ws.st_doff + f.offset; ws.gs_cur_ftid = f.type_id;
                            ws.cmd = 1u; ws.p0 = flb; ws.p1 = frb; ws.p2 = ws.gs_cur_foff;
                            ws.p3 = ft.is_complete ? ft.array_len : UINT32_MAX;
                            ws.p4 = et.size; ws.p5 = et.kind;
                            ws.out_ok = 0u; ws.out_count = 0u;
                            break;
                        } else if (et.kind == TY_ARRAY && et.is_complete && et.array_len > 0) {
                            const TypeRec& st2 = env.types[et.base];
                            if ((ty_is_int(st2) || ty_is_float(st2)) &&
                                (st2.size == 1 || st2.size == 2 || st2.size == 4 || st2.size == 8)) {
                                ws.gs_cur_lb = flb; ws.gs_cur_rb = frb;
                                ws.gs_cur_foff = ws.st_doff + f.offset; ws.gs_cur_ftid = f.type_id;
                                ws.cmd = 2u; ws.is_2d = 1u; ws.nfields = et.array_len; ws.fsz[0] = (uint8_t)st2.size;
                                ws.p0 = flb; ws.p1 = frb; ws.p2 = ws.gs_cur_foff;
                                ws.p3 = ft.is_complete ? ft.array_len : UINT32_MAX;
                                ws.p4 = et.size; ws.p5 = st2.kind;
                                ws.out_ok = 0u; ws.out_count = 0u;
                                break;
                            }
                        }
                    }
                    ws.gs_pure_lit = 0u;
                    emit_global_field_init(cur, env, ws.st_doff, f, 1, ws.st_vsec, nullptr);
                    ws.gs_fidx++;
                    if (!cur.match(TK_COMMA)) break;
                }
            }
            __syncwarp();
            uint32_t scmd = ws.cmd;
            if (scmd == 0u) break;
            if (scmd == 1u)      warp_exec_flat_numeric(ts, env, ws, lane);
            else if (scmd == 2u) warp_exec_flat_struct_or_2d(ts, env, ws, lane);
            __syncwarp();
            if (lane == 0) {
                if (ws.out_ok != 0u) {
                    cur.pos = ws.gs_cur_rb + 1u;
                } else {
                    ws.gs_pure_lit = 0u;
                    cur.pos = ws.gs_cur_lb;
                    emit_global_init(cur, env, ws.gs_cur_foff, ws.gs_cur_ftid, 1, ws.st_vsec);
                }
                ws.gs_fidx++;
                if (!cur.match(TK_COMMA)) cur.pos = ws.gs_end_rb;
            }
            // Lane 0 works alone here and where the loop starts again. Without this, clang 22 sends the other lanes straight on to
            // read ws.cmd, before lane 0 has written it.
            __syncwarp();
        }
        if (lane == 0 && out_mode_fb) *out_mode_fb = (8u << 8) | (ws.gs_pure_lit ? 0u : 1u);
        __syncwarp();
        if (!ws.gs_pure_lit) {
            if (lane == 0) { ws.p0 = di.lbrace; ws.p1 = di.rbrace + 1u; }
            __syncwarp();
            warp_exec_ref_scan(ts, env, ws, lane);
        }
        return;
    }

    // Generic fallback
    if (lane == 0) {
        TokCursor ec{&ts, di.lbrace, di.rbrace + 1u, dsh_ptr};
        emit_global_init(ec, env, di.doff, di.decl_tid, 0, di.vsec);
        ws.p0 = di.lbrace; ws.p1 = di.rbrace + 1u;
        if (out_mode_fb) *out_mode_fb = (9u << 8) | 1u;
    }
    __syncwarp();
    warp_exec_ref_scan(ts, env, ws, lane);
}

// 32-Lane Batched Warp-Parallel Function Registration (32x MLP on tu_find_sym + SymRec + FuncJob + DeferredFuncDecl!)
// Called INLINE from warp_exec_scan_batch (zero return to caller, zero register spills!)
__device__ inline void warp_flush_func_batch_inline(
    const TokenStreamSoA& ts,
    uint32_t tu_id,
    TuEnv& env,
    FuncJob* my_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t& io_n_jobs,
    WarpDeclSmem& ws,
    DeferredFuncDecl* deferred_arr,
    uint32_t* deferred_count,
    uint32_t max_deferred,
    uint32_t& io_chunk_base,
    uint32_t& io_chunk_rem,
    uint32_t lane)
{
    uint32_t n = ws.fb_n;
    if (n == 0u) return;
    bool active = (lane < n);
    uint32_t ntok = active ? ws.fb_ntok[lane] : 0u;
    uint64_t nh   = active ? __ldg(ts.d_val + ntok) : 0ULL;
    uint32_t no   = active ? __ldg(ts.d_off + ntok) : 0u;
    uint32_t nl   = active ? __ldg(ts.d_len + ntok) : 0u;
    if (active) ws.fb_nh[lane] = nh;
    // ALL 32 LANES run tu_find_sym_ro IN PARALLEL -> 32x GDDR6/L2 memory-level parallelism!
    int32_t sid = active ? tu_find_sym_ro(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl) : -1;
    if (active) ws.fb_sid[lane] = sid;
    __syncwarp();

    // Check for any intra-batch duplicate symbol names (rare <1% of batches!) or already-defined func redefs
    bool dup_in_batch = false;
    if (active) {
        for (uint32_t j = 0; j < lane; j++) {
            if (ws.fb_nh[j] == nh) { dup_in_batch = true; break; }
        }
    }
    uint32_t meta     = active ? ws.fb_meta[lane] : 0u;
    uint8_t  end_kind = (uint8_t)(meta >> 16);
    uint16_t qflags   = (uint16_t)(meta & 0xFFFFu);
    uint32_t start_p  = active ? ws.fb_start[lane] : 0u;
    uint32_t end_tok  = active ? ws.fb_end[lane] : 0u;
    uint32_t body_e   = active ? ws.fb_body_e[lane] : 0u;

    // Also check if any lane's pre-existing symbol is non-func, already defined def, or near job-cap limit
    uint32_t safe_jlim = (max_jobs_per_tu > 4096u) ? (max_jobs_per_tu - 4096u) : 0u;
    bool near_jcap = (lane == 0) && (io_n_jobs + 32u >= safe_jlim);
    bool tricky = near_jcap || dup_in_batch || (active && sid >= 0 && (env.syms[sid].kind != SYM_FUNC || (end_kind == 2 && env.syms[sid].is_defined)));
    if (__ballot_sync(0xFFFFFFFFu, tricky) != 0u) {
        // Rare batch with intra-batch duplicate (e.g. proto + def in same 32-func window): handle in exact order on lane 0!
        if (lane == 0) {
            for (uint32_t i = 0; i < n; i++) {
                uint32_t nt = ws.fb_ntok[i];
                uint64_t h  = ws.fb_nh[i];
                uint32_t o  = __ldg(ts.d_off + nt);
                uint32_t l  = __ldg(ts.d_len + nt);
                uint32_t m  = ws.fb_meta[i];
                uint8_t  ek = (uint8_t)(m >> 16);
                uint16_t qf = (uint16_t)(m & 0xFFFFu);
                int32_t  s  = tu_find_sym(env, ts.d_src, env.sym_hash, h, ts.d_src + o, l);
                if (ek == 1) {
                    if (s >= 0) {
                        if (env.syms[s].kind == SYM_FUNC && weak_mark(qf)) env.syms[s].is_weak = weak_mark(qf);
                        if (env.syms[s].kind == SYM_FUNC) env.syms[s].marks |= sym_marks(qf);
                    } else {
                        if (io_chunk_rem == 0u) {
                            uint32_t b = atomicAdd(deferred_count, 32u);
                            if (b < max_deferred) { io_chunk_base = b; io_chunk_rem = (b + 32u <= max_deferred) ? 32u : (max_deferred - b); }
                        }
                        if (io_chunk_rem > 0u) {
                            uint32_t didx = io_chunk_base++; io_chunk_rem--;
                            SymRec sr{};
                            sr.name_hash = h; sr.name_off = o; sr.name_len = l;
                            sr.type_id = UINT32_MAX; sr.kind = SYM_FUNC;
                            sr.linkage = (qf & SF_STATIC) ? LINK_STATIC : LINK_EXTERN; sr.declared_static = (qf & SF_STATIC) ? 1 : 0;
                            sr.section = SEC_UNDEF; sr.is_defined = 0;
                            sr.is_weak = weak_mark(qf);
                            sr.marks = sym_marks(qf);
                            sr.val = (int64_t)didx;
                            int32_t ns = tu_add_sym(env, env.sym_hash, sr);
                            if (ns >= 0) {
                                deferred_arr[didx] = {tu_id, ws.fb_start[i], ws.fb_end[i] + 1u, UINT32_MAX,
                                                      (uint32_t)ns, UINT32_MAX, 0, 0, qf};
                            } else deferred_arr[didx].skip = 1;
                        }
                    }
                } else {
                    uint32_t bs = ws.fb_end[i], be = ws.fb_body_e[i];
                    if (be > bs && (s < 0 || env.syms[s].kind == SYM_FUNC)) {
                        if (io_chunk_rem == 0u) {
                            uint32_t b = atomicAdd(deferred_count, 32u);
                            if (b < max_deferred) { io_chunk_base = b; io_chunk_rem = (b + 32u <= max_deferred) ? 32u : (max_deferred - b); }
                        }
                        if (io_chunk_rem > 0u) {
                            uint32_t didx = io_chunk_base++; io_chunk_rem--;
                            bool is_gnu_ext_inl = ((qf & SF_EXTERN) != 0) && ((qf & SF_INLINE) != 0);
                            uint8_t link = ((qf & SF_STATIC) || is_gnu_ext_inl) ? LINK_STATIC : LINK_GLOBAL;
                            if (s < 0) {
                                SymRec sr{};
                                sr.name_hash = h; sr.name_off = o; sr.name_len = l;
                                sr.type_id = UINT32_MAX; sr.kind = SYM_FUNC; sr.linkage = link; sr.declared_static = (qf & SF_STATIC) ? 1 : 0;
                                sr.section = SEC_TEXT; sr.is_defined = 1;
                                sr.is_weak = weak_mark(qf);
                                sr.marks = sym_marks(qf);
                                sr.val = (int64_t)didx;
                                s = tu_add_sym(env, env.sym_hash, sr);
                            } else {
                                if (env.syms[s].type_id == UINT32_MAX) deferred_arr[(uint32_t)env.syms[s].val].skip = 1;
                                env.syms[s].type_id = UINT32_MAX; env.syms[s].linkage = tu_merge_func_linkage(env.syms[s], (qf & SF_STATIC) != 0, link);
                                if (env.syms[s].is_defined) { env.syms[s].has_old_body = 1; env.syms[s].is_inline_asm = 0; }
                                env.syms[s].section = SEC_TEXT; env.syms[s].is_defined = 1;
                                if (weak_mark(qf)) env.syms[s].is_weak = weak_mark(qf);
                                env.syms[s].marks |= sym_marks(qf);
                                env.syms[s].val = (int64_t)didx;
                                tu_hot_update_sym(env, h, l, s, SYM_FUNC, UINT32_MAX);
                            }
                            if (s >= 0) {
                                uint32_t tlen = be - bs + 1u;
                                bool is_si = (((qf & SF_STATIC) || is_gnu_ext_inl) && (qf & SF_INLINE) && !(qf & SF_USED));
                                bool is_sc = (((qf & SF_STATIC) || is_gnu_ext_inl) && !(qf & SF_USED));
                                uint32_t jlim = (is_si && max_jobs_per_tu > 4096u) ? (max_jobs_per_tu - 4096u) : max_jobs_per_tu;
                                if (!(qf & SF_WEAK) && tlen == 2u && __ldg(ts.d_kind + bs) == TK_LBRACE && __ldg(ts.d_kind + be) == TK_RBRACE) {
                                    env.syms[s].is_inline_asm = 3;
                                }
                                uint32_t jslot = UINT32_MAX;
                                if (io_n_jobs >= jlim) env.overflow |= 1u << TBL_JOBS;
                                if (io_n_jobs < jlim) {
                                    jslot = tu_func_job_slot(env, my_jobs, io_n_jobs, (uint32_t)s);
                                    FuncJob& fj = my_jobs[jslot];
                                    fj.tu_id = tu_id; fj.sym_id = (uint32_t)s; fj.type_id = 0;
                                    fj.body_start = bs; fj.body_end = be; fj.tok_len = tlen;
                                    fj.code_off = 0; fj.code_len = 0; fj.reloc_off = 0; fj.reloc_count = 0;
                                    fj.text_sec_off = 0; fj.error_code = 0;
                                    fj.func_flags = (is_si ? 1u : 0u) | ((qf & SF_USED) ? 32u : 0u) | (is_sc ? 128u : 0u);
                                }
                                deferred_arr[didx] = {tu_id, ws.fb_start[i], bs, be, (uint32_t)s, jslot, 1, 0, qf};
                            } else deferred_arr[didx].skip = 1;
                        }
                    }
                }
            }
            ws.fb_n = 0u;
        }
        return;
    }

    // FAST PATH (99%+ of batches!): All n lanes have distinct symbol names!
    // 1. Existing prototypes: skip in O(1)!
    if (active && end_kind == 1 && sid >= 0) {
        if (weak_mark(qflags)) env.syms[sid].is_weak = weak_mark(qflags);
        env.syms[sid].marks |= sym_marks(qflags);
    }
    bool need_def  = active && ((end_kind == 1 && sid < 0) || (end_kind == 2 && body_e > end_tok));
    bool need_nsym = need_def && (sid < 0);
    bool is_gnu_ext_inl = ((qflags & SF_EXTERN) != 0) && ((qflags & SF_INLINE) != 0);
    bool is_si = (((qflags & SF_STATIC) || is_gnu_ext_inl) && (qflags & SF_INLINE) && !(qflags & SF_USED));
    bool is_sc = (((qflags & SF_STATIC) || is_gnu_ext_inl) && !(qflags & SF_USED));

    uint32_t def_mask  = __ballot_sync(0xFFFFFFFFu, need_def);
    uint32_t below     = (1u << lane) - 1u;
    uint32_t tot_def   = __popc(def_mask);

    // Reserve deferred chunk slots & sym slots on lane 0, broadcast base offsets!
    uint32_t base_sym  = 0;
    uint32_t base_job  = 0;
    uint32_t c_base0 = 0, c_rem0 = 0, c_base1 = 0;
    if (lane == 0) {
        base_sym = env.num_syms;
        base_job = io_n_jobs;
        if (tot_def > 0u) {
            if (io_chunk_rem >= tot_def) {
                c_base0 = io_chunk_base; c_rem0 = tot_def;
                io_chunk_base += tot_def; io_chunk_rem -= tot_def;
            } else {
                c_base0 = io_chunk_base; c_rem0 = io_chunk_rem;
                uint32_t need2 = tot_def - c_rem0;
                uint32_t b = atomicAdd(deferred_count, 32u);
                if (b < max_deferred) {
                    c_base1 = b;
                    uint32_t avail = (b + 32u <= max_deferred) ? 32u : (max_deferred - b);
                    if (need2 <= avail) {
                        io_chunk_base = b + need2; io_chunk_rem = avail - need2;
                    } else {
                        io_chunk_base = b + avail; io_chunk_rem = 0u;
                    }
                } else {
                    c_base1 = max_deferred;
                    io_chunk_rem = 0u;
                }
            }
        }
    }
    base_sym = __shfl_sync(0xFFFFFFFFu, base_sym, 0);
    base_job = __shfl_sync(0xFFFFFFFFu, base_job, 0);
    c_base0  = __shfl_sync(0xFFFFFFFFu, c_base0, 0);
    c_rem0   = __shfl_sync(0xFFFFFFFFu, c_rem0, 0);
    c_base1  = __shfl_sync(0xFFFFFFFFu, c_base1, 0);

    uint32_t my_def_rank = __popc(def_mask & below);
    uint32_t didx = (my_def_rank < c_rem0) ? (c_base0 + my_def_rank) : (c_base1 + (my_def_rank - c_rem0));
    bool has_didx = need_def && (didx < max_deferred);

    uint32_t nsym_mask = __ballot_sync(0xFFFFFFFFu, has_didx && (sid < 0));
    uint32_t tot_nsym  = __popc(nsym_mask);
    uint32_t my_sid_u = (sid >= 0) ? (uint32_t)sid : (base_sym + __popc(nsym_mask & below));
    bool sym_ok = has_didx && (my_sid_u < env.max_syms);

    uint32_t jlim = (is_si && max_jobs_per_tu > 4096u) ? (max_jobs_per_tu - 4096u) : max_jobs_per_tu;
    bool need_job = sym_ok && (end_kind == 2);
    uint32_t job_mask = __ballot_sync(0xFFFFFFFFu, need_job);
    uint32_t my_jrank = __popc(job_mask & below);
    uint32_t my_jslot = (need_job && (base_job + my_jrank < jlim)) ? (base_job + my_jrank) : UINT32_MAX;
    if (need_job && my_jslot == UINT32_MAX) atomicOr(&env.overflow, 1u << TBL_JOBS);

    // ALL 32 LANES write SymRec (only non-zero fields!), FuncJob, and DeferredFuncDecl IN PARALLEL!
    if (sym_ok) {
        SymRec& dst = env.syms[my_sid_u];
        if (sid < 0) {
            uint8_t link = (end_kind == 1)
                ? ((qflags & SF_STATIC) ? LINK_STATIC : LINK_EXTERN)
                : (((qflags & SF_STATIC) || is_gnu_ext_inl) ? LINK_STATIC : LINK_GLOBAL);
            dst.name_hash  = nh;
            dst.name_off   = no;
            dst.name_len   = nl;
            dst.type_id    = UINT32_MAX;
            dst.kind       = SYM_FUNC;
            dst.linkage    = link;
            dst.declared_static = (qflags & SF_STATIC) ? 1 : 0;
            dst.section    = (end_kind == 1) ? SEC_UNDEF : SEC_TEXT;
            dst.is_defined = (end_kind == 2) ? 1 : 0;
            dst.is_weak    = weak_mark(qflags);
            dst.marks = sym_marks(qflags);
            dst.val        = (int64_t)didx;
        } else {
            // Earlier prototype upgraded to definition!
            if (dst.type_id == UINT32_MAX) deferred_arr[(uint32_t)dst.val].skip = 1;
            dst.type_id    = UINT32_MAX;
            dst.linkage    = tu_merge_func_linkage(dst, (qflags & SF_STATIC) != 0, is_gnu_ext_inl ? LINK_STATIC : LINK_GLOBAL);
            dst.section    = SEC_TEXT;
            dst.is_defined = 1;
            if (weak_mark(qflags)) dst.is_weak = weak_mark(qflags);
            dst.marks |= sym_marks(qflags);
            dst.val        = (int64_t)didx;
        }
        if (end_kind == 2) {
            uint32_t tlen = body_e - end_tok + 1u;
            if (!(qflags & SF_WEAK) && tlen == 2u &&
                __ldg(ts.d_kind + end_tok) == TK_LBRACE && __ldg(ts.d_kind + body_e) == TK_RBRACE) {
                dst.is_inline_asm = 3;
            }
            if (my_jslot != UINT32_MAX) {
                FuncJob& fj = my_jobs[my_jslot];
                fj.tu_id = tu_id; fj.sym_id = my_sid_u; fj.type_id = 0;
                fj.body_start = end_tok; fj.body_end = body_e; fj.tok_len = tlen;
                fj.code_off = 0; fj.code_len = 0; fj.reloc_off = 0; fj.reloc_count = 0;
                fj.text_sec_off = 0; fj.error_code = 0;
                fj.func_flags = (is_si ? 1u : 0u) | ((qflags & SF_USED) ? 32u : 0u) | (is_sc ? 128u : 0u);
            }
            deferred_arr[didx] = {tu_id, start_p, end_tok, body_e, my_sid_u, my_jslot, 1, 0, qflags};
        } else {
            deferred_arr[didx] = {tu_id, start_p, end_tok + 1u, UINT32_MAX, my_sid_u, UINT32_MAX, 0, 0, qflags};
        }
        ws.fb_sid[lane] = (int32_t)my_sid_u;
    } else if (has_didx) {
        deferred_arr[didx].skip = 1;
    }
    uint32_t valid_nsym_mask = __ballot_sync(0xFFFFFFFFu, need_nsym && sym_ok);
    uint32_t valid_job_mask  = __ballot_sync(0xFFFFFFFFu, my_jslot != UINT32_MAX);
    __syncwarp();

    // Lane 0 links the newly created symbols into env.sym_hash[] & preserves hot typedefs in s_hot!
    if (lane == 0) {
        DeclHotCache* hc = env.hot_cache;
        uint32_t rem = valid_nsym_mask;
        while (rem != 0u) {
            int b = __ffs(rem) - 1;
            rem &= rem - 1u;
            int32_t idx = ws.fb_sid[b];
            uint64_t h  = ws.fb_nh[b];
            uint32_t slot = (uint32_t)(h & (TU_SYM_HASH_CAP - 1u));
            env.syms[idx].next_hash = env.sym_hash[slot];
            env.sym_hash[slot] = idx;
            if (hc) {
                uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
                if (hc->sym_h[cs] == h) hc->sym_meta[cs] = 0u;
            }
        }
        // Also update s_hot for existing prototypes upgraded to defs
        uint32_t up_mask = def_mask & ~nsym_mask;
        while (up_mask != 0u) {
            int b = __ffs(up_mask) - 1;
            up_mask &= up_mask - 1u;
            int32_t idx = ws.fb_sid[b];
            if (idx >= 0 && hc) {
                uint64_t h = ws.fb_nh[b];
                uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
                if (hc->sym_h[cs] == h) hc->sym_meta[cs] = 0u;
            }
        }
        if (base_sym + tot_nsym <= env.max_syms) env.num_syms = base_sym + tot_nsym;
        else env.num_syms = env.max_syms;
        uint32_t added_jobs = __popc(valid_job_mask);
        if (base_job + added_jobs > io_n_jobs) io_n_jobs = base_job + added_jobs;
        ws.fb_n = 0u;
    }
}

// ============================================================
// Shared Fast-Path Helpers for Phase 3A (used by BOTH Prescan-Replay AND Scan-Batch!)
// ============================================================

// Read-only matcher for Linux 6.12 `__ADDRESSABLE(sym)`:
// `static void * [const|volatile] __attribute__((...))... NAME = (void *)(uintptr_t)&TARGET;`
// Matches ONLY when all attributes are `used`/`__used__` and `section(".discard.addressable")`.
__device__ inline bool try_match_addressable_ro(
    const TokenStreamSoA& ts, uint32_t cur_pos, uint32_t lim,
    uint32_t& out_name_tok, uint32_t& out_target_tok,
    uint32_t& out_sec_str_tok, uint32_t& out_after_semi)
{
    static constexpr uint64_t H_USED     = decl_fnv1a_cstr("used");
    static constexpr uint64_t H_PUSED    = decl_fnv1a_cstr("__used__");
    static constexpr uint64_t H_SECTION  = decl_fnv1a_cstr("section");
    static constexpr uint64_t H_PSECTION = decl_fnv1a_cstr("__section__");
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    if (cur_pos + 16u >= lim) return false;
    if (__ldg(kinds + cur_pos) != TK_STATIC || __ldg(kinds + cur_pos + 1u) != TK_VOID ||
        __ldg(kinds + cur_pos + 2u) != TK_STAR) return false;
    uint32_t p = cur_pos + 3u;
    while (p < lim && (__ldg(kinds + p) == TK_CONST || __ldg(kinds + p) == TK_VOLATILE || __ldg(kinds + p) == TK_RESTRICT)) p++;
    uint32_t sec_str_tok = UINT32_MAX;
    uint32_t plim = (cur_pos + 64u < lim) ? (cur_pos + 64u) : lim;
    while (p < plim && __ldg(kinds + p) == TK_ATTRIBUTE) {
        p++;
        if (p >= plim || __ldg(kinds + p) != TK_LPAREN) return false;
        uint32_t as = p, ae = p + 1u;
        int pd = 1;
        while (ae < plim && pd > 0) {
            uint8_t ck = __ldg(kinds + ae);
            if (ck == TK_LPAREN) pd++; else if (ck == TK_RPAREN) pd--;
            ae++;
        }
        if (pd != 0) return false;
        for (uint32_t i = as; i < ae; i++) {
            if (__ldg(kinds + i) == TK_IDENT) {
                uint64_t h = __ldg(tvals + i);
                if (h == H_USED || h == H_PUSED) continue;
                if ((h == H_SECTION || h == H_PSECTION) &&
                    i + 3u < ae && __ldg(kinds + i + 1u) == TK_LPAREN &&
                    __ldg(kinds + i + 2u) == TK_STR && __ldg(kinds + i + 3u) == TK_RPAREN) {
                    uint32_t so = __ldg(ts.d_off + i + 2u), sl = __ldg(ts.d_len + i + 2u);
                    if (sl == 22u && dev_streq_cstr(ts.d_src + so + 1u, 20u, ".discard.addressable")) {
                        sec_str_tok = i + 2u;
                        i += 3u;
                        continue;
                    }
                    return false;
                }
                return false;
            }
        }
        p = ae;
    }
    if (sec_str_tok == UINT32_MAX || p + 10u >= plim) return false;
    if (__ldg(kinds + p) != TK_IDENT) return false;
    uint32_t name_tok = p++;
    if (__ldg(kinds + p) != TK_ASSIGN) return false;
    p++;
    // Match `( void * ) ( uintptr_t | unsigned long ) & TARGET ;`
    if (__ldg(kinds + p) != TK_LPAREN || __ldg(kinds + p + 1u) != TK_VOID ||
        __ldg(kinds + p + 2u) != TK_STAR || __ldg(kinds + p + 3u) != TK_RPAREN) return false;
    p += 4u;
    if (p + 5u >= plim || __ldg(kinds + p) != TK_LPAREN) return false;
    p++;
    if (__ldg(kinds + p) == TK_IDENT && __ldg(kinds + p + 1u) == TK_RPAREN) {
        p += 2u;
    } else if (p + 2u < plim && __ldg(kinds + p) == TK_UNSIGNED && __ldg(kinds + p + 1u) == TK_LONG && __ldg(kinds + p + 2u) == TK_RPAREN) {
        p += 3u;
    } else {
        return false;
    }
    if (p + 2u >= plim || __ldg(kinds + p) != TK_AMP ||
        __ldg(kinds + p + 1u) != TK_IDENT || __ldg(kinds + p + 2u) != TK_SEMI) return false;
    out_name_tok    = name_tok;
    out_target_tok  = p + 1u;
    out_sec_str_tok = sec_str_tok;
    out_after_semi  = p + 3u;
    return true;
}

// ~300-cycle exact TuEnv emitter for Linux `__ADDRESSABLE(sym)` (ZERO O(N^2) cdata scan, cached vsec!)
__device__ inline bool try_exec_addressable_dev(
    const TokenStreamSoA& ts, TuEnv& env,
    uint32_t name_tok, uint32_t target_tok, uint32_t sec_str_tok,
    uint8_t& cached_vsec)
{
    uint64_t th = __ldg(ts.d_val + target_tok);
    uint32_t to = __ldg(ts.d_off + target_tok);
    uint32_t tl = __ldg(ts.d_len + target_tok);
    int32_t tsid = tu_find_sym(env, ts.d_src, env.sym_hash, th, ts.d_src + to, tl);
    if (tsid < 0 || (env.syms[tsid].kind != SYM_FUNC && env.syms[tsid].kind != SYM_VAR)) return false;

    uint64_t nh = __ldg(ts.d_val + name_tok);
    uint32_t no = __ldg(ts.d_off + name_tok);
    uint32_t nl = __ldg(ts.d_len + name_tok);
    if (tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl) >= 0) return false;

    if (cached_vsec < SEC_FIRST_CUSTOM) {
        uint32_t so = __ldg(ts.d_off + sec_str_tok), sl = __ldg(ts.d_len + sec_str_tok);
        if (sl < 2u) return false;
        cached_vsec = tu_get_or_add_custom_sec(env, ts.d_src, so + 1u, sl - 2u, false, false, false, 8u);
        if (cached_vsec < SEC_FIRST_CUSTOM) return false;
    }

    uint32_t doff = tu_alloc_data(env, 8u, 8u);
    if (doff == UINT32_MAX || env.num_data_relocs >= env.max_data_relocs) return false;
    if (doff + 8u <= env.data_cap) {
        for (uint32_t b = 0u; b < 8u; b++) env.data[doff + b] = 0u;
    }
    env.data_relocs[env.num_data_relocs++] = {doff, (uint32_t)tsid, 0, R_X86_64_64, REL_SYM, cached_vsec, 0};
    env.syms[tsid].is_referenced |= 1u;

    SymRec sr{};
    sr.name_hash  = nh; sr.name_off = no; sr.name_len = nl;
    sr.type_id    = TID_VOIDPTR; sr.kind = SYM_VAR;
    sr.linkage    = LINK_STATIC; sr.section = cached_vsec;
    sr.val        = (int64_t)doff; sr.is_defined = 1;
    int32_t sid = tu_add_sym(env, env.sym_hash, sr);
    if (sid < 0) return false;
    tu_upsert_cdata_item(env, (uint32_t)sid, doff, 8u, 8u, cached_vsec, true);
    return true;
}

// Decodes a string token to `out`, or only counts if that is null. Returns the number of characters.
// The source is read by 8 bytes at a time, because a file can have thousands of long asm statements.
__device__ __forceinline__ uint32_t decode_asm_str(const TokenStreamSoA& ts, uint32_t t, char* out) {
    const char* s = ts.d_src + __ldg(ts.d_off + t);
    const uint32_t l = __ldg(ts.d_len + t), e = l > 0u ? l - 1u : 0u;
    const uint64_t* at = nullptr;
    uint64_t word = 0;
    auto byte = [&](const char* p) {
        const uint64_t* a = (const uint64_t*)((uintptr_t)p & ~(uintptr_t)7u);
        if (a != at) { at = a; word = *a; }
        return (char)(word >> (((uintptr_t)p & 7u) * 8u));
    };
    uint32_t w = 0u;
    for (uint32_t i = (__ldg(ts.d_flags + t) & TF_WIDE) ? 2u : 1u; i < e; w++) {
        char c = byte(s + i++);
        if (c == '\\') {
            const char k = i < e ? byte(s + i) : '\0';
            if (k == 'n') { c = '\n'; i++; }
            else if (k == 't') { c = '\t'; i++; }
            else if (k == '"' || k == '\\') { c = k; i++; }
            else c = (char)decode_escape_char(s, i, e);
        }
        if (out) out[w] = c;
    }
    return w;
}

// Finds out how long the text of a PRE_TOP_ASM is, and whether it can be written later. That is not so if
// try_emit_export_symbol_dev() or try_emit_initcall_dev() could make data of it: they look for `.section ".export_symbol"`
// and `.section ".initcall`. One lane calls this, or all 32 of a worker with the same `it`.
__device__ __forceinline__ void measure_top_asm(const TokenStreamSoA& ts, PreDeclItem& it, uint32_t lane, uint32_t lanes) {
    static constexpr char SECTION[] = ".section", EXPORT[] = "\".export_symbol\"", INITCALL[] = "\".initcall";
    uint32_t len = 0u, state = 0u, at = 0u; // state: 0 before `.section`, 1 in it, 2 behind it, 3 and 4 in one of the names, 5 neither
    bool special = false;
    for (uint32_t t = it.aux0 + lane; t < it.aux1; t += lanes) len += decode_asm_str(ts, t, nullptr);
    for (uint32_t d = 1u; d < lanes; d *= 2u) len += __shfl_sync(0xFFFFFFFFu, len, lane ^ d);
    if (lane) return;
    for (uint32_t t = it.aux0; t < it.aux1 && state != 5u && !special; t++) {
        // These are short tokens at the start, which are decoded again to look at them.
        char text[64];
        if (__ldg(ts.d_len + t) > sizeof(text)) { special = true; continue; } // maybe
        const uint32_t n = decode_asm_str(ts, t, text);
        for (uint32_t i = 0; i < n && state != 5u && !special; i++) {
            const char c = text[i];
            const bool space = c == ' ' || c == '\t' || c == '\n' || c == '\r';
            if (state == 0u) { if (space || c == ';') continue; state = 1u; at = 0u; }
            if (state == 1u) { if (c != SECTION[at++]) state = 5u; else if (!SECTION[at]) state = 2u; continue; }
            if (state == 2u) { if (space) continue; if (c != '"') { state = 5u; continue; } state = 3u; at = 0u; }
            if (at == 2u) state = c == EXPORT[2] ? 3u : 4u; // both start with `".`
            const char* name = state == 3u ? EXPORT : INITCALL;
            if (c != name[at++]) state = 5u;
            else if (!name[at]) special = true;
        }
    }
    it.extra = len;
    if (len > 0u && !special) it.meta |= TOP_ASM_PLAIN;
}

// Handles a top-level `asm [qualifiers] ( TK_STR+ ) ;`. With `whole_warp` all 32 lanes call this and share the work.
static __device__ __noinline__ void exec_top_asm_fast_dev(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t first_str, uint32_t after_last_str, bool whole_warp)
{
    const uint32_t lane = whole_warp ? threadIdx.x & 31u : 0u, lanes = whole_warp ? 32u : 1u;
    // The sum over all lanes, and over those before this one
    auto add_up = [&](uint32_t v, uint32_t& before) {
        uint32_t sum = v;
        before = 0u;
        for (uint32_t d = 1u; d < lanes; d *= 2u) { // blocks of d lanes know their sum; join them in pairs
            const uint32_t other = __shfl_sync(0xFFFFFFFFu, sum, lane ^ d);
            if (lane & d) before += other;
            sum += other;
        }
        return sum;
    };
    if (!env.asm_text || first_str >= after_last_str) return;
    // The text goes behind that of the statements before. With no entry left, it continues the last one.
    char* const out = env.asm_text;
    const uint32_t cap = env.asm_text_cap;
    uint32_t used = 0u, aoff = 0u;
    if (whole_warp) __syncwarp();
    if (lane == 0u) { used = env.asm_text_used; aoff = tu_top_asm_joins(env) ? used - 1u : used; }
    if (whole_warp) { used = __shfl_sync(0xFFFFFFFFu, used, 0); aoff = __shfl_sync(0xFFFFFFFFu, aoff, 0); }
    uint32_t room = 0u, before;
    for (uint32_t t = first_str + lane; t < after_last_str; t += lanes) room += __ldg(ts.d_len + t);
    room = add_up(room, before) + 2u;
    if (used + room > cap) { // counts on, so that the next try has a table that is large enough
        if (lane == 0u) env.asm_text_used = used + room;
        return;
    }
    uint32_t w = 0u;
    for (uint32_t t = first_str + lane; t < after_last_str + lane; t += lanes) {
        const bool mine = t < after_last_str;
        if (lanes == 1u) { w += decode_asm_str(ts, t, out + aoff + w); continue; }
        const uint32_t sum = add_up(mine ? decode_asm_str(ts, t, nullptr) : 0u, before);
        if (mine) decode_asm_str(ts, t, out + aoff + w + before);
        w += sum;
    }
    if (whole_warp) { __threadfence_block(); __syncwarp(); }
    if (lane != 0u) return;
    if (w == 0u) { if (aoff != used) out[aoff] = '\0'; return; }
    out[aoff + w++] = '\n';
    out[aoff + w]   = '\0';

    // Quick first-non-ws check: `.export_symbol` and `.initcall` ALWAYS begin with `.section`!
    const char* buf = out + aoff;
    uint32_t p0 = 0u;
    while (p0 < w && (buf[p0] == ' ' || buf[p0] == '\t' || buf[p0] == '\n' || buf[p0] == '\r' || buf[p0] == ';')) p0++;
    if (p0 + 8u <= w && dev_streq_cstr(buf + p0, 8u, ".section")) {
        if (try_emit_export_symbol_dev(env, ts.d_src, buf, w)) return;
        if (try_emit_initcall_dev(env, ts.d_src, buf, w)) return;
    }
    env.asm_text_used = aoff + w + 1u;
    tu_add_top_asm(env, aoff, w);
}

// Inline fast `[__extension__] typedef <simple_type> [*] IDENT;` executor (lane 0)!
// Can there be an array of this type now? With a struct whose size isn't known yet, only in a file where size_arrays() finds
// out the size of the array later.
__device__ __forceinline__ bool can_be_element(const TuEnv& env, uint32_t tid) {
    const TypeRec& t = env.types[tid];
    return (t.is_complete && t.size != 0u) || (env.any_order && (t.kind == TY_STRUCT || t.kind == TY_UNION || t.kind == TY_ARRAY));
}
// The size of an array type once all structs have theirs.
__device__ inline void size_array(TuEnv& env, uint32_t tid) {
    TypeRec& a = env.types[tid];
    if (a.kind != TY_ARRAY || a.is_vla) return;
    uint32_t n = a.array_len, base = a.base;
    for (int k = 0; k < 16 && base < env.max_types && env.types[base].kind == TY_ARRAY; k++) { n *= env.types[base].array_len; base = env.types[base].base; }
    if (base >= env.max_types || (env.types[base].kind != TY_STRUCT && env.types[base].kind != TY_UNION)) return;
    a.align = env.types[base].align ? env.types[base].align : 1;
    if (a.is_complete) a.size = env.types[base].size * n;
}

__device__ inline bool parse_fast_typedef(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t start_p, uint32_t semi_p, uint32_t& btid, uint32_t& name_tok)
{
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint32_t p = start_p;
    if (p < semi_p && __ldg(kinds + p) == TK_EXTENSION) p++;
    if (p >= semi_p || __ldg(kinds + p) != TK_TYPEDEF) return false;
    p++;
    bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false, h128 = false;
    int lc = 0;
    uint32_t ctid = UINT32_MAX;
    while (p < semi_p) {
        uint8_t pk = __ldg(kinds + p);
        if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_EXTENSION) { p++; continue; }
        if (pk == TK_VOID) { hv = true; p++; continue; }
        if (pk == TK_BOOL) { hb = true; p++; continue; }
        if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
        if (pk == TK_SHORT) { hs = true; p++; continue; }
        if (pk == TK_INT_KW) { hi = true; p++; continue; }
        if (pk == TK_LONG) { lc++; p++; continue; }
        if (pk == TK_INT128) { h128 = true; p++; continue; }
        if (pk == TK_FLOAT_KW || pk == TK_FLOAT32) { hf = true; p++; continue; }
        if (pk == TK_DOUBLE || pk == TK_FLOAT64 || pk == TK_FLOAT32X) { hd = true; p++; continue; }
        if (pk == TK_FLOAT64X) { hd = true; lc = 1; p++; continue; }
        if (pk == TK_SIGNED) { hsg = true; p++; continue; }
        if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
        if (pk == TK_BUILTIN_VA_LIST) { ctid = TID_VA_LIST; p++; continue; }
        if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1u < semi_p && __ldg(kinds + p + 1u) == TK_IDENT) {
            uint8_t k2 = (p + 2u < semi_p) ? __ldg(kinds + p + 2u) : TK_EOF;
            if (k2 != TK_LBRACE && k2 != TK_ATTRIBUTE && ctid == UINT32_MAX) {
                uint64_t th = __ldg(tvals + p + 1u);
                uint32_t to = __ldg(ts.d_off + p + 1u);
                uint32_t tl = __ldg(ts.d_len + p + 1u);
                const uint32_t ttid = tu_tag_type(env, ts.d_src, pk, th, to, ts.d_src + to, tl);
                ctid = ttid;
                p += 2u;
                continue;
            }
            return false;
        }
        if (pk == TK_IDENT) {
            uint64_t ih = __ldg(tvals + p);
            if (ih == decl_fnv1a_cstr("__seg_gs") || ih == decl_fnv1a_cstr("__seg_fs")) return false;
            if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && !h128 && lc == 0) {
                uint32_t td_tid = 0;
                if (tu_lookup_typedef_tid(env, ts.d_src, ih, ts.d_src + __ldg(ts.d_off + p), __ldg(ts.d_len + p), td_tid)) {
                    ctid = td_tid;
                    p++;
                    continue;
                }
            }
            break;
        }
        if (pk == TK_STAR || pk == TK_LPAREN) break;
        return false;
    }
    if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && !h128 && lc == 0) return false;
    btid = (ctid != UINT32_MAX) ? ctid :
                    hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                    hd ? (lc > 0 ? TID_F80 : TID_F64) :
                    h128 ? (hu ? TID_U128 : TID_I128) :
                    hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                    hs ? (hu ? TID_U16 : TID_I16) :
                    (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                    hu ? TID_U32 : TID_I32;
    while (p < semi_p && __ldg(kinds + p) == TK_STAR) {
        btid = tu_make_ptr(env, btid);
        p++;
        while (p < semi_p && (__ldg(kinds + p) == TK_CONST || __ldg(kinds + p) == TK_VOLATILE || __ldg(kinds + p) == TK_RESTRICT)) p++;
    }
    name_tok = UINT32_MAX;
    if (p + 1u < semi_p && __ldg(kinds + p) == TK_LPAREN && __ldg(kinds + p + 1u) != TK_IDENT) {
        uint32_t fp_p = p, fntid = 0u, fnnt = UINT32_MAX;
        if (!try_parse_fast_fnptr_field_dev(ts, env, btid, fp_p, semi_p, false, fntid, fnnt) || fp_p != semi_p) return false;
        btid = fntid;
        name_tok = fnnt;
    } else if (p + 1u < semi_p && ((__ldg(kinds + p) == TK_IDENT && __ldg(kinds + p + 1u) == TK_LPAREN) || (__ldg(kinds + p) == TK_LPAREN && __ldg(kinds + p + 1u) == TK_IDENT))) {
        uint32_t fn_p = p, fntid = 0u, fnnt = UINT32_MAX;
        if (!try_parse_fast_fnptr_field_dev(ts, env, btid, fn_p, semi_p, false, fntid, fnnt, true) || fn_p != semi_p) return false;
        btid = fntid;
        name_tok = fnnt;
    } else if (p < semi_p && __ldg(kinds + p) == TK_IDENT) {
        name_tok = p++;
        uint32_t dims[2], n = 0u;
        for (; p < semi_p && __ldg(kinds + p) == TK_LBRACK; p++) {
            uint32_t e = ++p;
            while (e < semi_p && __ldg(kinds + e) != TK_RBRACK) e++;
            int64_t v = 0;
            if (n == 2u || !try_eval_simple_int_expr_dev(ts, env, p, e, v) || v < 0 || v > 10000000LL) return false;
            dims[n++] = (uint32_t)v;
            p = e;
        }
        if (p != semi_p || (n && !can_be_element(env, btid))) return false;
        while (n) btid = tu_make_array(env, btid, dims[--n], true);
    } else {
        return false;
    }
    return true;
}
static __device__ __noinline__ bool try_exec_fast_typedef_dev(const TokenStreamSoA& ts, TuEnv& env, uint32_t start_p, uint32_t semi_p) {
    uint32_t btid, name_tok;
    if (!parse_fast_typedef(ts, env, start_p, semi_p, btid, name_tok)) return false;
    uint64_t nh = __ldg(ts.d_val + name_tok);
    uint32_t no = __ldg(ts.d_off + name_tok);
    uint32_t nl = __ldg(ts.d_len + name_tok);
    int32_t ex = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
    if (ex < 0) {
        SymRec sr{};
        sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
        sr.type_id = btid; sr.kind = SYM_TYPEDEF; sr.is_defined = 1;
        tu_add_sym(env, env.sym_hash, sr);
    } else {
        env.syms[ex].type_id = btid;
        tu_hot_update_sym(env, nh, nl, ex, SYM_TYPEDEF, btid);
    }
    return true;
}

template <bool ATTRIBUTES>
__device__ inline bool parse_plain_type(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t& p, uint32_t end, uint32_t& tid, uint16_t& flags, uint16_t& align, DeclAttrInfo& attr);

// Inline fast `extern [attrs] <simple_type> [*] [attrs] IDENT [ '[' [expr] ']' ]* [attrs];` executor (lane 0)!
__device__ inline bool parse_fast_extern_var(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t start_p, uint32_t semi_p, uint32_t& btid, uint32_t& name_tok)
{
    static constexpr uint64_t H_WEAK     = decl_fnv1a_cstr("weak");
    static constexpr uint64_t H_PWEAK    = decl_fnv1a_cstr("__weak__");
    static constexpr uint64_t H_ALIAS    = decl_fnv1a_cstr("alias");
    static constexpr uint64_t H_PALIAS   = decl_fnv1a_cstr("__alias__");
    static constexpr uint64_t H_MODE     = decl_fnv1a_cstr("mode");
    static constexpr uint64_t H_PMODE    = decl_fnv1a_cstr("__mode__");
    static constexpr uint64_t H_CLEANUP  = decl_fnv1a_cstr("cleanup");
    static constexpr uint64_t H_PCLEANUP = decl_fnv1a_cstr("__cleanup__");

    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint32_t p = start_p;
    if (p >= semi_p || __ldg(kinds + p) != TK_EXTERN) return false;
    p++;

    auto skip_benign_attrs = [&](uint32_t& pos) -> bool {
        while (pos < semi_p) {
            uint8_t ak = __ldg(kinds + pos);
            if (ak == TK_EXTENSION || ak == TK_NORETURN) { pos++; continue; }
            if (ak == TK_ATTRIBUTE) {
                pos++;
                if (pos >= semi_p || __ldg(kinds + pos) != TK_LPAREN) continue;
                uint32_t as = pos, ae = pos + 1u;
                int pd = 1;
                while (ae < semi_p && pd > 0) {
                    uint8_t ck = __ldg(kinds + ae);
                    if (ck == TK_LPAREN) pd++; else if (ck == TK_RPAREN) pd--;
                    ae++;
                }
                if (pd != 0) return false;
                for (uint32_t i = as; i < ae; i++) {
                    if (__ldg(kinds + i) == TK_IDENT) {
                        uint64_t h = __ldg(tvals + i);
                        if (h == H_WEAK || h == H_PWEAK || h == H_ALIAS || h == H_PALIAS ||
                            h == H_MODE || h == H_PMODE || h == H_CLEANUP || h == H_PCLEANUP ||
                            h == decl_fnv1a_cstr("vector_size") || h == decl_fnv1a_cstr("__vector_size__") ||
                            h == decl_fnv1a_cstr("ms_abi") || h == decl_fnv1a_cstr("__ms_abi__")) return false;
                    }
                }
                pos = ae;
                continue;
            }
            break;
        }
        return true;
    };

    bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
    int lc = 0;
    uint32_t ctid = UINT32_MAX;
    while (p < semi_p) {
        uint8_t pk = __ldg(kinds + p);
        if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_EXTENSION) { p++; continue; }
        if (pk == TK_ATTRIBUTE) { if (!skip_benign_attrs(p)) return false; continue; }
        if (pk == TK_TYPEOF) { // of a type
            uint32_t q = p + 2u, e = q;
            uint16_t fl = 0, al = 0;
            DeclAttrInfo at{};
            for (int depth = 1; e < semi_p; e++) {
                const uint8_t ek = __ldg(kinds + e);
                if (ek == TK_LPAREN) depth++;
                else if (ek == TK_RPAREN && --depth == 0) break;
            }
            if (ctid != UINT32_MAX || e >= semi_p || !parse_plain_type<false>(ts, env, q, e, ctid, fl, al, at) || q != e || al) return false;
            p = e + 1u;
            continue;
        }
        if (pk == TK_VOID) { hv = true; p++; continue; }
        if (pk == TK_BOOL) { hb = true; p++; continue; }
        if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
        if (pk == TK_SHORT) { hs = true; p++; continue; }
        if (pk == TK_INT_KW) { hi = true; p++; continue; }
        if (pk == TK_LONG) { lc++; p++; continue; }
        if (pk == TK_FLOAT_KW || pk == TK_FLOAT32) { hf = true; p++; continue; }
        if (pk == TK_DOUBLE || pk == TK_FLOAT64 || pk == TK_FLOAT32X) { hd = true; p++; continue; }
        if (pk == TK_FLOAT64X) { hd = true; lc = 1; p++; continue; }
        if (pk == TK_SIGNED) { hsg = true; p++; continue; }
        if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
        if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1u < semi_p && __ldg(kinds + p + 1u) == TK_IDENT && ctid == UINT32_MAX) {
            uint64_t th = __ldg(tvals + p + 1u);
            uint32_t to = __ldg(ts.d_off + p + 1u);
            uint32_t tl = __ldg(ts.d_len + p + 1u);
            const uint32_t ttid = tu_tag_type(env, ts.d_src, pk, th, to, ts.d_src + to, tl);
            ctid = ttid;
            p += 2u;
            continue;
        }
        if (pk == TK_IDENT) {
            uint64_t ih = __ldg(tvals + p);
            if (ih == decl_fnv1a_cstr("__seg_gs") || ih == decl_fnv1a_cstr("__seg_fs")) return false;
            if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                uint32_t td_tid = 0;
                if (tu_lookup_typedef_tid(env, ts.d_src, ih, ts.d_src + __ldg(ts.d_off + p), __ldg(ts.d_len + p), td_tid)) {
                    ctid = td_tid;
                    p++;
                    continue;
                }
            }
            break;
        }
        if (pk == TK_STAR) break;
        return false;
    }
    if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) return false;
    btid = (ctid != UINT32_MAX) ? ctid :
                    hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                    hd ? (lc > 0 ? TID_F80 : TID_F64) :
                    hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                    hs ? (hu ? TID_U16 : TID_I16) :
                    (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                    hu ? TID_U32 : TID_I32;
    while (p < semi_p && __ldg(kinds + p) == TK_STAR) {
        btid = tu_make_ptr(env, btid);
        p++;
        while (p < semi_p && (__ldg(kinds + p) == TK_CONST || __ldg(kinds + p) == TK_VOLATILE || __ldg(kinds + p) == TK_RESTRICT)) p++;
    }
    if (!skip_benign_attrs(p)) return false;
    if (p >= semi_p || __ldg(kinds + p) != TK_IDENT) return false; // also `extern __thread`
    name_tok = p++;
    uint32_t dims[2];
    uint8_t  dim_c[2];
    uint32_t ndims = 0u;
    while (p < semi_p && __ldg(kinds + p) == TK_LBRACK) {
        if (ndims >= 2u) return false;
        uint32_t lb = p + 1u, rb = lb;
        int brd = 1;
        while (rb < semi_p && brd > 0) {
            uint8_t bk = __ldg(kinds + rb);
            if (bk == TK_LBRACK) brd++; else if (bk == TK_RBRACK) brd--;
            if (brd > 0) rb++;
        }
        if (brd != 0) return false;
        if (rb == lb) {
            dims[ndims] = 0u; dim_c[ndims] = 0u;
        } else {
            int64_t av = 0;
            if (!try_eval_simple_int_expr_dev(ts, env, lb, rb, av) || av < 0 || av > 10000000LL) return false;
            dims[ndims] = (uint32_t)av; dim_c[ndims] = 1u;
        }
        ndims++;
        p = rb + 1u;
    }
    if (!skip_benign_attrs(p)) return false;
    if (p != semi_p || env.types[btid].kind == TY_FUNC) return false;
    if (ndims > 0u && !can_be_element(env, btid)) return false;
    for (int d = (int)ndims - 1; d >= 0; d--) {
        btid = tu_make_array(env, btid, dims[d], dim_c[d] != 0u);
    }
    return true;
}
// The type and name of a PRE_EXTERN_VAR
__device__ inline bool parse_extern_item(const TokenStreamSoA& ts, TuEnv& env, const PreDeclItem& it, uint32_t& tid, uint32_t& name_tok) {
    if (it.meta & PRE_FN_POINTER) {
        uint32_t p = it.start_pos, returned = 0u;
        uint16_t flags = 0, align = 0;
        DeclAttrInfo attr{};
        return parse_plain_type<false>(ts, env, p, it.end_pos, returned, flags, align, attr) && try_parse_fast_fnptr_field_dev(ts, env, returned, p, it.end_pos, false, tid, name_tok) && p == it.end_pos;
    }
    if (!it.aux0) return parse_fast_extern_var(ts, env, it.start_pos, it.end_pos, tid, name_tok);
    uint32_t p = it.start_pos, end = p; // the common type ends in front of the first name or its `*`
    for (int depth = 0;; end++) {
        const uint8_t k = __ldg(ts.d_kind + end);
        if (k == TK_LPAREN) depth++;
        else if (k == TK_RPAREN) depth--;
        else if (depth == 0 && (k == TK_STAR || k == TK_COMMA)) break;
    }
    uint16_t flags = 0, align = 0;
    DeclAttrInfo attr{};
    if (!parse_plain_type<false>(ts, env, p, end, tid, flags, align, attr) || align) return false;
    for (p = it.aux1; __ldg(ts.d_kind + p) == TK_STAR; p++) tid = tu_make_ptr(env, tid);
    if (p != it.aux0) return false;
    name_tok = p++;
    uint32_t dims[2], n = 0u;
    bool known[2];
    for (; __ldg(ts.d_kind + p) == TK_LBRACK; p++) {
        uint32_t e = ++p;
        while (e < it.end_pos && __ldg(ts.d_kind + e) != TK_RBRACK) e++;
        int64_t v = 0;
        if (n == 2u || (e > p && (!try_eval_simple_int_expr_dev(ts, env, p, e, v) || v < 0 || v > 10000000LL))) return false;
        dims[n] = (uint32_t)v; known[n++] = e > p;
        p = e;
    }
    if (p != it.end_pos || env.types[tid].kind == TY_FUNC || (n && !can_be_element(env, tid))) return false;
    while (n) { n--; tid = tu_make_array(env, tid, dims[n], known[n]); }
    return true;
}
// Not inline, like the next one: the loops that call them are fast only as long as they fit into the instruction cache.
static __device__ __noinline__ bool try_exec_fast_extern_var_dev(const TokenStreamSoA& ts, TuEnv& env, const PreDeclItem& it) {
    uint32_t btid, name_tok;
    if (!parse_extern_item(ts, env, it, btid, name_tok)) return false;
    uint64_t nh = __ldg(ts.d_val + name_tok);
    uint32_t no = __ldg(ts.d_off + name_tok);
    uint32_t nl = __ldg(ts.d_len + name_tok);
    int32_t sid = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
    if (sid < 0) {
        SymRec sr{};
        sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
        sr.type_id = btid; sr.kind = SYM_VAR; sr.linkage = LINK_EXTERN;
        if (__ldg(ts.d_kind + name_tok - 1u) == TK_STAR) sr.marks = SM_PLAIN_POINTER;
        tu_add_sym(env, env.sym_hash, sr);
    } else if (env.types[btid].is_complete) {
        env.syms[sid].type_id = btid;
        tu_hot_update_sym(env, nh, nl, sid, SYM_VAR, btid);
    }
    return true;
}

// `[attributes] TYPE [*]` with a type that is one name, `struct NAME` or made of keywords. Steps over storage classes and
// notes them and the attributes. False if it is anything else. Attributes can contain any expression, so allowing them takes
// a large stack.
template <bool ATTRIBUTES>
__device__ inline bool parse_plain_type(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t& p, uint32_t end, uint32_t& tid, uint16_t& flags, uint16_t& align, DeclAttrInfo& attr)
{
    const uint8_t* kinds = ts.d_kind;
    bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
    int lc = 0;
    tid = UINT32_MAX;
    auto keyword = [&]() { return hv || hb || hc || hs || hi || hf || hd || hsg || hu || lc; };
    for (; p < end; p++) {
        const uint8_t k = __ldg(kinds + p);
        if (k == TK_CONST) { flags |= SF_CONST; continue; }
        if (k == TK_STATIC) { flags |= SF_STATIC; continue; }
        if (k == TK_VOLATILE || k == TK_EXTENSION || k == TK_EXTERN) continue;
        if (k == TK_ATTRIBUTE) {
            if constexpr (!ATTRIBUTES) return false;
            else {
                TokCursor c{&ts, p, end, nullptr};
                skip_gnu_attrs(c, env, flags, align, nullptr, nullptr, &attr);
                p = c.pos - 1u;
                continue;
            }
        }
        if (k == TK_VOID) { hv = true; continue; }
        if (k == TK_BOOL) { hb = true; continue; }
        if (k == TK_CHAR_KW) { hc = true; continue; }
        if (k == TK_SHORT) { hs = true; continue; }
        if (k == TK_INT_KW) { hi = true; continue; }
        if (k == TK_LONG) { lc++; continue; }
        if (k == TK_FLOAT_KW) { hf = true; continue; }
        if (k == TK_DOUBLE) { hd = true; continue; }
        if (k == TK_SIGNED) { hsg = true; continue; }
        if (k == TK_UNSIGNED) { hu = true; continue; }
        if (k == TK_STRUCT || k == TK_UNION || k == TK_ENUM) {
            if (tid != UINT32_MAX || keyword() || p + 1u >= end || __ldg(kinds + p + 1u) != TK_IDENT || (p + 2u < end && __ldg(kinds + p + 2u) == TK_LBRACE)) return false;
            p++;
            const uint64_t h = __ldg(ts.d_val + p);
            const uint32_t o = __ldg(ts.d_off + p), l = __ldg(ts.d_len + p);
            tid = tu_tag_type(env, ts.d_src, k, h, o, ts.d_src + o, l);
            continue;
        }
        if (k == TK_IDENT && tid == UINT32_MAX && !keyword()) {
            const uint64_t h = __ldg(ts.d_val + p);
            if (h == decl_fnv1a_cstr("__seg_gs") || h == decl_fnv1a_cstr("__seg_fs")) return false;
            uint32_t t = 0u;
            if (!tu_lookup_typedef_tid(env, ts.d_src, h, ts.d_src + __ldg(ts.d_off + p), __ldg(ts.d_len + p), t)) return false;
            tid = t;
            continue;
        }
        break;
    }
    if (tid == UINT32_MAX) {
        if (!keyword()) return false;
        tid = hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 : hd ? (lc > 0 ? TID_F80 : TID_F64) :
              hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
              hs ? (hu ? TID_U16 : TID_I16) : (lc >= 1) ? (hu ? TID_U64 : TID_I64) : hu ? TID_U32 : TID_I32;
    } else if (keyword()) return false;
    while (p < end && __ldg(kinds + p) == TK_STAR) {
        tid = tu_make_ptr(env, tid);
        p++;
        while (p < end && (__ldg(kinds + p) == TK_CONST || __ldg(kinds + p) == TK_VOLATILE || __ldg(kinds + p) == TK_RESTRICT)) p++;
    }
    return true;
}

// Is this `[static] TYPE [*] NAME [[]] [attributes] [= value];`, with one name and only attributes that say where the
// variable goes? A `[]` needs strings as its value. Only looks at the tokens.
__device__ inline bool try_match_var(const TokenStreamSoA& ts, uint32_t p, uint32_t end, uint32_t& name_tok, uint32_t& eq, uint32_t& semi_p, uint32_t& brackets) {
    const uint8_t* kinds = ts.d_kind;
    auto kind = [&](uint32_t q) { return q < end ? __ldg(kinds + q) : (uint8_t)TK_EOF; };
    auto attribute = [&]() -> bool { // steps over one
        if (kind(++p) != TK_LPAREN) return false;
        int depth = 0;
        do {
            const uint8_t k = kind(p);
            if (k == TK_LPAREN) depth++;
            else if (k == TK_RPAREN) depth--;
            else if (k == TK_IDENT) {
                const uint64_t h = __ldg(ts.d_val + p);
                if (h != decl_fnv1a_cstr("unused") && h != decl_fnv1a_cstr("__unused__") && h != decl_fnv1a_cstr("used") && h != decl_fnv1a_cstr("__used__") &&
                    h != decl_fnv1a_cstr("section") && h != decl_fnv1a_cstr("__section__") && h != decl_fnv1a_cstr("aligned") && h != decl_fnv1a_cstr("__aligned__")) return false;
            } else if (k != TK_INT && k != TK_STR) return false;
            p++;
        } while (depth > 0);
        return true;
    };
    bool type = false;
    for (;; p++) {
        const uint8_t k = kind(p);
        if (k == TK_STATIC || k == TK_CONST || k == TK_VOLATILE || k == TK_EXTENSION) continue;
        if (k == TK_ATTRIBUTE) { if (!attribute()) return false; p--; continue; }
        if (k == TK_STRUCT || k == TK_UNION || k == TK_ENUM) {
            if (type || kind(p + 1u) != TK_IDENT || kind(p + 2u) == TK_LBRACE) return false;
            type = true; p++;
            continue;
        }
        if (k == TK_VOID || k == TK_BOOL || k == TK_CHAR_KW || k == TK_SHORT || k == TK_INT_KW || k == TK_LONG || k == TK_FLOAT_KW || k == TK_DOUBLE || k == TK_SIGNED || k == TK_UNSIGNED) { type = true; continue; }
        if (k == TK_STAR && type) continue;
        if (k != TK_IDENT) return false;
        if (type) break;
        type = true;
    }
    name_tok = p++;
    brackets = kind(p) == TK_LBRACK && kind(p + 1u) == TK_RBRACK;
    if (brackets) p += 2u;
    while (kind(p) == TK_ATTRIBUTE) if (!attribute()) return false;
    eq = 0u;
    if (kind(p) == TK_ASSIGN) {
        eq = p++;
        if (brackets && kind(p) == TK_LBRACE) {
            const uint32_t close = ts.d_match ? __ldg(ts.d_match + p) : UINT32_MAX;
            if (close >= end || close - p > 16384u || close == p + 1u) return false; // all tokens are looked at to count the elements
            p = close + 1u; brackets = 2u;
        } else if (brackets) {
            if (kind(p) != TK_STR) return false;
            while (kind(p) == TK_STR) p++;
        } else {
            int depth = 0;
            for (uint32_t steps = 0; depth > 0 || kind(p) != TK_SEMI; p++, steps++) {
                const uint8_t k = kind(p);
                if (k == TK_EOF || steps > 256u || (k == TK_COMMA && depth == 0)) return false;
                if (k == TK_LPAREN) depth++;
                else if (k == TK_RPAREN) depth--;
                else if (k == TK_LBRACE) {
                    if (kind(p - 1u) == TK_LPAREN || !ts.d_match) return false; // `({ ... })`
                    p = __ldg(ts.d_match + p);
                    if (p >= end) return false;
                }
            }
            if (p == eq + 1u) return false;
        }
    } else if (brackets) return false;
    semi_p = p;
    return kind(p) == TK_SEMI;
}

// The number of characters in the strings [s, e), counted by all lanes. UINT32_MAX if one has a prefix.
__device__ inline uint32_t warp_string_length(const TokenStreamSoA& ts, uint32_t s, uint32_t e, uint32_t lane) {
    uint32_t n = 0u;
    bool wide = false;
    for (uint32_t t = s + lane; t < e; t += 32u) {
        const char* text = ts.d_src + __ldg(ts.d_off + t);
        const uint32_t len = __ldg(ts.d_len + t), last = len ? len - 1u : 0u;
        if (__ldg(text) != '"') { wide = true; break; }
        for (uint32_t i = 1u; i < last; n++) next_str_char(text, i, last, 1u);
    }
    if (__ballot_sync(0xFFFFFFFFu, wide)) return UINT32_MAX;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d *= 2u) n += __shfl_xor_sync(0xFFFFFFFFu, n, d);
    return n;
}

// How many elements { s ... e } has, e being its `}`, counted by all lanes; `<< 31` if each has braces of its own. UINT32_MAX if one
// says where it goes.
__device__ inline uint32_t warp_count_elements(const TokenStreamSoA& ts, uint32_t s, uint32_t e, uint32_t lane) {
    const uint8_t* kinds = ts.d_kind;
    int depth = 0;
    uint32_t n = 0u;
    bool braces = true;
    for (uint32_t base = s + 1u; base < e; base += 32u) {
        const uint32_t p = base + lane;
        const uint8_t k = p < e ? __ldg(kinds + p) : (uint8_t)TK_EOF;
        const int step = k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE ? 1 : k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE ? -1 : 0;
        int sum = step;
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d *= 2u) { const int up = __shfl_up_sync(0xFFFFFFFFu, sum, d); if (lane >= d) sum += up; }
        const bool first = p < e && depth + sum - step == 0 && (p == s + 1u || __ldg(kinds + p - 1u) == TK_COMMA);
        if (__ballot_sync(0xFFFFFFFFu, first && (k == TK_LBRACK || k == TK_DOT))) return UINT32_MAX;
        if (__ballot_sync(0xFFFFFFFFu, first && k != TK_LBRACE)) braces = false;
        n += (uint32_t)__popc(__ballot_sync(0xFFFFFFFFu, first));
        depth += __shfl_sync(0xFFFFFFFFu, sum, 31);
    }
    return n | (braces ? 1u << 31 : 0u);
}

// A `const` number, whose value other initializers can use: StaticEval::constant_variable()
__device__ __forceinline__ bool is_const_number(const TypeRec& t, uint32_t flags) {
    return (flags & (SF_CONST | SF_VOLATILE | SF_THREAD)) == SF_CONST && (ty_is_int(t) || ty_is_float(t));
}

// Declares the variable of a PRE_VAR and leaves its place and value to others, see INIT_PLACE. len: if the name has a `[]`, the
// characters of its value, or what warp_count_elements() says. False if it is no such variable after all; then nothing has been declared.
// new_sid: the symbol to use, if it is known that nothing else has this name. Then others may declare names at the same time.
static __device__ __noinline__ bool declare_var(
    const TokenStreamSoA& ts, uint32_t tu_id, TuEnv& env, const PreDeclItem& it, uint32_t len,
    DeferredGlobalInit* inits, uint32_t* num_inits, uint32_t max_inits, uint32_t new_sid = UINT32_MAX)
{
    uint16_t flags = 0, align = 0;
    DeclAttrInfo attr{};
    uint32_t p = it.start_pos, tid = 0u;
    const bool has_value = it.aux1 != 0u;
    if (!parse_plain_type<true>(ts, env, p, it.aux0, tid, flags, align, attr)) return false;
    if (p < it.aux0) { // attributes in front of the name
        TokCursor c{&ts, p, it.aux0, nullptr};
        skip_gnu_attrs(c, env, flags, align, nullptr, nullptr, &attr);
        if (c.pos != it.aux0) return false;
    }
    TokCursor c{&ts, it.aux0 + 1u + (it.meta & 3u ? 2u : 0u), has_value ? it.aux1 : it.end_pos, nullptr};
    if (c.pos < c.end) skip_gnu_attrs(c, env, flags, align, nullptr, nullptr, &attr);
    if (c.pos != c.end) return false;
    if (it.meta & 1u) {
        if (len == UINT32_MAX || (env.types[tid].kind != TY_I8 && env.types[tid].kind != TY_U8)) return false;
        tid = tu_make_array(env, tid, len + 1u, true);
    }
    if (it.meta & 2u) {
        const TypeRec& t = env.types[tid];
        if (len == UINT32_MAX || !(t.kind == TY_PTR || t.kind == TY_STRUCT || t.kind == TY_UNION || ty_is_int(t) || ty_is_float(t))) return false;
        if (t.kind != TY_PTR && !(len >> 31) && (t.kind == TY_STRUCT || t.kind == TY_UNION || __ldg(ts.d_kind + it.aux1 + 2u) == TK_STR)) return false; // members without braces, or `{ "abc" }`
        tid = tu_make_array(env, tid, len & 0x7FFFFFFFu, true);
    }
    const uint8_t kind = env.types[tid].kind;
    if (kind == TY_VOID || kind == TY_FUNC || kind == TY_VA_LIST || kind == TY_VECTOR || (kind == TY_ARRAY && (!env.types[tid].is_complete || env.types[tid].is_vla || (!env.types[tid].size && !can_be_element(env, tid))))) return false;

    const uint64_t h = __ldg(ts.d_val + it.aux0);
    const uint32_t o = __ldg(ts.d_off + it.aux0), l = __ldg(ts.d_len + it.aux0);
    const bool alone = new_sid != UINT32_MAX;
    int32_t sid = alone ? -1 : tu_find_sym(env, ts.d_src, env.sym_hash, h, ts.d_src + o, l);
    const bool is_new = sid < 0;
    if (!is_new && (env.syms[sid].kind != SYM_VAR || env.syms[sid].is_tls || env.syms[sid].is_alias || env.syms[sid].section == SEC_REGVAR)) return false;
    const bool again = !is_new && !has_value && env.syms[sid].is_defined; // the other one has the value
    const uint32_t n = again ? 0u : atomicAdd(num_inits, 1u);
    if (n >= max_inits) return false;
    SymRec s{};
    if (is_new) {
        s.name_hash = h; s.name_off = o; s.name_len = l;
        s.type_id = tid; s.kind = SYM_VAR;
        if (__ldg(ts.d_kind + it.aux0 - 1u) == TK_STAR) s.marks = SM_PLAIN_POINTER;
    } else {
        s = env.syms[sid];
        if (env.types[tid].is_complete || kind == TY_STRUCT || kind == TY_UNION) {
            s.type_id = tid;
            tu_hot_update_sym(env, h, l, sid, SYM_VAR, tid);
        }
    }
    s.marks |= sym_marks(flags);
    if (again) { env.syms[sid] = s; return true; }
    const bool named = attr.sec_len > 0, had_item = s.is_defined; // only a definition makes an entry in cdata_items
    s.section = named && !alone ? tu_get_or_add_custom_sec(env, ts.d_src, attr.sec_off, attr.sec_len, false, (flags & SF_CONST) != 0, !has_value, align ? align : 1u) :
                !has_value ? SEC_BSS : s.is_defined && s.section >= SEC_FIRST_CUSTOM ? s.section : SEC_DATA;
    s.linkage    = (flags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
    s.is_defined = 1;
    s.val        = VAR_WITHOUT_PLACE | (int64_t)n;
    if (has_value && is_const_number(env.types[tid], flags)) {
        bool is_volatile = false; // parse_plain_type() leaves that out
        for (uint32_t q = it.start_pos; q < it.aux0; q++) is_volatile = is_volatile || __ldg(ts.d_kind + q) == TK_VOLATILE;
        if (!is_volatile) { s.body_start = it.aux1 + 1u; s.body_end = it.end_pos; }
    }
    if (alone) {
        sid = (int32_t)new_sid;
        if (new_sid < env.max_syms) { env.syms[new_sid] = s; tu_link_sym(env, env.sym_hash, new_sid); }
    } else if (is_new) sid = tu_add_sym(env, env.sym_hash, s);
    else env.syms[sid] = s;
    if (sid < 0 || (uint32_t)sid >= env.max_syms) { inits[n].pad[0] = 255u; return true; } // the table is full, and the file is read again
    inits[n] = {tu_id, (uint32_t)sid, tid, 0u, 0u, align, has_value ? it.aux1 + 1u : 0u, it.end_pos - 1u, s.section, {INIT_PLACE, PLACE_OLD_SECTION, 0}, it.order};
    if (named && alone) {
        inits[n].doff = attr.sec_off; inits[n].sz = attr.sec_len;
        inits[n].pad[1] = PLACE_NEW_SECTION | (flags & SF_CONST ? PLACE_CONST : 0);
    } else inits[n].sz = tu_upsert_cdata_item(env, (uint32_t)sid, UINT32_MAX, 0u, align, s.section, !had_item);
    return true;
}

// Gives the variables of a file that declare_var() has left without a place one. order: their numbers, in the order of the file
__device__ inline void place_vars(const TokenStreamSoA& ts, TuEnv& env, DeferredGlobalInit* inits, const uint32_t* order, uint32_t count) {
    for (uint32_t k = 0u; k < count; k++) {
        const uint32_t n = order[k];
        DeferredGlobalInit& di = inits[n];
        SymRec& s = env.syms[di.sid];
        if (s.val != (VAR_WITHOUT_PLACE | (int64_t)n)) { di.pad[0] = 255u; continue; } // defined again after this
        const TypeRec& t = env.types[di.decl_tid];
        di.al = di.al > t.align ? di.al : t.align ? t.align : 1u;
        const bool has_value = di.lbrace != 0u;
        uint32_t item = di.sz;
        if (di.pad[1] & PLACE_NEW_SECTION) {
            di.vsec = s.section = tu_get_or_add_custom_sec(env, ts.d_src, di.doff, di.sz, false, (di.pad[1] & PLACE_CONST) != 0, !has_value, di.al);
            item = tu_upsert_cdata_item(env, di.sid, UINT32_MAX, 0u, di.al, di.vsec, true);
        }
        di.sz = t.size ? t.size : 8u;
        if (has_value && t.kind == TY_STRUCT) di.sz += struct_flex_extra_bytes(TokCursor{&ts, di.lbrace, di.rbrace + 1u, nullptr}, env, di.decl_tid);
        if (di.vsec >= SEC_FIRST_CUSTOM) {
            CustomSecRec& cs = env.custom_secs[di.vsec - SEC_FIRST_CUSTOM];
            if (di.al > cs.align) cs.align = di.al;
        }
        if (has_value) di.doff = tu_alloc_data(env, di.sz, di.al);
        else di.doff = di.vsec >= SEC_FIRST_CUSTOM ? 0u : di.vsec == SEC_DATA ? tu_alloc_data(env, di.sz, di.al) : di.vsec == SEC_RODATA ? tu_alloc_rodata(env, di.sz, di.al) : tu_alloc_bss(env, di.sz, di.al);
        s.val = (int64_t)di.doff;
        if (item) env.cdata_items[item - 1u] = {di.sid, has_value ? di.doff : UINT32_MAX, di.sz, di.al, 0, (uint8_t)(di.vsec - SEC_FIRST_CUSTOM), {0, 0, 0}};
        di.pad[0] = has_value ? 0u : 255u;
    }
}

// 32-lane hash-prefetching enum emitter (handles BOTH simple literal enums AND expression enums like `1U<<N`, `A|B`, `A+1`!)
static __device__ __noinline__ void exec_fast_enum_warp_dev(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t lb, uint32_t rb, uint32_t tag_tok, bool is_expr, uint32_t lane, bool packed = false)
{
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint32_t enum_tid = TID_I32;
    if (lane == 0 && tag_tok != UINT32_MAX) {
        uint64_t th = __ldg(tvals + tag_tok);
        uint32_t to = __ldg(ts.d_off + tag_tok);
        uint32_t tl = __ldg(ts.d_len + tag_tok);
        if (!tu_lookup_tag_tid(env, ts.d_src, th, ts.d_src + to, tl, enum_tid)) {
            TypeRec tr{};
            tr.kind = TY_ENUM; tr.is_complete = 1; tr.size = 4; tr.align = 4;
            enum_tid = tu_alloc_type(env, tr);
            SymRec sr{};
            sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
            sr.type_id = enum_tid; sr.kind = SYM_TAG; sr.is_defined = 1;
            tu_add_sym(env, env.tag_hash, sr);
        }
    }
    int64_t next_val = 0;
    bool next_u64 = false; // it is above INT64_MAX
    bool has_neg = false;
    int64_t min_val = 0;
    uint64_t max_pos = 0;
    if (!is_expr) {
        uint32_t below = (1u << lane) - 1u;
        for (uint32_t p = lb + 1u; p < rb; p += 32u) {
            uint32_t pos = p + lane;
            bool is_id = (pos < rb) && (__ldg(kinds + pos) == TK_IDENT);
            uint64_t my_h = 0ULL;
            uint32_t my_o = 0u, my_l = 0u;
            bool has_val = false;
            int64_t my_explicit = 0;
            bool my_u64 = false; // above INT64_MAX
            if (is_id) {
                my_h = __ldg(tvals + pos);
                my_o = __ldg(ts.d_off + pos);
                my_l = __ldg(ts.d_len + pos);
                volatile int32_t pf = env.sym_hash[my_h & (TU_SYM_HASH_CAP - 1u)];
                (void)pf;
                if (pos + 1u < rb && __ldg(kinds + pos + 1u) == TK_ASSIGN) {
                    has_val = true;
                    uint8_t vk = __ldg(kinds + pos + 2u);
                    const uint32_t at = pos + (vk == TK_INT || vk == TK_CHAR ? 2u : 3u);
                    if (__ldg(kinds + at) == TK_INT) my_explicit = ConstEval::literal(__ldg(tvals + at), ts.d_flags ? __ldg(ts.d_flags + at) : 0u, vk == TK_MINUS, my_u64);
                    else                             my_explicit = vk == TK_MINUS ? -(int64_t)__ldg(tvals + at) : (int64_t)__ldg(tvals + at);
                }
            }
            uint32_t id_mask = __ballot_sync(0xFFFFFFFFu, is_id);
            uint32_t cnt = __popc(id_mask);
            if (cnt == 0u) continue;
            uint32_t base_sym = __shfl_sync(0xFFFFFFFFu, env.num_syms, 0);
            uint32_t my_rank  = __popc(id_mask & below);
            uint32_t my_sid   = base_sym + my_rank;
            // Compute exact C enum values across this 32-token window via warp shuffles!
            // If NO explicit `= VAL` in this window (most common!), value is simply `next_val + my_rank`!
            uint32_t exp_mask = __ballot_sync(0xFFFFFFFFu, has_val);
            int64_t my_val = 0;
            if (exp_mask == 0u) {
                int64_t nv0 = __shfl_sync(0xFFFFFFFFu, next_val, 0);
                my_val = nv0 + (int64_t)my_rank;
                my_u64 = __shfl_sync(0xFFFFFFFFu, next_u64 ? 1u : 0u, 0) != 0u;
                if (lane == 0) {
                    int64_t last_v = nv0 + (int64_t)(cnt - 1u);
                    if (next_u64) max_pos = (uint64_t)last_v > max_pos ? (uint64_t)last_v : max_pos;
                    else if (nv0 < 0) { has_neg = true; if (nv0 < min_val) min_val = nv0; }
                    if (last_v >= 0 && (uint64_t)last_v > max_pos) max_pos = (uint64_t)last_v;
                    next_val = nv0 + (int64_t)cnt;
                }
            } else {
                // Rare window with explicit `= VAL`: compute per-item values on lane 0, write SymRec in parallel!
                // Store my_val via shfl from lane 0 or compute via small scan:
                int64_t cur_v = __shfl_sync(0xFFFFFFFFu, next_val, 0);
                bool cur_u64 = __shfl_sync(0xFFFFFFFFu, next_u64 ? 1u : 0u, 0) != 0u;
                uint32_t rem = id_mask;
                while (rem != 0u) {
                    int b = __ffs(rem) - 1;
                    rem &= rem - 1u;
                    bool b_exp = ((exp_mask >> b) & 1u) != 0u;
                    int64_t b_ev = __shfl_sync(0xFFFFFFFFu, my_explicit, b);
                    const bool b_u64 = __shfl_sync(0xFFFFFFFFu, my_u64 ? 1u : 0u, b) != 0u;
                    if (b_exp) { cur_v = b_ev; cur_u64 = b_u64; }
                    if ((int)lane == b) { my_val = cur_v; my_u64 = cur_u64; }
                    if (lane == 0) {
                        if (cur_v < 0 && !cur_u64) { has_neg = true; if (cur_v < min_val) min_val = cur_v; }
                        else if ((uint64_t)cur_v > max_pos) max_pos = (uint64_t)cur_v;
                    }
                    cur_v++;
                }
                if (lane == 0) { next_val = cur_v; next_u64 = cur_u64; }
            }
            // ALL active lanes write SymRec fields IN PARALLEL (32x MLP on GDDR6 writes!)
            if (is_id && my_sid < env.max_syms) {
                SymRec& dst = env.syms[my_sid];
                dst.name_hash  = my_h;
                dst.name_off   = my_o;
                dst.name_len   = my_l;
                dst.type_id    = ConstEval::enum_const_tid(my_val, my_u64);
                dst.kind       = SYM_ENUMVAL;
                dst.val        = my_val;
                dst.is_defined = 1;
            }
            __syncwarp();
            if (lane == 0) {
                DeclHotCache* hc = env.hot_cache;
                uint32_t rem = id_mask;
                uint32_t rk = 0u;
                while (rem != 0u) {
                    int b = __ffs(rem) - 1;
                    rem &= rem - 1u;
                    uint32_t sid = base_sym + rk++;
                    if (sid >= env.max_syms) break;
                    uint64_t h = __ldg(tvals + p + (uint32_t)b);
                    uint32_t slot = (uint32_t)(h & (TU_SYM_HASH_CAP - 1u));
                    env.syms[sid].next_hash = env.sym_hash[slot];
                    env.sym_hash[slot] = (int32_t)sid;
                    if (hc) {
                        uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
                        if (hc->sym_h[cs] == h) hc->sym_meta[cs] = 0u;
                    }
                }
                env.num_syms = (base_sym + cnt <= env.max_syms) ? (base_sym + cnt) : env.max_syms;
            }
            __syncwarp();
        }
    } else {
        // Expression enum: 32-lane prefetch all idents in chunks, lane 0 walks enumerators with inline `try_eval_simple_int_expr_dev`!
        for (uint32_t p = lb + 1u; p < rb; p += 32u) {
            uint32_t pos = p + lane;
            if (pos < rb && __ldg(kinds + pos) == TK_IDENT) {
                uint64_t h = __ldg(tvals + pos);
                volatile int32_t pf = env.sym_hash[h & (TU_SYM_HASH_CAP - 1u)];
                (void)pf;
            }
        }
        if (lane == 0) {
            uint32_t p = lb + 1u;
            while (p < rb) {
                if (__ldg(kinds + p) != TK_IDENT) { p++; continue; }
                uint64_t h = __ldg(tvals + p);
                uint32_t o = __ldg(ts.d_off + p);
                uint32_t l = __ldg(ts.d_len + p);
                p++;
                if (p < rb && __ldg(kinds + p) == TK_ASSIGN) {
                    p++;
                    uint32_t es = p, ee = p;
                    int pd = 0;
                    while (ee < rb) {
                        uint8_t ek = __ldg(kinds + ee);
                        if (ek == TK_LPAREN) pd++;
                        else if (ek == TK_RPAREN) { if (pd > 0) pd--; }
                        else if (ek == TK_COMMA && pd == 0) break;
                        ee++;
                    }
                    int64_t v = 0;
                    if (try_eval_simple_int_expr_dev(ts, env, es, ee, v, &next_u64)) {
                        next_val = v;
                    } else {
                        TokCursor ec{&ts, es, ee, nullptr};
                        next_val = parse_const_expr(ec, env, 1, &next_u64);
                    }
                    p = ee;
                }
                if (next_val < 0 && !next_u64) { has_neg = true; if (next_val < min_val) min_val = next_val; }
                else if ((uint64_t)next_val > max_pos) max_pos = (uint64_t)next_val;
                SymRec es{};
                es.name_hash = h; es.name_off = o; es.name_len = l;
                es.type_id = ConstEval::enum_const_tid(next_val, next_u64); es.kind = SYM_ENUMVAL; es.val = next_val; es.is_defined = 1;
                tu_add_sym(env, env.sym_hash, es);
                next_val++;
                if (p < rb && __ldg(kinds + p) == TK_COMMA) p++;
            }
        }
    }
    if (lane == 0 && enum_tid >= TID_FIRST_CUSTOM) set_enum_type(env.types[enum_tid], has_neg, min_val, max_pos, packed);
}

// 32-Lane Multi-Decl Warp Scanner + Inline Batch Flusher (`CMD = 5`)!
// Processes 90% of all Linux/SQLite header declarations (empty `;`, `_Static_assert`, `struct/union/enum TAG;`,
// deferrable `struct/union TAG { ... };`, AND 32-batched `FUNC_PROTO`/`FUNC_DEF`) in ONE low-register call with ZERO ABI spills!
static __device__ __noinline__ void warp_exec_scan_batch(
    const TokenStreamSoA& ts,
    uint32_t tu_id,
    TuEnv& env,
    FuncJob* my_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t& io_n_jobs,
    WarpDeclSmem& ws,
    DeferredFuncDecl* deferred_arr,
    uint32_t* deferred_count,
    uint32_t max_deferred,
    DeferredStructDef* deferred_structs,
    uint32_t* deferred_struct_cnt,
    uint32_t max_deferred_structs,
    uint32_t& io_chunk_base,
    uint32_t& io_chunk_rem,
    uint32_t lane,
    DeferredGlobalInit* deferred_inits,
    uint32_t* deferred_init_cnt,
    uint32_t max_deferred_inits)
{
    static constexpr uint64_t H_USED     = decl_fnv1a_cstr("used");
    static constexpr uint64_t H_PUSED    = decl_fnv1a_cstr("__used__");
    static constexpr uint64_t H_CTOR     = decl_fnv1a_cstr("constructor");
    static constexpr uint64_t H_ERROR    = decl_fnv1a_cstr("error");
    static constexpr uint64_t H_PERROR   = decl_fnv1a_cstr("__error__");
    static constexpr uint64_t H_PCTOR    = decl_fnv1a_cstr("__constructor__");
    static constexpr uint64_t H_DTOR     = decl_fnv1a_cstr("destructor");
    static constexpr uint64_t H_PDTOR    = decl_fnv1a_cstr("__destructor__");
    static constexpr uint64_t H_WEAK     = decl_fnv1a_cstr("weak");
    static constexpr uint64_t H_PWEAK    = decl_fnv1a_cstr("__weak__");
    static constexpr uint64_t H_SECTION  = decl_fnv1a_cstr("section");
    static constexpr uint64_t H_PSECTION = decl_fnv1a_cstr("__section__");
    static constexpr uint64_t H_ALIAS    = decl_fnv1a_cstr("alias");
    static constexpr uint64_t H_PALIAS   = decl_fnv1a_cstr("__alias__");
    static constexpr uint64_t H_MODE     = decl_fnv1a_cstr("mode");
    static constexpr uint64_t H_PMODE    = decl_fnv1a_cstr("__mode__");
    static constexpr uint64_t H_CLEANUP  = decl_fnv1a_cstr("cleanup");
    static constexpr uint64_t H_PCLEANUP = decl_fnv1a_cstr("__cleanup__");

    uint32_t cur_pos = ws.p0;
    uint32_t end_tu  = ws.p1;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint32_t n_decls_done = 0u;
    uint8_t  cached_addr_vsec = 0u;
    if (lane == 0) ws.fb_n = 0u;
    __syncwarp();

    while (cur_pos < end_tu) {
        uint8_t fk = __ldg(kinds + cur_pos);
        if (fk == TK_EOF) break;
        if (fk == TK_SEMI) { cur_pos++; continue; }

        // 1. _Static_assert(...); -> skip without flushing func batch!
        if (fk == TK_STATIC_ASSERT) {
            uint32_t nxt = cur_pos + 1u;
            if (lane == 0) nxt = tu_static_assert(env, ts, tu_id, cur_pos, end_tu, deferred_inits, deferred_init_cnt, max_deferred_inits);
            cur_pos = __shfl_sync(0xFFFFFFFFu, nxt, 0);
            continue;
        }

        // 2. Top-level `asm` or `#pragma pack` breaks to serial; `typedef struct/union [TAG] { ... } [attrs] NAME;` & simple `typedef <type> [*] IDENT;` handled inline!
        if (fk == TK_ASM || fk == TK_HASH) break;
        if (fk == TK_TYPEDEF) {
            uint8_t tf1 = (cur_pos + 1u < end_tu) ? __ldg(kinds + cur_pos + 1u) : TK_EOF;
            if ((tf1 == TK_STRUCT || tf1 == TK_UNION) && deferred_structs && deferred_struct_cnt) {
                uint8_t tf2 = (cur_pos + 2u < end_tu) ? __ldg(kinds + cur_pos + 2u) : TK_EOF;
                uint8_t tf3 = (cur_pos + 3u < end_tu) ? __ldg(kinds + cur_pos + 3u) : TK_EOF;
                bool has_tag = (tf2 == TK_IDENT && tf3 == TK_LBRACE);
                bool is_anon = (tf2 == TK_LBRACE);
                if (has_tag || is_anon) {
                    uint32_t lb = has_tag ? (cur_pos + 3u) : (cur_pos + 2u);
                    uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < end_tu) ? ts.d_match[lb] : UINT32_MAX;
                    if (rb != UINT32_MAX && rb > lb && rb - lb <= 16384u) {
                        uint32_t name_p = 0u;
                        uint16_t sf = 0u, sa = 0u;
                        if (lane == 0) {
                            uint32_t ap = rb + 1u;
                            if (ap < end_tu) {
                                uint8_t ak = __ldg(kinds + ap);
                                if (ak == TK_ATTRIBUTE || ak == TK_ALIGNAS || ak == TK_EXTENSION) {
                                    TokCursor ac{&ts, ap, end_tu, nullptr};
                                    skip_gnu_attrs(ac, env, sf, sa);
                                    ap = ac.pos;
                                }
                            }
                            if (ap + 1u < end_tu && __ldg(kinds + ap) == TK_IDENT && __ldg(kinds + ap + 1u) == TK_SEMI) {
                                name_p = ap;
                            }
                        }
                        name_p = __shfl_sync(0xFFFFFFFFu, name_p, 0);
                        if (name_p != 0u) {
                            bool defer_ok = true;
                            for (uint32_t p = lb + 1u; p < rb; p += 32u) {
                                uint32_t pos = p + lane;
                                if (__ballot_sync(0xFFFFFFFFu, pos < rb && struct_token_order(kinds, pos, rb) != 0u) != 0u) { defer_ok = false; break; }
                            }
                            if (defer_ok) {
                                uint32_t did_def = 0u;
                                if (lane == 0) {
                                    uint32_t tid = 0u;
                                    if (has_tag) {
                                        uint64_t th = __ldg(tvals + cur_pos + 2u);
                                        uint32_t to = __ldg(ts.d_off + cur_pos + 2u);
                                        uint32_t tl = __ldg(ts.d_len + cur_pos + 2u);
                                        if (!tu_lookup_tag_tid(env, ts.d_src, th, ts.d_src + to, tl, tid)) {
                                            TypeRec tr{};
                                            tr.kind = (tf1 == TK_UNION) ? TY_UNION : TY_STRUCT;
                                            tr.is_complete = 0; tr.align = 1; tr.size = 0;
                                            tid = tu_alloc_type(env, tr);
                                            SymRec sr{};
                                            sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
                                            sr.type_id = tid; sr.kind = SYM_TAG; sr.is_defined = 0;
                                            tu_add_sym(env, env.tag_hash, sr);
                                        }
                                    } else {
                                        TypeRec tr{};
                                        tr.kind = (tf1 == TK_UNION) ? TY_UNION : TY_STRUCT;
                                        tr.is_complete = 0; tr.align = 1; tr.size = 0;
                                        tid = tu_alloc_type(env, tr);
                                    }
                                    if (!env.types[tid].is_complete && env.types[tid].base == 0) {
                                        uint32_t ds_idx = atomicAdd(deferred_struct_cnt, 1u);
                                        if (ds_idx < max_deferred_structs) {
                                            deferred_structs[ds_idx] = {
                                                tu_id, tid, lb, rb, sf, sa,
                                                (tf1 == TK_UNION) ? (uint8_t)1 : (uint8_t)0, 0, 0, env.pack_align
                                            };
                                            env.types[tid].base = ds_idx + 1u;
                                            uint64_t nh = __ldg(tvals + name_p);
                                            uint32_t no = __ldg(ts.d_off + name_p);
                                            uint32_t nl = __ldg(ts.d_len + name_p);
                                            int32_t ex = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                                            if (ex < 0) {
                                                SymRec sr{};
                                                sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                                sr.type_id = tid; sr.kind = SYM_TYPEDEF; sr.is_defined = 1;
                                                tu_add_sym(env, env.sym_hash, sr);
                                            } else {
                                                env.syms[ex].type_id = tid;
                                                tu_hot_update_sym(env, nh, nl, ex, SYM_TYPEDEF, tid);
                                            }
                                            did_def = 1u;
                                        }
                                    }
                                }
                                if (__shfl_sync(0xFFFFFFFFu, did_def, 0)) {
                                    cur_pos = name_p + 2u;
                                    n_decls_done++;
                                    continue;
                                }
                            }
                        }
                    }
                    break;
                }
            }
            uint32_t td_next = 0u;
            if (lane == 0) {
                uint32_t sp = cur_pos + 1u;
                uint32_t plim = (cur_pos + 20u < end_tu) ? (cur_pos + 20u) : end_tu;
                while (sp < plim && __ldg(kinds + sp) != TK_SEMI) sp++;
                if (sp < plim && try_exec_fast_typedef_dev(ts, env, cur_pos, sp)) td_next = sp + 1u;
            }
            td_next = __shfl_sync(0xFFFFFFFFu, td_next, 0);
            if (td_next != 0u) {
                cur_pos = td_next;
                n_decls_done++;
                continue;
            }
            break;
        }

        uint8_t fk1 = (cur_pos + 1u < end_tu) ? __ldg(kinds + cur_pos + 1u) : TK_EOF;
        uint8_t fk2 = (cur_pos + 2u < end_tu) ? __ldg(kinds + cur_pos + 2u) : TK_EOF;

        // 2b. Fast inline `__ADDRESSABLE(sym)` (`static void * __used __section(".discard.addressable") NAME = (void*)(uintptr_t)&TARGET;`)
        if (fk == TK_STATIC && fk1 == TK_VOID && fk2 == TK_STAR) {
            uint32_t nt = 0u, tt = 0u, st = 0u, after_s = 0u;
            uint32_t matched = 0u;
            if (lane == 0 && try_match_addressable_ro(ts, cur_pos, end_tu, nt, tt, st, after_s)) {
                matched = 1u;
            }
            if (__shfl_sync(0xFFFFFFFFu, matched, 0)) {
                if (ws.fb_n > 0u) {
                    warp_flush_func_batch_inline(ts, tu_id, env, my_jobs, max_jobs_per_tu, io_n_jobs, ws,
                                                 deferred_arr, deferred_count, max_deferred,
                                                 io_chunk_base, io_chunk_rem, lane);
                    __syncwarp();
                }
                uint32_t ok_a = 0u;
                if (lane == 0 && try_exec_addressable_dev(ts, env, nt, tt, st, cached_addr_vsec)) ok_a = after_s;
                ok_a = __shfl_sync(0xFFFFFFFFu, ok_a, 0);
                if (ok_a != 0u) {
                    cur_pos = ok_a;
                    n_decls_done++;
                    continue;
                }
                break;
            }
        }

        // 3. 3-token forward tag decl: `struct/union/enum IDENT;` -> O(1) inline without flushing func batch!
        if ((fk == TK_STRUCT || fk == TK_UNION || fk == TK_ENUM) && fk1 == TK_IDENT && fk2 == TK_SEMI) {
            if (lane == 0) {
                uint64_t h = __ldg(tvals + cur_pos + 1u);
                uint32_t o = __ldg(ts.d_off + cur_pos + 1u);
                uint32_t l = __ldg(ts.d_len + cur_pos + 1u);
                uint32_t tid = 0;
                if (!tu_lookup_tag_tid(env, ts.d_src, h, ts.d_src + o, l, tid)) {
                    TypeRec tr{};
                    tr.kind = (fk == TK_ENUM) ? TY_ENUM : ((fk == TK_UNION) ? TY_UNION : TY_STRUCT);
                    tr.is_complete = (fk == TK_ENUM) ? 1 : 0;
                    tr.align = (fk == TK_ENUM) ? 4 : 1;
                    tr.size  = (fk == TK_ENUM) ? 4 : 0;
                    tid = tu_alloc_type(env, tr);
                    SymRec sr{};
                    sr.name_hash = h; sr.name_off = o; sr.name_len = l;
                    sr.type_id = tid; sr.kind = SYM_TAG; sr.is_defined = (fk == TK_ENUM) ? 1 : 0;
                    tu_add_sym(env, env.tag_hash, sr);
                }
            }
            cur_pos += 3u;
            n_decls_done++;
            continue;
        }

        // 4. Top-level `struct/union IDENT { ... } [attrs];` -> 32-lane parallel deferral eligibility scan (NO func-batch flush!)
        if ((fk == TK_STRUCT || fk == TK_UNION) && fk1 == TK_IDENT && fk2 == TK_LBRACE) {
            uint32_t lb = cur_pos + 2u;
            uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < end_tu) ? ts.d_match[lb] : UINT32_MAX;
            if (rb == UINT32_MAX || rb <= lb || rb - lb > 16384u || !deferred_structs || !deferred_struct_cnt) break;
            uint32_t after_semi = 0u;
            uint16_t sf = 0u, sa = 0u;
            if (lane == 0) {
                uint32_t ap = rb + 1u;
                if (ap < end_tu) {
                    uint8_t ak = __ldg(kinds + ap);
                    if (ak == TK_ATTRIBUTE || ak == TK_ALIGNAS || ak == TK_EXTENSION) {
                        TokCursor ac{&ts, ap, end_tu, nullptr};
                        skip_gnu_attrs(ac, env, sf, sa);
                        ap = ac.pos;
                    }
                }
                if (ap < end_tu && __ldg(kinds + ap) == TK_SEMI) after_semi = ap + 1u;
            }
            after_semi = __shfl_sync(0xFFFFFFFFu, after_semi, 0);
            if (after_semi == 0u) break;
            // ALL 32 LANES check `[lb + 1, rb)` in parallel!
            bool defer_ok = true;
            for (uint32_t p = lb + 1u; p < rb; p += 32u) {
                uint32_t pos = p + lane;
                if (__ballot_sync(0xFFFFFFFFu, pos < rb && struct_token_order(kinds, pos, rb) != 0u) != 0u) { defer_ok = false; break; }
            }
            if (!defer_ok) break;
            uint32_t did_def = 0u;
            if (lane == 0) {
                uint64_t h = __ldg(tvals + cur_pos + 1u);
                uint32_t o = __ldg(ts.d_off + cur_pos + 1u);
                uint32_t l = __ldg(ts.d_len + cur_pos + 1u);
                uint32_t tid = 0;
                if (!tu_lookup_tag_tid(env, ts.d_src, h, ts.d_src + o, l, tid)) {
                    TypeRec tr{};
                    tr.kind = (fk == TK_UNION) ? TY_UNION : TY_STRUCT;
                    tr.is_complete = 0; tr.align = 1; tr.size = 0;
                    tid = tu_alloc_type(env, tr);
                    SymRec sr{};
                    sr.name_hash = h; sr.name_off = o; sr.name_len = l;
                    sr.type_id = tid; sr.kind = SYM_TAG; sr.is_defined = 0;
                    tu_add_sym(env, env.tag_hash, sr);
                }
                if (!env.types[tid].is_complete && env.types[tid].base == 0) {
                    uint32_t ds_idx = atomicAdd(deferred_struct_cnt, 1u);
                    if (ds_idx < max_deferred_structs) {
                        deferred_structs[ds_idx] = {
                            tu_id, tid, lb, rb, sf, sa,
                            (fk == TK_UNION) ? (uint8_t)1 : (uint8_t)0, 0, 0, env.pack_align
                        };
                        env.types[tid].base = ds_idx + 1u;
                        did_def = 1u;
                    }
                }
            }
            if (!__shfl_sync(0xFFFFFFFFu, did_def, 0)) break;
            cur_pos = after_semi;
            n_decls_done++;
            continue;
        }

        // 4b. Top-level `enum [IDENT] { ... };` (both literal AND simple expr enums like `1U<<N`, `A|B`) with 32-lane prefetch!
        if (fk == TK_ENUM && (fk1 == TK_LBRACE || (fk1 == TK_IDENT && fk2 == TK_LBRACE))) {
            uint32_t lb = (fk1 == TK_LBRACE) ? (cur_pos + 1u) : (cur_pos + 2u);
            uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < end_tu) ? ts.d_match[lb] : UINT32_MAX;
            if (rb == UINT32_MAX || rb + 1u >= end_tu || __ldg(kinds + rb + 1u) != TK_SEMI) break;
            bool simp = true;
            bool expr_ok = true;
            for (uint32_t p = lb + 1u; p < rb; p += 32u) {
                uint32_t pos = p + lane;
                bool in_r = (pos < rb);
                bool bad_s = false, bad_e = false;
                if (in_r) {
                    uint8_t k0 = __ldg(kinds + pos);
                    uint8_t kp = (pos > lb + 1u) ? __ldg(kinds + pos - 1u) : TK_LBRACE;
                    uint8_t kn = (pos + 1u < rb) ? __ldg(kinds + pos + 1u) : TK_RBRACE;
                    if (k0 == TK_IDENT) {
                        if (!((kp == TK_LBRACE || kp == TK_COMMA) && (kn == TK_COMMA || kn == TK_RBRACE || kn == TK_ASSIGN))) bad_s = true;
                    } else if (k0 == TK_ASSIGN) {
                        if (!(kp == TK_IDENT && (kn == TK_INT || kn == TK_CHAR || kn == TK_MINUS || kn == TK_PLUS))) bad_s = true;
                    } else if (k0 == TK_MINUS || k0 == TK_PLUS) {
                        if (!(kp == TK_ASSIGN && (kn == TK_INT || kn == TK_CHAR))) bad_s = true;
                    } else if (k0 == TK_INT || k0 == TK_CHAR) {
                        if (!((kp == TK_ASSIGN || kp == TK_MINUS || kp == TK_PLUS) && (kn == TK_COMMA || kn == TK_RBRACE))) bad_s = true;
                    } else if (k0 == TK_COMMA) {
                        if (!(kp == TK_IDENT || kp == TK_INT || kp == TK_CHAR)) bad_s = true;
                    } else {
                        bad_s = true;
                        if (!(k0 == TK_LPAREN || k0 == TK_RPAREN || k0 == TK_TILDE || k0 == TK_BANG ||
                              k0 == TK_STAR || k0 == TK_SLASH || k0 == TK_PERCENT ||
                              k0 == TK_SHL || k0 == TK_SHR || k0 == TK_AMP || k0 == TK_CARET || k0 == TK_PIPE)) {
                            bad_e = true;
                        }
                    }
                }
                if (__ballot_sync(0xFFFFFFFFu, bad_s) != 0u) simp = false;
                if (__ballot_sync(0xFFFFFFFFu, bad_e) != 0u) { expr_ok = false; break; }
            }
            if (!expr_ok) break;
            exec_fast_enum_warp_dev(ts, env, lb, rb, (fk1 == TK_IDENT) ? (cur_pos + 1u) : UINT32_MAX, !simp, lane);
            cur_pos = rb + 2u;
            n_decls_done++;
            continue;
        }

        // Skip anonymous struct/union defs -> break to serial!
        if ((fk == TK_STRUCT || fk == TK_UNION) && fk1 == TK_LBRACE) {
            break;
        }

        // 4c. Simple `extern <type> [*] IDENT [ '[' [expr] ']' ];` variable/array decl inline (NO func-batch flush!)
        if (fk == TK_EXTERN) {
            uint32_t pos = cur_pos + 1u + lane;
            bool in24 = (lane < 24u) && (pos < end_tu);
            uint8_t k0 = in24 ? __ldg(kinds + pos) : TK_EOF;
            uint32_t smask = __ballot_sync(0xFFFFFFFFu, in24 && k0 == TK_SEMI);
            if (smask != 0u) {
                uint32_t slane = (uint32_t)(__ffs(smask) - 1);
                bool bad = in24 && (lane < slane) &&
                           (k0 == TK_LPAREN || k0 == TK_RPAREN ||
                            k0 == TK_ASSIGN || k0 == TK_COMMA || k0 == TK_LBRACE || k0 == TK_RBRACE ||
                            k0 == TK_ASM || k0 == TK_ATTRIBUTE || k0 == TK_ALIGNAS || k0 == TK_TYPEOF);
                if (__ballot_sync(0xFFFFFFFFu, bad) == 0u) {
                    uint32_t ext_next = 0u;
                    if (lane == 0) {
                        uint32_t semi_p = cur_pos + 1u + slane;
                        if (try_exec_fast_extern_var_dev(ts, env, {cur_pos, semi_p, 0u, 0u, 0u, 0u})) ext_next = semi_p + 1u;
                    }
                    ext_next = __shfl_sync(0xFFFFFFFFu, ext_next, 0);
                    if (ext_next != 0u) {
                        cur_pos = ext_next;
                        n_decls_done++;
                        continue;
                    }
                }
            }
        }

        // 5. 32-lane Function Prototype / Definition Scanner (exact scan_defer!)
        uint32_t lim       = (cur_pos + 512u < end_tu) ? (cur_pos + 512u) : end_tu;
        int      cur_pd      = 0;
        uint32_t fn_name_tok = UINT32_MAX;
        uint32_t fn_lparen   = UINT32_MAX;
        uint32_t fn_rparen   = UINT32_MAX;
        uint16_t qflags      = 0;
        bool     saw_attr    = false;
        bool     saw_section = false;
        bool     has_type_bn = false;
        bool     early_ident = false; // see below
        bool     ok          = true;
        uint8_t  end_kind    = 0;
        uint32_t end_tok     = 0;

        uint8_t prev_k31 = TK_EOF;
        for (uint32_t p = cur_pos; p < lim; p += 32u) {
            uint32_t pos = p + lane;
            bool in_r = (pos < lim);
            uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
            uint8_t kp = (uint8_t)__shfl_up_sync(0xFFFFFFFFu, (uint32_t)k0, 1);
            if (lane == 0) kp = prev_k31;
            uint8_t kn = (uint8_t)__shfl_down_sync(0xFFFFFFFFu, (uint32_t)k0, 1);
            if (lane == 31) kn = (pos + 1u < end_tu) ? __ldg(kinds + pos + 1u) : TK_EOF;
            prev_k31 = (uint8_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)k0, 31);

            int delta = in_r ? ((k0 == TK_LPAREN) ? 1 : ((k0 == TK_RPAREN) ? -1 : 0)) : 0;
            int pfx = delta;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
                if ((int)lane >= off) pfx += v;
            }
            int pd_after  = cur_pd + pfx;
            int pd_before = pd_after - delta;

            uint32_t end_mask = __ballot_sync(0xFFFFFFFFu, in_r && pd_before == 0 && (k0 == TK_SEMI || k0 == TK_LBRACE));
            uint32_t stop_lane = (end_mask != 0u) ? (uint32_t)(__ffs(end_mask) - 1) : 32u;
            bool active = in_r && (lane < stop_lane);

            bool reject = false;
            if (active) {
                if (pd_before < 0) reject = true;
                else if (pd_before == 0) {
                    if (k0 == TK_TYPEDEF || k0 == TK_ASSIGN || k0 == TK_COMMA ||
                        k0 == TK_LBRACK || k0 == TK_ASM || k0 == TK_STATIC_ASSERT) {
                        reject = true;
                    } else if (k0 == TK_LPAREN) {
                        if (kp == TK_IDENT) {
                            if (kn == TK_STAR) reject = true;
                        } else if (kp != TK_ATTRIBUTE && kp != TK_TYPEOF && kp != TK_ALIGNAS) {
                            reject = true;
                        }
                    }
                } else {
                    if (k0 == TK_LBRACE || k0 == TK_RBRACE) reject = true;
                    else if (pd_before >= 2 && k0 == TK_IDENT) {
                        uint64_t ah = __ldg(tvals + pos);
                        if (ah == H_ALIAS || ah == H_PALIAS ||
                            ah == H_MODE || ah == H_PMODE || ah == H_CLEANUP || ah == H_PCLEANUP ||
                                ah == H_CTOR || ah == H_PCTOR || ah == H_DTOR || ah == H_PDTOR ||
                                ah == decl_fnv1a_cstr("ms_abi") || ah == decl_fnv1a_cstr("__ms_abi__") ||
                                ah == decl_fnv1a_cstr("vector_size") || ah == decl_fnv1a_cstr("__vector_size__")) {
                            reject = true;
                        }
                    }
                }
            }
            if (__ballot_sync(0xFFFFFFFFu, reject) != 0u) { ok = false; break; }
            if (__ballot_sync(0xFFFFFFFFu, active && pd_before >= 2 && k0 == TK_IDENT &&
                              (__ldg(tvals + pos) == H_SECTION || __ldg(tvals + pos) == H_PSECTION)) != 0u) {
                saw_section = true;
            }

            uint32_t flp_mask = __ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_LPAREN && kp == TK_IDENT);
            if (flp_mask != 0u) {
                if (fn_lparen != UINT32_MAX || __popc(flp_mask) > 1) { ok = false; break; }
                uint32_t b = (uint32_t)(__ffs(flp_mask) - 1);
                fn_lparen   = p + b;
                fn_name_tok = fn_lparen - 1u;
            }
            if (!has_type_bn) {
                bool is_t = active && pd_before == 0 && (fn_name_tok == UINT32_MAX || pos < fn_name_tok) &&
                            (k0 == TK_STAR || k0 == TK_VOID || k0 == TK_BOOL || k0 == TK_CHAR_KW ||
                             k0 == TK_SHORT || k0 == TK_INT_KW || k0 == TK_LONG || k0 == TK_FLOAT_KW ||
                             k0 == TK_DOUBLE || k0 == TK_FLOAT32 || k0 == TK_FLOAT64 || k0 == TK_FLOAT32X ||
                             k0 == TK_FLOAT64X || k0 == TK_SIGNED || k0 == TK_UNSIGNED || k0 == TK_STRUCT ||
                             k0 == TK_UNION || k0 == TK_ENUM || k0 == TK_TYPEOF || k0 == TK_INT128 ||
                             k0 == TK_BUILTIN_VA_LIST || (k0 == TK_IDENT && fn_name_tok != UINT32_MAX && pos < fn_name_tok));
                if (__ballot_sync(0xFFFFFFFFu, is_t) != 0u) has_type_bn = true;
                // Long attributes can put the name of the type into an earlier round than the name of the function
                if (fn_name_tok != UINT32_MAX) has_type_bn |= early_ident;
                else if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_IDENT && kn != TK_LPAREN) != 0u) early_ident = true;
            }
            if (fn_lparen != UINT32_MAX && fn_rparen == UINT32_MAX) {
                uint32_t frp_mask = __ballot_sync(0xFFFFFFFFu, active && pos > fn_lparen && pd_after == 0 && k0 == TK_RPAREN);
                if (frp_mask != 0u) {
                    fn_rparen = p + (uint32_t)(__ffs(frp_mask) - 1);
                }
            }
            if (fn_rparen != UINT32_MAX) {
                bool bad_after = active && pos > fn_rparen && pd_before == 0 &&
                                 k0 != TK_ATTRIBUTE && k0 != TK_EXTENSION && k0 != TK_NORETURN &&
                                 k0 != TK_INLINE && k0 != TK_LPAREN;
                if (__ballot_sync(0xFFFFFFFFu, bad_after) != 0u) { ok = false; break; }
            }

            if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 &&
                              (k0 == TK_STATIC || k0 == TK_EXTERN || k0 == TK_INLINE || k0 == TK_ATTRIBUTE)) != 0u) {
                if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_STATIC) != 0u) qflags |= SF_STATIC;
                if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_EXTERN) != 0u) qflags |= SF_EXTERN;
                if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_INLINE) != 0u) qflags |= SF_INLINE;
                if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_ATTRIBUTE) != 0u) saw_attr = true;
            }
            if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_NORETURN) != 0u) qflags |= SF_NORETURN;
            if (saw_attr) {
                uint64_t ah = (active && pd_before >= 2 && k0 == TK_IDENT) ? __ldg(tvals + pos) : 0ULL;
                if (__ballot_sync(0xFFFFFFFFu, ah == H_USED || ah == H_PUSED) != 0u)
                    qflags |= SF_USED;
                if (__ballot_sync(0xFFFFFFFFu, ah == H_WEAK || ah == H_PWEAK) != 0u)
                    qflags |= SF_WEAK;
                if (__ballot_sync(0xFFFFFFFFu, ah == H_ERROR || ah == H_PERROR) != 0u)
                    qflags |= SF_ERROR;
                // Not in the parentheses of the parameters, where it is about a pointer to a function
                if (__ballot_sync(0xFFFFFFFFu, pd_before == 2 && (ah == decl_fnv1a_cstr("noreturn") || ah == decl_fnv1a_cstr("__noreturn__"))) != 0u)
                    qflags |= SF_NORETURN;
            }

            if (end_mask != 0u) {
                end_tok = p + stop_lane;
                uint8_t ek = __ldg(kinds + end_tok);
                end_kind = (ek == TK_SEMI) ? 1 : 2;
                break;
            }
            cur_pd = __shfl_sync(0xFFFFFFFFu, pd_after, 31);
        }

        if (!(ok && has_type_bn && end_kind != 0 && fn_name_tok != UINT32_MAX && fn_rparen != UINT32_MAX &&
              !(end_kind == 2 && saw_section))) {
            break;
        }

        uint32_t body_e = UINT32_MAX;
        uint32_t next_p = cur_pos;
        if (end_kind == 1) {
            next_p = end_tok + 1u;
        } else {
            body_e = (ts.d_match && ts.d_match[end_tok] != UINT32_MAX && ts.d_match[end_tok] < end_tu)
                     ? ts.d_match[end_tok] : end_tok;
            if (body_e <= end_tok) break;
            next_p = body_e + 1u;
        }

        uint32_t do_flush = 0u;
        if (lane == 0) {
            uint32_t idx = ws.fb_n++;
            ws.fb_start[idx]  = cur_pos;
            ws.fb_end[idx]    = end_tok;
            ws.fb_ntok[idx]   = fn_name_tok;
            ws.fb_body_e[idx] = body_e;
            ws.fb_meta[idx]   = ((uint32_t)end_kind << 16) | (uint32_t)qflags;
            if (ws.fb_n == 32u) do_flush = 1u;
        }
        cur_pos = next_p;
        n_decls_done++;
        if (__shfl_sync(0xFFFFFFFFu, do_flush, 0) != 0u) {
            warp_flush_func_batch_inline(ts, tu_id, env, my_jobs, max_jobs_per_tu, io_n_jobs, ws,
                                         deferred_arr, deferred_count, max_deferred,
                                         io_chunk_base, io_chunk_rem, lane);
            __syncwarp();
        }
    }

    // Flush any remaining batched deferred functions before returning to serial Phase 3A!
    __syncwarp();
    if (ws.fb_n > 0u) {
        warp_flush_func_batch_inline(ts, tu_id, env, my_jobs, max_jobs_per_tu, io_n_jobs, ws,
                                     deferred_arr, deferred_count, max_deferred,
                                     io_chunk_base, io_chunk_rem, lane);
        __syncwarp();
    }
    if (lane == 0) {
        ws.out_ok     = 1u;
        ws.out_count  = cur_pos;
        ws.out_extra0 = n_decls_done;
    }
}

// Phase 3B-Struct Tier 1 FAST PATH (Ultra-Lean, Zero-Divergence, no stack)
// Captures ~70% of all C structs (<=8 simple fields, comma multi-decls, literal bitfields, 1D/2D tiny-expr arrays)
// in ~1.2ms/wave with ZERO warp divergence; misses compact to Tier 2 (`run_deferred_struct_parse_fast2_dev`)!
__device__ inline bool run_deferred_struct_parse_fast_dev(
    const TokenStreamSoA& ts,
    DeferredStructDef& def,
    TuEnv& env,
    FieldRec* fbuf,
    uint32_t fcap)
{
    if (def.done || def.parsed) return true;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const char*     src   = ts.d_src;
    uint32_t p     = def.lbrace + 1u;
    uint32_t end_p = def.rbrace;
    uint32_t nf    = 0u;
    bool can_layout = true;

    while (p < end_p) {
        uint8_t fk = __ldg(kinds + p);
        if (fk == TK_SEMI) { p++; continue; }
        if (fk == TK_RBRACE) break;
        if (nf >= fcap) return false;

        bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
        int lc = 0;
        uint32_t ctid = UINT32_MAX;
        while (p < end_p) {
            uint8_t pk = __ldg(kinds + p);
            if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_EXTENSION) { p++; continue; }
            if (pk == TK_VOID) { hv = true; p++; continue; }
            if (pk == TK_BOOL) { hb = true; p++; continue; }
            if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
            if (pk == TK_SHORT) { hs = true; p++; continue; }
            if (pk == TK_INT_KW) { hi = true; p++; continue; }
            if (pk == TK_LONG) { lc++; p++; continue; }
            if (pk == TK_FLOAT_KW) { hf = true; p++; continue; }
            if (pk == TK_DOUBLE) { hd = true; p++; continue; }
            if (pk == TK_SIGNED) { hsg = true; p++; continue; }
            if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
            if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1u < end_p && __ldg(kinds + p + 1u) == TK_IDENT) {
                uint8_t k2 = (p + 2u < end_p) ? __ldg(kinds + p + 2u) : TK_EOF;
                if (k2 == TK_LBRACE || k2 == TK_ATTRIBUTE || ctid != UINT32_MAX) return false;
                uint64_t th = __ldg(tvals + p + 1u);
                uint32_t to = __ldg(ts.d_off + p + 1u);
                uint32_t tl = __ldg(ts.d_len + p + 1u);
                uint32_t ttid = 0;
                if (!tu_lookup_tag_tid(env, src, th, src + to, tl, ttid)) return false;
                ctid = ttid;
                p += 2u;
                continue;
            }
            if (pk == TK_IDENT) {
                uint64_t ih = __ldg(tvals + p);
                if (ih == decl_fnv1a_cstr("__seg_gs") || ih == decl_fnv1a_cstr("__seg_fs")) return false;
                if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                    uint32_t td_tid = 0;
                    if (tu_lookup_typedef_tid(env, src, ih, src + __ldg(ts.d_off + p), __ldg(ts.d_len + p), td_tid)) {
                        ctid = td_tid;
                        p++;
                        continue;
                    }
                }
                break;
            }
            if (pk == TK_STAR || pk == TK_COLON) break;
            return false;
        }
        if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) return false;
        uint32_t btid = (ctid != UINT32_MAX) ? ctid :
                        hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                        hd ? (lc > 0 ? TID_F80 : TID_F64) :
                        hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                        hs ? (hu ? TID_U16 : TID_I16) :
                        (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                        hu ? TID_U32 : TID_I32;

        while (true) {
            if (nf >= fcap) return false;
            uint32_t qtid = btid;
            bool is_ptr = false;
            while (p < end_p && __ldg(kinds + p) == TK_STAR) {
                qtid = tu_make_ptr(env, qtid);
                is_ptr = true;
                p++;
                while (p < end_p) {
                    uint8_t qk = __ldg(kinds + p);
                    if (qk == TK_CONST || qk == TK_VOLATILE || qk == TK_RESTRICT) p++;
                    else break;
                }
            }
            uint32_t nt = UINT32_MAX;
            if (p < end_p && __ldg(kinds + p) == TK_IDENT) nt = p++;
            uint8_t nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
            uint32_t ftid = qtid;
            uint8_t bw_enc = 0;
            if (nk == TK_COLON) {
                if (p + 2u >= end_p || __ldg(kinds + p + 1u) != TK_INT) return false;
                uint64_t bw = __ldg(tvals + p + 1u);
                if (bw > 64ULL) return false;
                bw_enc = (bw == 0ULL) ? 255u : (uint8_t)bw;
                can_layout = false;
                p += 2u;
                nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
            } else if (nt == UINT32_MAX) {
                return false;
            } else if (nk == TK_LBRACK) {
                if (p + 1u < end_p && __ldg(kinds + p + 1u) == TK_RBRACK) {
                    ftid = tu_make_array(env, qtid, 0u, false);
                    p += 2u;
                } else if (p + 2u < end_p && __ldg(kinds + p + 1u) == TK_INT && __ldg(kinds + p + 2u) == TK_RBRACK) {
                    uint32_t alen = (uint32_t)__ldg(tvals + p + 1u);
                    ftid = tu_make_array(env, qtid, alen, true);
                    p += 3u;
                } else if (p + 2u < end_p && __ldg(kinds + p + 1u) == TK_IDENT && __ldg(kinds + p + 2u) == TK_RBRACK) {
                    uint64_t eh = __ldg(tvals + p + 1u);
                    uint32_t eo = __ldg(ts.d_off + p + 1u);
                    uint32_t el = __ldg(ts.d_len + p + 1u);
                    int32_t esid = tu_find_sym_ro(env, src, env.sym_hash, eh, src + eo, el);
                    if (esid < 0 || env.syms[esid].kind != SYM_ENUMVAL || env.syms[esid].val < 0 || env.syms[esid].val > 10000000LL)
                        return false;
                    ftid = tu_make_array(env, qtid, (uint32_t)env.syms[esid].val, true);
                    p += 3u;
                } else {
                    return false;
                }
                nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
            }
            if (nk != TK_SEMI && nk != TK_COMMA) return false;

            if (can_layout && !is_ptr && ftid >= TID_FIRST_CUSTOM) {
                const TypeRec& ft = env.types[ftid];
                if (ft.kind == TY_STRUCT || ft.kind == TY_UNION) {
                    if (!ft.is_complete || ft.base != 0u) can_layout = false;
                } else if (ft.kind == TY_ARRAY) {
                    uint32_t bt = ft.base;
                    int cn = 0;
                    while (cn < 8 && bt < env.max_types && env.types[bt].kind == TY_ARRAY) { bt = env.types[bt].base; cn++; }
                    if (bt < env.max_types) {
                        const TypeRec& btr = env.types[bt];
                        if (btr.kind == TY_STRUCT || btr.kind == TY_UNION) {
                            if (!btr.is_complete || btr.base != 0u) can_layout = false;
                            else size_array(env, ftid); // the array type can be older than the size of the struct
                        }
                    }
                }
            }
            FieldRec f{};
            f.type_id   = ftid;
            f.bit_width = bw_enc;
            if (nt != UINT32_MAX) {
                f.name_hash = __ldg(tvals + nt);
                f.name_off  = __ldg(ts.d_off + nt);
                f.name_len  = __ldg(ts.d_len + nt);
            }
            fbuf[nf++] = f;
            p++;
            if (nk == TK_SEMI) break;
        }
    }

    if (can_layout) {
        bool is_union = (def.is_union != 0);
        bool packed   = ((def.sflags & SF_PACKED) != 0);
        uint32_t cur_off   = 0u;
        uint32_t max_align = (def.salign > 0u) ? def.salign : 1u;
        uint32_t max_size  = 0u;
        for (uint32_t i = 0; i < nf; i++) {
            const TypeRec& ft = env.types[fbuf[i].type_id];
            uint32_t fal = packed ? 1u : (ft.align ? ft.align : 1u);
            if (def.pack_align > 0u && fal > def.pack_align) fal = def.pack_align;
            uint32_t fsz = ft.size;
            if (fal > max_align) max_align = fal;
            if (is_union) {
                fbuf[i].offset = 0u;
                if (fsz > max_size) max_size = fsz;
            } else {
                cur_off = (cur_off + fal - 1u) & ~(fal - 1u);
                fbuf[i].offset = cur_off;
                cur_off += fsz;
            }
        }
        max_size = is_union ? ((max_size + max_align - 1u) & ~(max_align - 1u))
                            : ((cur_off + max_align - 1u) & ~(max_align - 1u));
        uint32_t fstart = (nf > 0u) ? atomicAdd(&env.num_fields, nf) : 0u;
        for (uint32_t i = 0; i < nf; i++) {
            if (fstart + i < env.max_fields) env.fields[fstart + i] = fbuf[i];
        }
        uint32_t stored_nf = (nf > 0u && fstart < env.max_fields)
            ? ((fstart + nf <= env.max_fields) ? nf : (env.max_fields - fstart)) : 0u;
        TypeRec& st = env.types[def.tid];
        st.members_start = (stored_nf > 0u) ? fstart : 0u;
        st.members_count = stored_nf;
        st.kind          = is_union ? TY_UNION : TY_STRUCT;
        st.is_packed     = packed ? 1 : 0;
        st.align         = (uint16_t)max_align;
        st.size          = max_size;
        st.is_complete   = 1;
        def.parsed = 1;
        def.done   = 1;
        return true;
    }

    uint32_t fstart = (nf > 0u) ? atomicAdd(&env.num_fields, nf) : 0u;
    for (uint32_t i = 0; i < nf; i++) {
        if (fstart + i < env.max_fields) env.fields[fstart + i] = fbuf[i];
    }
    uint32_t stored_nf = (nf > 0u && fstart < env.max_fields)
        ? ((fstart + nf <= env.max_fields) ? nf : (env.max_fields - fstart)) : 0u;
    TypeRec& st = env.types[def.tid];
    st.members_start = (stored_nf > 0u) ? fstart : 0u;
    st.members_count = stored_nf;
    def.parsed = 1;
    return true;
}

// Phase 3B-Struct Part 1: Parallel field-list parser (slow path for complex/>12-field structs!)
__device__ inline void run_deferred_struct_parse_dev(const TokenStreamSoA& ts, DeferredStructDef& def, TuEnv& env, DeclScratchHdr* scratch) {
    if (def.done || def.parsed) return;
    parse_struct_body_fields_dev(ts, def, env, scratch);
    def.parsed = 1;
}

// Phase 3B-Struct Part 2: Parallel iterative SysV AMD64 byte/bitfield layout for deferred structs/unions!
__device__ inline bool run_deferred_struct_layout_dev(
    DeferredStructDef& def,
    TuEnv& env,
    bool force_complete,
    const DeferredStructDef* all_dstr = nullptr,
    uint8_t pass_tag = 2u)
{
    if (def.done || def.parsed == STRUCT_WAITS) return false;
    if (layout_struct_fields_dev(env, def.tid, def.is_union != 0, (def.sflags & SF_PACKED) != 0,
                                 def.salign, force_complete, def.pack_align, all_dstr, pass_tag)) {
        def.done = pass_tag;
        return true;
    }
    return false;
}

// Phase 3B Slow Fallback: handles complex signatures (>8 params, fn-ptr params, array params, typeof!) with 24-param stack buffer
static __device__ __noinline__ void run_deferred_func_decl_slow(
    const TokenStreamSoA& ts,
    const DeferredFuncDecl& df,
    TuEnv& env,
    FuncJob* my_jobs,
    DeferredFuncDecl* all_deferred = nullptr)
{
    FuncParamRec local_p[24];
    DeclScratchHdr dsh{};
    dsh.field_sp     = 0;
    dsh.param_sp     = 0;
    dsh.pbuf         = local_p;
    dsh.param_cap    = 24u;
    dsh.deferred_arr = all_deferred;
    dsh.is_hdr_only  = 1u;
    TokCursor cur{&ts, df.start_pos, df.end_pos, &dsh};
    uint16_t flags = 0, align_ov = 0;
    DeclAttrInfo attr{};
    uint32_t base_tid = parse_type_specifiers(cur, env, flags, align_ov, 0, nullptr, &attr);
    uint32_t name_tok = UINT32_MAX;
    uint32_t decl_tid = parse_declarator(cur, env, base_tid, name_tok, false, 0);
    if (env.types[decl_tid].kind != TY_FUNC) env.syms[df.sym_id].kind = SYM_VAR; // `extern typeof(*...) name;`
    env.syms[df.sym_id].type_id = decl_tid;
    env.syms[df.sym_id].val = 0;
    if (df.job_slot != UINT32_MAX && my_jobs) {
        my_jobs[df.job_slot].type_id = decl_tid;
    }
}

// Phase 3B Fast Path: Zero-stack inline 90% simple function signature parser (10 blocks/SM = 320 threads/SM!)
__device__ inline void run_deferred_func_decl_dev(
    const TokenStreamSoA& ts,
    const DeferredFuncDecl& df,
    TuEnv& env,
    FuncJob* my_jobs,
    FuncParamRec* pbuf,
    uint32_t param_cap,
    DeferredFuncDecl* all_deferred = nullptr)
{
    if (df.skip) return;
    if (env.syms[df.sym_id].type_id != UINT32_MAX) {
        if (df.job_slot != UINT32_MAX && my_jobs) my_jobs[df.job_slot].type_id = env.syms[df.sym_id].type_id;
        env.syms[df.sym_id].val = 0;
        return;
    }

    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const char*     src   = ts.d_src;
    uint32_t p   = df.start_pos;
    uint32_t end = df.end_pos;

    auto skip_attrs_fast = [&](uint32_t& pos) -> bool {
        while (pos < end) {
            uint8_t k = __ldg(kinds + pos);
            if (k == TK_EXTENSION || k == TK_NORETURN || k == TK_THREAD ||
                k == TK_STATIC || k == TK_EXTERN || k == TK_INLINE || k == TK_REGISTER ||
                k == TK_AUTO || k == TK_CONST || k == TK_VOLATILE || k == TK_RESTRICT) {
                pos++; continue;
            }
            if (k == TK_ATTRIBUTE || k == TK_ALIGNAS) {
                pos++;
                if (pos < end && __ldg(kinds + pos) == TK_LPAREN) {
                    int pd = 1; pos++;
                    while (pos < end && pd > 0) {
                        uint8_t ck = __ldg(kinds + pos);
                        if (ck == TK_LPAREN) pd++;
                        else if (ck == TK_RPAREN) pd--;
                        pos++;
                    }
                }
                continue;
            }
            break;
        }
        return true;
    };

    auto parse_simple_type = [&](uint32_t& pos, uint32_t& out_tid) -> bool {
        bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
        int lc = 0;
        uint32_t ctid = UINT32_MAX;
        while (pos < end) {
            uint8_t pk = __ldg(kinds + pos);
            if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_REGISTER ||
                pk == TK_STATIC || pk == TK_EXTERN || pk == TK_INLINE || pk == TK_EXTENSION || pk == TK_NORETURN) {
                pos++; continue;
            }
            if (pk == TK_ATTRIBUTE || pk == TK_ALIGNAS) {
                pos++;
                if (pos < end && __ldg(kinds + pos) == TK_LPAREN) {
                    int pd = 1; pos++;
                    while (pos < end && pd > 0) {
                        uint8_t ck = __ldg(kinds + pos);
                        if (ck == TK_LPAREN) pd++;
                        else if (ck == TK_RPAREN) pd--;
                        pos++;
                    }
                }
                continue;
            }
            if (pk == TK_VOID) { hv = true; pos++; continue; }
            if (pk == TK_BOOL) { hb = true; pos++; continue; }
            if (pk == TK_CHAR_KW) { hc = true; pos++; continue; }
            if (pk == TK_SHORT) { hs = true; pos++; continue; }
            if (pk == TK_INT_KW) { hi = true; pos++; continue; }
            if (pk == TK_LONG) { lc++; pos++; continue; }
            if (pk == TK_FLOAT_KW || pk == TK_FLOAT32) { hf = true; pos++; continue; }
            if (pk == TK_DOUBLE || pk == TK_FLOAT64 || pk == TK_FLOAT32X) { hd = true; pos++; continue; }
            if (pk == TK_FLOAT64X) { hd = true; lc = 1; pos++; continue; }
            if (pk == TK_SIGNED) { hsg = true; pos++; continue; }
            if (pk == TK_UNSIGNED) { hu = true; pos++; continue; }
            if (pk == TK_BUILTIN_VA_LIST) { ctid = TID_VA_LIST; pos++; continue; }
            if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && pos + 1u < end && __ldg(kinds + pos + 1u) == TK_IDENT) {
                uint8_t k2 = (pos + 2u < end) ? __ldg(kinds + pos + 2u) : TK_EOF;
                if (k2 == TK_LBRACE || k2 == TK_ATTRIBUTE || ctid != UINT32_MAX) return false;
                uint64_t th = __ldg(tvals + pos + 1u);
                uint32_t to = __ldg(ts.d_off + pos + 1u);
                uint32_t tl = __ldg(ts.d_len + pos + 1u);
                const uint32_t ttid = tu_tag_type(env, src, pk, th, to, src + to, tl);
                ctid = ttid;
                pos += 2u;
                continue;
            }
            if (pk == TK_IDENT) {
                uint64_t ih = __ldg(tvals + pos);
                if (ih == decl_fnv1a_cstr("__seg_gs") || ih == decl_fnv1a_cstr("__seg_fs")) return false;
                if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                    uint32_t td_tid = 0;
                    if (tu_lookup_typedef_tid(env, src, ih, src + __ldg(ts.d_off + pos), __ldg(ts.d_len + pos), td_tid)) {
                        ctid = td_tid;
                        pos++;
                        continue;
                    }
                }
                break;
            }
            if (pk == TK_STAR || pk == TK_COMMA || pk == TK_RPAREN) break;
            return false;
        }
        if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) return false;
        out_tid = (ctid != UINT32_MAX) ? ctid :
                  hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                  hd ? (lc > 0 ? TID_F80 : TID_F64) :
                  hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                  hs ? (hu ? TID_U16 : TID_I16) :
                  (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                  hu ? TID_U32 : TID_I32;
        while (pos < end && __ldg(kinds + pos) == TK_STAR) {
            out_tid = tu_make_ptr(env, out_tid);
            pos++;
            skip_attrs_fast(pos);
        }
        return true;
    };

    uint32_t ret_tid = TID_I32;
    if (parse_simple_type(p, ret_tid) && p + 2u < end && __ldg(kinds + p) == TK_IDENT && __ldg(kinds + p + 1u) == TK_LPAREN) {
        p += 2u; // consume fn_name and '('
        uint32_t np = 0;
        bool variadic = false, no_params = false;
        bool ok = true;
        if (p < end && __ldg(kinds + p) == TK_RPAREN) {
            p++;
        } else if (p + 1u < end && __ldg(kinds + p) == TK_VOID && __ldg(kinds + p + 1u) == TK_RPAREN) {
            p += 2u;
            no_params = true;
        } else {
            while (p < end && __ldg(kinds + p) != TK_RPAREN) {
                if (__ldg(kinds + p) == TK_ELLIPSIS) {
                    variadic = true; p++;
                    if (p < end && __ldg(kinds + p) == TK_RPAREN) p++;
                    else ok = false;
                    break;
                }
                uint32_t ptid = 0;
                if (!parse_simple_type(p, ptid)) { ok = false; break; }
                uint32_t pntok = UINT32_MAX;
                if (p < end && __ldg(kinds + p) == TK_IDENT) {
                    pntok = p++;
                    skip_attrs_fast(p);
                }
                uint8_t ek = (p < end) ? __ldg(kinds + p) : TK_EOF;
                if (ek != TK_COMMA && ek != TK_RPAREN) { ok = false; break; }
                if (np >= param_cap) { ok = false; break; }
                // Parameter decay (C99 §6.7.5.3)
                uint8_t pk = env.types[ptid].kind;
                if (pk == TY_ARRAY) ptid = tu_make_ptr(env, env.types[ptid].base);
                else if (pk == TY_FUNC) ptid = tu_make_ptr(env, ptid);
                else if (pk == TY_VA_LIST) ptid = TID_VOIDPTR;
                FuncParamRec pr{};
                pr.type_id = ptid;
                if (pntok != UINT32_MAX) {
                    pr.name_hash = __ldg(tvals + pntok);
                    pr.name_off  = __ldg(ts.d_off + pntok);
                    pr.name_len  = __ldg(ts.d_len + pntok);
                }
                pbuf[np++] = pr;
                if (ek == TK_COMMA) { p++; continue; }
                p++; // consume ')'
                break;
            }
        }
        if (ok) {
            uint32_t pstart = 0;
            if (np > 0u) {
                pstart = atomicAdd(&env.num_params, np);
                for (uint32_t k = 0; k < np; k++) {
                    if (pstart + k < env.max_params) env.params[pstart + k] = pbuf[k];
                }
            }
            uint32_t stored_np = (np > 0u && pstart < env.max_params)
                ? ((pstart + np <= env.max_params) ? np : (env.max_params - pstart)) : 0u;
            TypeRec ft{};
            ft.kind = TY_FUNC; ft.is_complete = 1; ft.size = 8; ft.align = 8;
            ft.base = ret_tid;
            ft.members_start = (stored_np > 0u) ? pstart : 0u;
            ft.members_count = stored_np;
            ft.is_variadic = variadic ? 1 : 0;
            ft.is_packed = no_params ? FN_NO_PARAMS : 0;
            uint32_t decl_tid = tu_alloc_type(env, ft);
            env.syms[df.sym_id].type_id = decl_tid;
            env.syms[df.sym_id].val = 0;
            if (df.job_slot != UINT32_MAX && my_jobs) my_jobs[df.job_slot].type_id = decl_tid;
            return;
        }
    }
    run_deferred_func_decl_slow(ts, df, env, my_jobs, all_deferred);
}

// ============================================================
// Multi-Warp Giant-TU Phase 3A Read-Only Parallel Pre-Scanner
// ============================================================
// The first token from `from` up to `to` where a declaration begins for certain, or UINT32_MAX. All lanes look.
__device__ inline uint32_t find_safe_tu_cut_warp(const TokenStreamSoA& ts, uint32_t from, uint32_t to, uint32_t lane) {
    const uint8_t* kinds  = ts.d_kind;
    const int32_t* depths = ts.d_depth;
    for (uint32_t base = from; base < to; base += 32u) {
        const uint32_t p = base + lane;
        bool ok = false;
        if (p < to && __ldg(depths + p) == 0) {
            const uint8_t k = __ldg(kinds + p);
            if (k == TK_STATIC || k == TK_EXTERN || k == TK_TYPEDEF || k == TK_INLINE || k == TK_STATIC_ASSERT || k == TK_ASM) {
                const uint8_t kp = __ldg(kinds + p - 1u);
                const int32_t dp = __ldg(depths + p - 1u);
                if ((kp == TK_SEMI && dp == 0) || (kp == TK_RBRACE && dp == 1)) ok = true;
            }
        }
        const uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
        if (m != 0u) return base + (uint32_t)(__ffs(m) - 1);
    }
    return UINT32_MAX;
}

// The token after the `)` of the `(` at p, or end. A _Static_assert can have 70,000 tokens, and all lanes look.
__device__ inline uint32_t behind_parens_warp(const uint8_t* kinds, uint32_t p, uint32_t end, uint32_t lane) {
    int depth = 0;
    for (; p < end; p += 32u) {
        const uint8_t k = p + lane < end ? __ldg(kinds + p + lane) : (uint8_t)TK_EOF;
        int sum = (k == TK_LPAREN) - (k == TK_RPAREN);
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d *= 2u) { const int up = __shfl_up_sync(0xFFFFFFFFu, sum, d); if (lane >= d) sum += up; }
        const uint32_t closed = __ballot_sync(0xFFFFFFFFu, k == TK_RPAREN && depth + sum == 0);
        if (closed) return p + (uint32_t)__ffs(closed);
        depth += __shfl_sync(0xFFFFFFFFu, sum, 31);
    }
    return end;
}

// The first of the attributes that end at the token `semi`, if they say nothing about a type; else 0.
__device__ inline uint32_t harmless_attributes(const TokenStreamSoA& ts, uint32_t from, uint32_t semi) {
    uint32_t first = 0u;
    int depth = 0;
    for (uint32_t p = from; p < semi; p++) {
        const uint8_t k = __ldg(ts.d_kind + p);
        if (k == TK_LBRACE) return 0u;
        if (depth == 0 && k == TK_ATTRIBUTE) { if (!first) first = p; }
        else if (depth == 0 && first && k != TK_LPAREN) return 0u; // something behind an attribute
        depth += (k == TK_LPAREN) - (k == TK_RPAREN);
        if (!first || depth != 2 || k != TK_IDENT) continue;
        const uint64_t h = __ldg(ts.d_val + p);
        if (h != decl_fnv1a_cstr("deprecated") && h != decl_fnv1a_cstr("__deprecated__") && h != decl_fnv1a_cstr("unused") && h != decl_fnv1a_cstr("__unused__") && h != decl_fnv1a_cstr("unavailable") && h != decl_fnv1a_cstr("__unavailable__") &&
            h != decl_fnv1a_cstr("format") && h != decl_fnv1a_cstr("__format__") && h != decl_fnv1a_cstr("printf") && h != decl_fnv1a_cstr("__printf__") && h != decl_fnv1a_cstr("nonnull") && h != decl_fnv1a_cstr("__nonnull__")) return 0u;
    }
    return first;
}

// The `;` behind the name of a type, if there is nothing or only such attributes between them; else 0.
__device__ inline uint32_t semi_after_name(const TokenStreamSoA& ts, uint32_t p, uint32_t end) {
    uint32_t semi = p;
    while (semi < end && semi - p < 256u && __ldg(ts.d_kind + semi) != TK_SEMI) semi++;
    if (semi >= end || __ldg(ts.d_kind + semi) != TK_SEMI) return 0u;
    return semi == p || harmless_attributes(ts, p, semi) == p ? semi : 0u;
}

static __device__ __noinline__ void run_giant_tu_prescan_warp(
    const TokenStreamSoA& ts,
    uint32_t chunk_s,
    uint32_t chunk_e,
    PreDeclItem* out_items,
    uint32_t max_items,
    uint32_t& out_cnt,
    uint32_t lane)
{
    static constexpr uint64_t H_USED     = decl_fnv1a_cstr("used");
    static constexpr uint64_t H_PUSED    = decl_fnv1a_cstr("__used__");
    static constexpr uint64_t H_CTOR     = decl_fnv1a_cstr("constructor");
    static constexpr uint64_t H_ERROR    = decl_fnv1a_cstr("error");
    static constexpr uint64_t H_PERROR   = decl_fnv1a_cstr("__error__");
    static constexpr uint64_t H_PCTOR    = decl_fnv1a_cstr("__constructor__");
    static constexpr uint64_t H_DTOR     = decl_fnv1a_cstr("destructor");
    static constexpr uint64_t H_PDTOR    = decl_fnv1a_cstr("__destructor__");
    static constexpr uint64_t H_WEAK     = decl_fnv1a_cstr("weak");
    static constexpr uint64_t H_PWEAK    = decl_fnv1a_cstr("__weak__");
    static constexpr uint64_t H_SECTION  = decl_fnv1a_cstr("section");
    static constexpr uint64_t H_PSECTION = decl_fnv1a_cstr("__section__");
    static constexpr uint64_t H_ALIAS    = decl_fnv1a_cstr("alias");
    static constexpr uint64_t H_PALIAS   = decl_fnv1a_cstr("__alias__");
    static constexpr uint64_t H_MODE     = decl_fnv1a_cstr("mode");
    static constexpr uint64_t H_PMODE    = decl_fnv1a_cstr("__mode__");
    static constexpr uint64_t H_CLEANUP  = decl_fnv1a_cstr("cleanup");
    static constexpr uint64_t H_PCLEANUP = decl_fnv1a_cstr("__cleanup__");

    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint32_t cur_pos = chunk_s;
    uint32_t n_out   = 0u;

    auto emit_serial_span = [&](uint32_t s, uint32_t e) {
        if (lane == 0 && e > s) {
            if (n_out > 0u && (out_items[n_out - 1u].meta >> 24) == PRE_SERIAL &&
                out_items[n_out - 1u].end_pos == s) {
                out_items[n_out - 1u].end_pos = e;
            } else if (n_out < max_items) {
                out_items[n_out++] = { s, e, 0u, 0u, ((uint32_t)PRE_SERIAL << 24), 0u };
            }
        }
    };

    // Can the members of this struct be read later, see struct_token_order()? Then the enums in it become declarations before it.
    auto look_into_struct = [&](uint32_t lb, uint32_t rb, bool& waits, bool& tags) {
        const uint32_t before = n_out;
        for (uint32_t p = lb + 1u; p < rb; p += 32u) {
            const uint32_t pos = p + lane, order = pos < rb ? struct_token_order(kinds, pos, rb) : 0u;
            bool bad = order == 2u;
            uint32_t enums = __ballot_sync(0xFFFFFFFFu, order == 4u);
            if (lane == 0) for (; enums; enums &= enums - 1u) {
                if (n_out + 2u >= max_items || !inner_enum(ts, p + (uint32_t)__ffs((int)enums) - 1u, rb, out_items[n_out])) { bad = true; break; }
                n_out++;
            }
            if (__ballot_sync(0xFFFFFFFFu, bad)) { n_out = before; return false; }
            waits |= __ballot_sync(0xFFFFFFFFu, order == 1u) != 0u;
            tags  |= __ballot_sync(0xFFFFFFFFu, order == 3u) != 0u;
        }
        return true;
    };

    while (cur_pos < chunk_e) {
        uint8_t fk = __ldg(kinds + cur_pos);
        if (fk == TK_EOF) break;
        if (fk == TK_SEMI || fk == TK_EXTENSION) { cur_pos++; continue; }

        // Overflow guard: leave 1 slot so remainder becomes one exact PRE_SERIAL span!
        if (__shfl_sync(0xFFFFFFFFu, n_out, 0) + 2u >= max_items) {
            emit_serial_span(cur_pos, chunk_e);
            break;
        }

        // 1. _Static_assert(...);
        if (fk == TK_STATIC_ASSERT) {
            uint32_t nxt = cur_pos + 1u;
            const bool whole = nxt < chunk_e && __ldg(kinds + nxt) == TK_LPAREN;
            if (whole) nxt = behind_parens_warp(kinds, nxt, chunk_e, lane);
            if (whole && __ldg(kinds + nxt - 1u) == TK_RPAREN) { if (lane == 0) out_items[n_out++] = { cur_pos, nxt - 1u, 0u, 0u, (uint32_t)PRE_ASSERT << 24, 0u }; }
            else emit_serial_span(cur_pos, nxt);
            cur_pos = nxt;
            continue;
        }

        uint8_t fk1 = (cur_pos + 1u < chunk_e) ? __ldg(kinds + cur_pos + 1u) : TK_EOF;
        uint8_t fk2 = (cur_pos + 2u < chunk_e) ? __ldg(kinds + cur_pos + 2u) : TK_EOF;

        // 2. Forward tag decl `struct/union/enum IDENT;`
        if ((fk == TK_STRUCT || fk == TK_UNION || fk == TK_ENUM) && fk1 == TK_IDENT && fk2 == TK_SEMI) {
            if (lane == 0) {
                out_items[n_out++] = { (uint32_t)fk, 0u, cur_pos + 1u, 0u, ((uint32_t)PRE_FWD_TAG << 24), 0u };
            }
            cur_pos += 3u;
            continue;
        }

        // 2b. Top-level `asm [qualifiers] ( TK_STR+ ) ;` -> PRE_TOP_ASM!
        if (fk == TK_ASM) {
            uint32_t fstr = 0u, astr = 0u, after_s = 0u;
            if (lane == 0) {
                uint32_t p = cur_pos + 1u;
                while (p < chunk_e && (__ldg(kinds + p) == TK_VOLATILE || __ldg(kinds + p) == TK_CONST ||
                                       __ldg(kinds + p) == TK_INLINE || __ldg(kinds + p) == TK_GOTO)) p++;
                if (p + 3u < chunk_e && __ldg(kinds + p) == TK_LPAREN && __ldg(kinds + p + 1u) == TK_STR) {
                    fstr = p + 1u;
                    uint32_t q = fstr;
                    while (q < chunk_e && __ldg(kinds + q) == TK_STR) q++;
                    if (q < chunk_e && __ldg(kinds + q) == TK_RPAREN) {
                        astr = q;
                        uint32_t end_a = q + 1u;
                        if (end_a < chunk_e && __ldg(kinds + end_a) == TK_SEMI) end_a++;
                        after_s = end_a;
                    }
                }
            }
            after_s = __shfl_sync(0xFFFFFFFFu, after_s, 0);
            if (after_s != 0u) {
                if (lane == 0) {
                    out_items[n_out++] = { cur_pos, after_s, fstr, astr, ((uint32_t)PRE_TOP_ASM << 24), 0u };
                }
                cur_pos = after_s;
                continue;
            }
        }

        // 2c. Linux `__ADDRESSABLE(sym)` -> PRE_ADDRESSABLE!
        if (fk == TK_STATIC && fk1 == TK_VOID && fk2 == TK_STAR) {
            uint32_t nt = 0u, tt = 0u, st = 0u, after_s = 0u;
            if (lane == 0 && try_match_addressable_ro(ts, cur_pos, chunk_e, nt, tt, st, after_s)) {
                out_items[n_out++] = { cur_pos, after_s - 1u, nt, nt + 1u, (uint32_t)PRE_VAR << 24, 0u }; // checked quicker than below
            }
            after_s = __shfl_sync(0xFFFFFFFFu, after_s, 0);
            if (after_s != 0u) {
                cur_pos = after_s;
                continue;
            }
        }

        // 3. Deferrable `struct/union TAG { ... } [attrs];` (read-only attrs skip!)
        if ((fk == TK_STRUCT || fk == TK_UNION) && fk1 == TK_IDENT && fk2 == TK_LBRACE) {
            uint32_t lb = cur_pos + 2u;
            uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < chunk_e) ? ts.d_match[lb] : UINT32_MAX;
            if (rb != UINT32_MAX && rb > lb && rb - lb <= 16384u) {
                uint32_t after_semi = 0u;
                uint32_t has_attr = 0u;
                if (lane == 0) {
                    uint32_t ap = rb + 1u;
                    while (ap < chunk_e) {
                        uint8_t ak = __ldg(kinds + ap);
                        if (ak == TK_EXTENSION) { has_attr = 1u; ap++; continue; }
                        if (ak == TK_ATTRIBUTE || ak == TK_ALIGNAS) {
                            has_attr = 1u; ap++;
                            if (ap < chunk_e && __ldg(kinds + ap) == TK_LPAREN) {
                                int pd = 1; ap++;
                                while (ap < chunk_e && pd > 0) {
                                    uint8_t ck = __ldg(kinds + ap);
                                    if (ck == TK_LPAREN) pd++;
                                    else if (ck == TK_RPAREN) pd--;
                                    ap++;
                                }
                            }
                            continue;
                        }
                        break;
                    }
                    if (ap < chunk_e && __ldg(kinds + ap) == TK_SEMI) after_semi = ap + 1u;
                }
                after_semi = __shfl_sync(0xFFFFFFFFu, after_semi, 0);
                has_attr   = __shfl_sync(0xFFFFFFFFu, has_attr, 0);
                if (after_semi != 0u) {
                    bool waits = false, tags = false;
                    const bool defer_ok = look_into_struct(lb, rb, waits, tags);
                    if (defer_ok) {
                        if (lane == 0) {
                            uint32_t sub = ((fk == TK_UNION) ? 1u : 0u) | 2u | (has_attr ? 8u : 0u) | (waits ? 16u : 0u) | (tags ? 32u : 0u);
                            out_items[n_out++] = { cur_pos, lb, rb, cur_pos + 1u, ((uint32_t)PRE_STRUCT << 24) | (sub << 16), after_semi };
                        }
                        cur_pos = after_semi;
                        continue;
                    }
                }
            }
        }

        // 4. Deferrable `typedef struct/union [TAG] { ... } [attrs] NAME;` (read-only attrs skip!)
        if (fk == TK_TYPEDEF && (fk1 == TK_STRUCT || fk1 == TK_UNION)) {
            uint8_t fk3 = (cur_pos + 3u < chunk_e) ? __ldg(kinds + cur_pos + 3u) : TK_EOF;
            bool has_tag = (fk2 == TK_IDENT && fk3 == TK_LBRACE);
            bool is_anon = (fk2 == TK_LBRACE);
            if (has_tag || is_anon) {
                uint32_t lb = has_tag ? (cur_pos + 3u) : (cur_pos + 2u);
                uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < chunk_e) ? ts.d_match[lb] : UINT32_MAX;
                if (rb != UINT32_MAX && rb > lb && rb - lb <= 16384u) {
                    uint32_t name_p = 0u, semi_p = 0u;
                    uint32_t has_attr = 0u;
                    if (lane == 0) {
                        uint32_t ap = rb + 1u;
                        while (ap < chunk_e) {
                            uint8_t ak = __ldg(kinds + ap);
                            if (ak == TK_EXTENSION) { has_attr = 1u; ap++; continue; }
                            if (ak == TK_ATTRIBUTE || ak == TK_ALIGNAS) {
                                has_attr = 1u; ap++;
                                if (ap < chunk_e && __ldg(kinds + ap) == TK_LPAREN) {
                                    int pd = 1; ap++;
                                    while (ap < chunk_e && pd > 0) {
                                        uint8_t ck = __ldg(kinds + ap);
                                        if (ck == TK_LPAREN) pd++;
                                        else if (ck == TK_RPAREN) pd--;
                                        ap++;
                                    }
                                }
                                continue;
                            }
                            break;
                        }
                        if (ap + 1u < chunk_e && __ldg(kinds + ap) == TK_IDENT && (semi_p = semi_after_name(ts, ap + 1u, chunk_e)) != 0u) name_p = ap;
                    }
                    name_p   = __shfl_sync(0xFFFFFFFFu, name_p, 0);
                    semi_p   = __shfl_sync(0xFFFFFFFFu, semi_p, 0);
                    has_attr = __shfl_sync(0xFFFFFFFFu, has_attr, 0);
                    if (name_p != 0u) {
                        bool waits = false, tags = false;
                        const bool defer_ok = look_into_struct(lb, rb, waits, tags);
                        if (defer_ok) {
                            if (lane == 0) {
                                uint32_t sub = ((fk1 == TK_UNION) ? 1u : 0u) | (has_tag ? 2u : 0u) | 4u | (has_attr ? 8u : 0u) | (waits ? 16u : 0u) | (tags ? 32u : 0u);
                                out_items[n_out++] = { cur_pos, lb, rb, name_p, ((uint32_t)PRE_STRUCT << 24) | (sub << 16),
                                                       has_tag ? (cur_pos + 2u) : 0u };
                            }
                            cur_pos = semi_p + 1u;
                            continue;
                        }
                    }
                }
            }
        }

        // 4b. Simple `[__extension__] typedef <type> [*] (IDENT | (*IDENT)(...));` -> PRE_TYPEDEF!
        if (fk == TK_TYPEDEF || (fk == TK_EXTENSION && fk1 == TK_TYPEDEF)) {
            uint32_t pos = cur_pos + 1u + lane;
            bool in32 = (pos < chunk_e);
            uint8_t k0 = in32 ? __ldg(kinds + pos) : TK_EOF;
            uint32_t smask = __ballot_sync(0xFFFFFFFFu, in32 && k0 == TK_SEMI);
            // Attributes at the end that say nothing about the type
            uint32_t attrs = 0u;
            if (smask != 0u && __ballot_sync(0xFFFFFFFFu, k0 == TK_ATTRIBUTE)) {
                if (lane == 0) attrs = harmless_attributes(ts, cur_pos + 1u, cur_pos + (uint32_t)__ffs(smask));
                attrs = __shfl_sync(0xFFFFFFFFu, attrs, 0);
            }
            if (smask != 0u) {
                const uint32_t after_semi = cur_pos + 1u + (uint32_t)__ffs(smask);
                uint32_t slane = attrs ? attrs - cur_pos - 1u : (uint32_t)(__ffs(smask) - 1);
                bool bad = in32 && (lane < slane) &&
                           (k0 == TK_LBRACE || k0 == TK_RBRACE || k0 == TK_ASSIGN ||
                            k0 == TK_ASM || k0 == TK_ATTRIBUTE || k0 == TK_ALIGNAS || k0 == TK_TYPEOF);
                bool has_paren = (__ballot_sync(0xFFFFFFFFu, in32 && lane < slane && (k0 == TK_LPAREN || k0 == TK_RPAREN)) != 0u);
                bool bad_noparen = !has_paren && in32 && (lane < slane) && k0 == TK_COMMA;
                if (__ballot_sync(0xFFFFFFFFu, bad || bad_noparen) == 0u && slane >= 2u) {
                    uint32_t semi_p = cur_pos + 1u + slane;
                    uint8_t last_k = __ldg(kinds + semi_p - 1u);
                    if ((!has_paren && last_k == TK_IDENT) || (has_paren && last_k == TK_RPAREN) || last_k == TK_RBRACK) {
                        if (lane == 0) {
                            out_items[n_out++] = { cur_pos, semi_p, 0u, 0u, ((uint32_t)PRE_TYPEDEF << 24), after_semi };
                        }
                        cur_pos = after_semi;
                        continue;
                    }
                }
            }
        }

        // 4b3. The same with more than 32 tokens: a function pointer with many parameters
        if (fk == TK_TYPEDEF) {
            uint32_t semi_p = 0u;
            for (uint32_t from = cur_pos + 1u; from < chunk_e && from < cur_pos + 1024u; from += 32u) {
                const uint8_t k = from + lane < chunk_e ? __ldg(kinds + from + lane) : (uint8_t)TK_EOF;
                const uint32_t ends = __ballot_sync(0xFFFFFFFFu, k == TK_SEMI || k == TK_EOF || k == TK_LBRACE || k == TK_ASSIGN || k == TK_ASM || k == TK_ATTRIBUTE || k == TK_ALIGNAS || k == TK_TYPEOF);
                if (!ends) continue;
                const uint32_t at = from + (uint32_t)__ffs((int)ends) - 1u;
                if (at > cur_pos + 32u && at < chunk_e && __ldg(kinds + at) == TK_SEMI && __ldg(kinds + at - 1u) == TK_RPAREN) semi_p = at;
                break;
            }
            if (semi_p != 0u) {
                if (lane == 0) out_items[n_out++] = { cur_pos, semi_p, 0u, 0u, ((uint32_t)PRE_TYPEDEF << 24), semi_p + 1u };
                cur_pos = semi_p + 1u;
                continue;
            }
        }

        // 4b2. `typedef TYPE NAME __attribute__((aligned(N)));`
        if (fk == TK_TYPEDEF) {
            uint32_t semi_p = 0u;
            if (lane == 0) {
                uint32_t a = cur_pos + 1u;
                while (a < chunk_e && a < cur_pos + 16u && __ldg(kinds + a) != TK_ATTRIBUTE && __ldg(kinds + a) != TK_LBRACE && __ldg(kinds + a) != TK_SEMI) a++;
                if (a + 8u < chunk_e && a > cur_pos + 2u && __ldg(kinds + a) == TK_ATTRIBUTE && __ldg(kinds + a - 1u) == TK_IDENT && __ldg(kinds + a + 3u) == TK_IDENT && __ldg(kinds + a + 4u) == TK_LPAREN &&
                    (__ldg(tvals + a + 3u) == decl_fnv1a_cstr("aligned") || __ldg(tvals + a + 3u) == decl_fnv1a_cstr("__aligned__"))) {
                    uint32_t q = a + 5u;
                    for (int depth = 1; q < chunk_e && q < a + 64u; q++) { const uint8_t k = __ldg(kinds + q); if (k == TK_LPAREN) depth++; else if (k == TK_RPAREN && --depth == 0) break; }
                    if (q + 3u < chunk_e && q > a + 5u && __ldg(kinds + q) == TK_RPAREN && __ldg(kinds + q + 1u) == TK_RPAREN && __ldg(kinds + q + 2u) == TK_RPAREN && __ldg(kinds + q + 3u) == TK_SEMI) {
                        semi_p = q + 3u;
                        out_items[n_out++] = { cur_pos, a, a + 5u, q, ((uint32_t)PRE_TYPEDEF << 24) | PRE_ALIGNED, semi_p + 1u };
                    }
                }
            }
            semi_p = __shfl_sync(0xFFFFFFFFu, semi_p, 0);
            if (semi_p != 0u) { cur_pos = semi_p + 1u; continue; }
        }

        // 4c. Top-level `[typedef] enum [IDENT] { ... } [name];` (literal AND expression enums!) -> PRE_ENUM!
        const bool named = fk == TK_TYPEDEF && fk1 == TK_ENUM;
        const uint8_t e1 = named ? fk2 : fk1, e2 = !named ? fk2 : cur_pos + 3u < chunk_e ? __ldg(kinds + cur_pos + 3u) : (uint8_t)TK_EOF;
        if ((fk == TK_ENUM || named) && (e1 == TK_LBRACE || (e1 == TK_IDENT && e2 == TK_LBRACE))) {
            uint32_t lb = cur_pos + (named ? 1u : 0u) + (e1 == TK_LBRACE ? 1u : 2u);
            uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < chunk_e) ? ts.d_match[lb] : UINT32_MAX;
            uint32_t semi_p = 0u, name_p = 0u; // behind the attributes, of which only `packed` is allowed
            bool packed = false, attrs = false; // attrs: of a constant
            if (lane == 0 && rb != UINT32_MAX) {
                uint32_t p = rb + 1u;
                for (; p < chunk_e; p++) {
                    const uint8_t k = __ldg(kinds + p);
                    if (k == TK_IDENT && (__ldg(tvals + p) == decl_fnv1a_cstr("packed") || __ldg(tvals + p) == decl_fnv1a_cstr("__packed__"))) packed = true;
                    else if (k != TK_ATTRIBUTE && k != TK_LPAREN && k != TK_RPAREN) break;
                }
                if (!named) semi_p = p < chunk_e && __ldg(kinds + p) == TK_SEMI ? p : 0u;
                else if (p < chunk_e && __ldg(kinds + p) == TK_IDENT) { name_p = p; semi_p = semi_after_name(ts, p + 1u, chunk_e); }
            }
            semi_p = __shfl_sync(0xFFFFFFFFu, semi_p, 0);
            if (semi_p != 0u) {
                bool simp = true;
                bool expr_ok = true;
                for (uint32_t p = lb + 1u; p < rb; p += 32u) {
                    uint32_t pos = p + lane;
                    bool in_r = (pos < rb);
                    bool bad_s = false, bad_e = false;
                    if (in_r) {
                        uint8_t k0 = __ldg(kinds + pos);
                        uint8_t kp = (pos > lb + 1u) ? __ldg(kinds + pos - 1u) : TK_LBRACE;
                        uint8_t kn = (pos + 1u < rb) ? __ldg(kinds + pos + 1u) : TK_RBRACE;
                        if (k0 == TK_IDENT) {
                            if (!((kp == TK_LBRACE || kp == TK_COMMA) && (kn == TK_COMMA || kn == TK_RBRACE || kn == TK_ASSIGN))) bad_s = true;
                        } else if (k0 == TK_ASSIGN) {
                            if (!(kp == TK_IDENT && (kn == TK_INT || kn == TK_CHAR || kn == TK_MINUS || kn == TK_PLUS))) bad_s = true;
                        } else if (k0 == TK_MINUS || k0 == TK_PLUS) {
                            if (!(kp == TK_ASSIGN && (kn == TK_INT || kn == TK_CHAR))) bad_s = true;
                        } else if (k0 == TK_INT || k0 == TK_CHAR) {
                            if (!((kp == TK_ASSIGN || kp == TK_MINUS || kp == TK_PLUS) && (kn == TK_COMMA || kn == TK_RBRACE))) bad_s = true;
                        } else if (k0 == TK_COMMA) {
                            if (!(kp == TK_IDENT || kp == TK_INT || kp == TK_CHAR)) bad_s = true;
                        } else {
                            bad_s = true;
                            if (!(k0 == TK_ATTRIBUTE || k0 == TK_STR || k0 == TK_LPAREN || k0 == TK_RPAREN || k0 == TK_TILDE || k0 == TK_BANG ||
                                  k0 == TK_STAR || k0 == TK_SLASH || k0 == TK_PERCENT ||
                                  k0 == TK_SHL || k0 == TK_SHR || k0 == TK_AMP || k0 == TK_CARET || k0 == TK_PIPE ||
                                  k0 == TK_QUEST || k0 == TK_COLON || k0 == TK_EQ || k0 == TK_NE || k0 == TK_LT || k0 == TK_GT || k0 == TK_LE || k0 == TK_GE ||
                                  is_int_keyword(k0) || k0 == TK_TYPEOF || (k0 == TK_SIZEOF && is_builtin_sizeof_at(kinds, pos, rb)))) {
                                bad_e = true;
                            }
                        }
                    }
                    if (__ballot_sync(0xFFFFFFFFu, bad_s) != 0u) simp = false;
                    if (!simp && __ballot_sync(0xFFFFFFFFu, in_r && (__ldg(kinds + pos) == TK_ATTRIBUTE || __ldg(kinds + pos) == TK_STR || __ldg(kinds + pos) == TK_TYPEOF)) != 0u) attrs = true;
                    if (__ballot_sync(0xFFFFFFFFu, bad_e) != 0u) { expr_ok = false; break; }
                }
                if (expr_ok) {
                    if (lane == 0) {
                        uint32_t ttok = e1 == TK_IDENT ? lb - 1u : UINT32_MAX;
                        uint32_t is_e = simp ? 0u : 1u;
                        out_items[n_out++] = { lb, rb, ttok, named ? name_p : cur_pos, ((uint32_t)PRE_ENUM << 24) | (is_e << 16) | (packed ? 1u << 17 : 0u) | (named ? 1u << 18 : 0u) | (attrs ? 1u << 19 : 0u), semi_p + 1u };
                    }
                    cur_pos = semi_p + 1u;
                    continue;
                }
            }
        }

        // 4d. `extern typeof(SYM) NAME;` -> PRE_EXTERN_TYPEOF!
        if (fk == TK_EXTERN && fk1 == TK_TYPEOF && cur_pos + 6u < chunk_e &&
            fk2 == TK_LPAREN && __ldg(kinds + cur_pos + 3u) == TK_IDENT &&
            __ldg(kinds + cur_pos + 4u) == TK_RPAREN && __ldg(kinds + cur_pos + 5u) == TK_IDENT &&
            __ldg(kinds + cur_pos + 6u) == TK_SEMI) {
            if (lane == 0) {
                out_items[n_out++] = { cur_pos, cur_pos + 7u, cur_pos + 3u, 0u, ((uint32_t)PRE_EXTERN_TYPEOF << 24), 0u };
            }
            cur_pos += 7u;
            continue;
        }

        // 4d2. `extern typeof(*...) NAME;` -> like the declaration of a function, whose type is read when it is needed. If it turns
        // out to be a variable, it becomes one then.
        if (fk == TK_EXTERN && fk1 == TK_TYPEOF && fk2 == TK_LPAREN && cur_pos + 3u < chunk_e && __ldg(kinds + cur_pos + 3u) == TK_STAR) {
            uint32_t semi_p = 0u;
            if (lane == 0) {
                uint32_t p = cur_pos + 3u;
                for (int depth = 1; p < chunk_e && depth > 0; p++) { const uint8_t k = __ldg(kinds + p); depth += (k == TK_LPAREN) - (k == TK_RPAREN); }
                if (p + 1u < chunk_e && __ldg(kinds + p) == TK_IDENT && __ldg(kinds + p + 1u) == TK_SEMI) {
                    semi_p = p + 1u;
                    out_items[n_out++] = { cur_pos, semi_p, p, UINT32_MAX, ((uint32_t)PRE_FUNC << 24) | (1u << 16) | (uint32_t)SF_EXTERN, 0u };
                }
            }
            semi_p = __shfl_sync(0xFFFFFFFFu, semi_p, 0);
            if (semi_p != 0u) { cur_pos = semi_p + 1u; continue; }
        }

        // 4e. Simple `extern [attrs] <type> [*] [attrs] IDENT [ '[' ... ']' ] [attrs];` -> PRE_EXTERN_VAR!
        if (fk == TK_EXTERN) {
            uint32_t semi_p = 0u;
            bool ok_ext = true, list = false, fn = false, params = false; // fn: `TYPE (*name)(...)`, params: the second `(`
            int cur_pd = 0;
            uint32_t elim = (cur_pos + 256u < chunk_e) ? (cur_pos + 256u) : chunk_e;
            for (uint32_t bp = cur_pos + 1u; bp < elim; bp += 32u) {
                uint32_t pos = bp + lane;
                bool in_r = (pos < elim);
                uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
                int delta = in_r ? ((k0 == TK_LPAREN || k0 == TK_LBRACK) ? 1 : ((k0 == TK_RPAREN || k0 == TK_RBRACK) ? -1 : 0)) : 0;
                int pfx = delta;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
                    if ((int)lane >= off) pfx += v;
                }
                int pd_after  = cur_pd + pfx;
                int pd_before = pd_after - delta;
                bool pointer = false;
                uint32_t smask = __ballot_sync(0xFFFFFFFFu, in_r && pd_before == 0 && k0 == TK_SEMI);
                uint32_t sl = (smask != 0u) ? (uint32_t)(__ffs(smask) - 1) : 32u;
                bool act = in_r && (lane < sl);
                bool bad = false;
                if (act) {
                    if (pd_before < 0 || k0 == TK_LBRACE || k0 == TK_RBRACE || k0 == TK_ASM || k0 == TK_ALIGNAS) bad = true;
                    else if (pd_before == 0) {
                        if (k0 == TK_ASSIGN) bad = true;
                        else if (k0 == TK_LPAREN) {
                            uint8_t kp = (pos > cur_pos) ? __ldg(kinds + pos - 1u) : TK_EOF;
                            pointer = pos + 2u < chunk_e && __ldg(kinds + pos + 1u) == TK_STAR && __ldg(kinds + pos + 2u) == TK_IDENT;
                            if (kp != TK_ATTRIBUTE && kp != TK_TYPEOF && kp != TK_RPAREN && !pointer) bad = true; // only parens of these
                        }
                    }
                }
                if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok_ext = false; break; }
                if (__ballot_sync(0xFFFFFFFFu, act && pd_before == 0 && k0 == TK_COMMA) != 0u) list = true;
                if (__ballot_sync(0xFFFFFFFFu, pointer) != 0u) fn = true;
                if (__ballot_sync(0xFFFFFFFFu, act && pd_before == 0 && k0 == TK_LPAREN && !pointer && __ldg(kinds + pos - 1u) == TK_RPAREN) != 0u) params = true;
                if (smask != 0u) { semi_p = bp + sl; break; }
                cur_pd = __shfl_sync(0xFFFFFFFFu, pd_after, 31);
            }
            uint32_t fn_name = 0u;
            if (params && !fn) ok_ext = false;
            if (ok_ext && fn && semi_p) { // one plain pointer to a function
                if (lane == 0 && !list) {
                    uint32_t p = cur_pos + 1u, depth = 0u;
                    while (p < semi_p && __ldg(kinds + p) != TK_LPAREN && __ldg(kinds + p) != TK_ATTRIBUTE) p++;
                    if (__ldg(kinds + p) == TK_LPAREN && __ldg(kinds + p + 3u) == TK_RPAREN && __ldg(kinds + p + 4u) == TK_LPAREN) {
                        uint32_t q = p + 4u;
                        for (; q < semi_p; q++) { const uint8_t k = __ldg(kinds + q); if (k == TK_LPAREN) depth++; else if (k == TK_RPAREN && --depth == 0u) break; }
                        if (q + 1u == semi_p) fn_name = p + 2u;
                    }
                }
                fn_name = __shfl_sync(0xFFFFFFFFu, fn_name, 0);
                if (!fn_name) ok_ext = false;
            }
            if (ok_ext && semi_p > cur_pos + 2u) {
                if (lane == 0 && fn_name) out_items[n_out++] = { cur_pos, semi_p, 0u, fn_name, ((uint32_t)PRE_EXTERN_VAR << 24) | PRE_FN_POINTER, 0u };
                else if (lane == 0 && !list) out_items[n_out++] = { cur_pos, semi_p, 0u, 0u, ((uint32_t)PRE_EXTERN_VAR << 24), 0u };
                if (lane == 0 && list) {
                    uint32_t first = 0u, name = 0u; // of a name: its first token, itself
                    bool fine = true;
                    int depth = 0;
                    const uint32_t before = n_out;
                    for (uint32_t p = cur_pos + 1u; p <= semi_p && fine; p++) {
                        const uint8_t k = __ldg(kinds + p);
                        if (k == TK_LPAREN || k == TK_LBRACK) depth++;
                        else if (k == TK_RPAREN || k == TK_RBRACK) depth--;
                        if (depth) continue;
                        if (k == TK_STAR && !first) first = p;
                        if (k == TK_IDENT) { name = p; if (__ldg(kinds + p + 1u) == TK_COMMA || __ldg(kinds + p + 1u) == TK_SEMI || __ldg(kinds + p + 1u) == TK_LBRACK) { if (!first) first = p; } }
                        if (k != TK_COMMA && k != TK_SEMI) continue;
                        fine = first && n_out < max_items;
                        if (fine) out_items[n_out++] = { cur_pos, p, name, first, ((uint32_t)PRE_EXTERN_VAR << 24), 0u };
                        first = 0u;
                    }
                    if (!fine) { n_out = before; emit_serial_span(cur_pos, semi_p + 1u); }
                }
                cur_pos = semi_p + 1u;
                continue;
            }
        }

        // 5. 32-lane Function Prototype / Definition Scanner (exact match to warp_exec_scan_batch!)
        if (fk != TK_TYPEDEF && fk != TK_ASM && fk != TK_HASH &&
            !((fk == TK_STRUCT || fk == TK_UNION || fk == TK_ENUM) && (fk1 == TK_LBRACE || fk2 == TK_LBRACE))) {
            uint32_t lim       = (cur_pos + 512u < chunk_e) ? (cur_pos + 512u) : chunk_e;
            int      cur_pd      = 0;
            uint32_t fn_name_tok = UINT32_MAX;
            uint32_t fn_lparen   = UINT32_MAX;
            uint32_t fn_rparen   = UINT32_MAX;
            uint16_t qflags      = 0;
            bool     saw_attr    = false;
            uint32_t sections    = 0u, section = 0u; // how many, and the string of the last one, or 0
            bool     has_type_bn = false;
            bool     early_ident = false; // see below
            bool     ok          = true;
            uint8_t  end_kind    = 0;
            uint32_t end_tok     = 0;
            uint8_t  prev_k31    = TK_EOF;

            for (uint32_t p = cur_pos; p < lim; p += 32u) {
                uint32_t pos = p + lane;
                bool in_r = (pos < lim);
                uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
                uint8_t kp = (uint8_t)__shfl_up_sync(0xFFFFFFFFu, (uint32_t)k0, 1);
                if (lane == 0) kp = prev_k31;
                uint8_t kn = (uint8_t)__shfl_down_sync(0xFFFFFFFFu, (uint32_t)k0, 1);
                if (lane == 31) kn = (pos + 1u < chunk_e) ? __ldg(kinds + pos + 1u) : TK_EOF;
                prev_k31 = (uint8_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)k0, 31);

                int delta = in_r ? ((k0 == TK_LPAREN) ? 1 : ((k0 == TK_RPAREN) ? -1 : 0)) : 0;
                int pfx = delta;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
                    if ((int)lane >= off) pfx += v;
                }
                int pd_after  = cur_pd + pfx;
                int pd_before = pd_after - delta;

                uint32_t end_mask = __ballot_sync(0xFFFFFFFFu, in_r && pd_before == 0 && (k0 == TK_SEMI || k0 == TK_LBRACE));
                uint32_t stop_lane = (end_mask != 0u) ? (uint32_t)(__ffs(end_mask) - 1) : 32u;
                bool active = in_r && (lane < stop_lane);

                bool reject = false;
                if (active) {
                    if (pd_before < 0) reject = true;
                    else if (pd_before == 0) {
                        if (k0 == TK_TYPEDEF || k0 == TK_ASSIGN || k0 == TK_COMMA ||
                            k0 == TK_LBRACK || k0 == TK_ASM || k0 == TK_STATIC_ASSERT) {
                            reject = true;
                        } else if (k0 == TK_LPAREN) {
                            if (kp == TK_IDENT) {
                                if (kn == TK_STAR) reject = true;
                            } else if (kp != TK_ATTRIBUTE && kp != TK_TYPEOF && kp != TK_ALIGNAS) {
                                reject = true;
                            }
                        }
                    } else {
                        if (k0 == TK_LBRACE || k0 == TK_RBRACE) reject = true;
                        else if (pd_before >= 2 && k0 == TK_IDENT && (kp == TK_LPAREN || kp == TK_COMMA)) { // else it is the name of a parameter of a parameter
                            uint64_t ah = __ldg(tvals + pos);
                            if (ah == H_ALIAS || ah == H_PALIAS ||
                                ah == H_MODE || ah == H_PMODE || ah == H_CLEANUP || ah == H_PCLEANUP ||
                                ah == H_CTOR || ah == H_PCTOR || ah == H_DTOR || ah == H_PDTOR ||
                                ah == decl_fnv1a_cstr("ms_abi") || ah == decl_fnv1a_cstr("__ms_abi__") ||
                                ah == decl_fnv1a_cstr("vector_size") || ah == decl_fnv1a_cstr("__vector_size__")) {
                                reject = true;
                            }
                        }
                    }
                }
                if (__ballot_sync(0xFFFFFFFFu, reject) != 0u) { ok = false; break; }
                const uint32_t named = __ballot_sync(0xFFFFFFFFu, active && pd_before >= 2 && k0 == TK_IDENT && (__ldg(tvals + pos) == H_SECTION || __ldg(tvals + pos) == H_PSECTION));
                if (named) {
                    const uint32_t at = p + (uint32_t)__ffs((int)named) - 1u;
                    sections += (uint32_t)__popc(named);
                    section = at + 3u < chunk_e && __ldg(kinds + at + 1u) == TK_LPAREN && __ldg(kinds + at + 2u) == TK_STR && __ldg(kinds + at + 3u) == TK_RPAREN ? at + 2u : 0u;
                }

                uint32_t flp_mask = __ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_LPAREN && kp == TK_IDENT);
                if (flp_mask != 0u) {
                    if (fn_lparen != UINT32_MAX || __popc(flp_mask) > 1) { ok = false; break; }
                    fn_lparen   = p + (uint32_t)(__ffs(flp_mask) - 1);
                    fn_name_tok = fn_lparen - 1u;
                }
                if (!has_type_bn) {
                    bool is_t = active && pd_before == 0 && (fn_name_tok == UINT32_MAX || pos < fn_name_tok) &&
                                (k0 == TK_STAR || k0 == TK_VOID || k0 == TK_BOOL || k0 == TK_CHAR_KW ||
                                 k0 == TK_SHORT || k0 == TK_INT_KW || k0 == TK_LONG || k0 == TK_FLOAT_KW ||
                                 k0 == TK_DOUBLE || k0 == TK_FLOAT32 || k0 == TK_FLOAT64 || k0 == TK_FLOAT32X ||
                                 k0 == TK_FLOAT64X || k0 == TK_SIGNED || k0 == TK_UNSIGNED || k0 == TK_STRUCT ||
                                 k0 == TK_UNION || k0 == TK_ENUM || k0 == TK_TYPEOF || k0 == TK_INT128 ||
                                 k0 == TK_BUILTIN_VA_LIST || (k0 == TK_IDENT && fn_name_tok != UINT32_MAX && pos < fn_name_tok));
                    if (__ballot_sync(0xFFFFFFFFu, is_t) != 0u) has_type_bn = true;
                    // Long attributes can put the name of the type into an earlier round than the name of the function
                    if (fn_name_tok != UINT32_MAX) has_type_bn |= early_ident;
                    else if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_IDENT && kn != TK_LPAREN) != 0u) early_ident = true;
                }
                if (fn_lparen != UINT32_MAX && fn_rparen == UINT32_MAX) {
                    uint32_t frp_mask = __ballot_sync(0xFFFFFFFFu, active && pos > fn_lparen && pd_after == 0 && k0 == TK_RPAREN);
                    if (frp_mask != 0u) fn_rparen = p + (uint32_t)(__ffs(frp_mask) - 1);
                }
                if (fn_rparen != UINT32_MAX) {
                    bool bad_after = active && pos > fn_rparen && pd_before == 0 &&
                                     k0 != TK_ATTRIBUTE && k0 != TK_EXTENSION && k0 != TK_NORETURN &&
                                     k0 != TK_INLINE && k0 != TK_LPAREN;
                    if (__ballot_sync(0xFFFFFFFFu, bad_after) != 0u) { ok = false; break; }
                }

                if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 &&
                                  (k0 == TK_STATIC || k0 == TK_EXTERN || k0 == TK_INLINE || k0 == TK_ATTRIBUTE)) != 0u) {
                    if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_STATIC) != 0u) qflags |= SF_STATIC;
                    if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_EXTERN) != 0u) qflags |= SF_EXTERN;
                    if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_INLINE) != 0u) qflags |= SF_INLINE;
                    if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_ATTRIBUTE) != 0u) saw_attr = true;
                }
                if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_NORETURN) != 0u) qflags |= SF_NORETURN;
                if (saw_attr) {
                    uint64_t ah = (active && pd_before >= 2 && k0 == TK_IDENT) ? __ldg(tvals + pos) : 0ULL;
                    if (__ballot_sync(0xFFFFFFFFu, ah == H_USED || ah == H_PUSED) != 0u)
                        qflags |= SF_USED;
                    if (__ballot_sync(0xFFFFFFFFu, ah == H_WEAK || ah == H_PWEAK) != 0u)
                        qflags |= SF_WEAK;
                    if (__ballot_sync(0xFFFFFFFFu, ah == H_ERROR || ah == H_PERROR) != 0u)
                        qflags |= SF_ERROR;
                    // Not in the parentheses of the parameters, where it is about a pointer to a function
                    if (__ballot_sync(0xFFFFFFFFu, pd_before == 2 && (ah == decl_fnv1a_cstr("noreturn") || ah == decl_fnv1a_cstr("__noreturn__"))) != 0u)
                        qflags |= SF_NORETURN;
                }

                if (end_mask != 0u) {
                    end_tok = p + stop_lane;
                    end_kind = (__ldg(kinds + end_tok) == TK_SEMI) ? 1 : 2;
                    break;
                }
                cur_pd = __shfl_sync(0xFFFFFFFFu, pd_after, 31);
            }

            if (ok && has_type_bn && end_kind != 0 && fn_name_tok != UINT32_MAX && fn_rparen != UINT32_MAX &&
                !(end_kind == 2 && sections && (sections > 1u || !section))) {
                uint32_t body_e = UINT32_MAX;
                uint32_t next_p = cur_pos;
                bool fn_ok = true;
                if (end_kind == 1) {
                    next_p = end_tok + 1u;
                } else {
                    body_e = (ts.d_match && ts.d_match[end_tok] != UINT32_MAX && ts.d_match[end_tok] < chunk_e)
                             ? ts.d_match[end_tok] : end_tok;
                    if (body_e <= end_tok) fn_ok = false;
                    else next_p = body_e + 1u;
                }
                if (fn_ok) {
                    if (lane == 0) {
                        out_items[n_out++] = { cur_pos, end_tok, fn_name_tok, body_e,
                                               ((uint32_t)PRE_FUNC << 24) | ((uint32_t)end_kind << 16) | (uint32_t)qflags, end_kind == 2 ? section : 0u };
                    }
                    cur_pos = next_p;
                    continue;
                }
            }
        }

        // 5b. A variable, with or without a value -> PRE_VAR
        if (fk != TK_TYPEDEF && fk != TK_ASM && fk != TK_HASH && fk != TK_EXTERN) {
            uint32_t name_tok = 0u, eq = 0u, semi_p = 0u, brackets = 0u;
            if (lane == 0 && try_match_var(ts, cur_pos, chunk_e, name_tok, eq, semi_p, brackets)) out_items[n_out++] = { cur_pos, semi_p, name_tok, eq, ((uint32_t)PRE_VAR << 24) | brackets, 0u };
            else semi_p = 0u;
            semi_p = __shfl_sync(0xFFFFFFFFu, semi_p, 0);
            if (semi_p != 0u) { cur_pos = semi_p + 1u; continue; }
        }

        // 6. Non-pre-scannable decl -> advance past it in O(1) via d_match and emit/coalesce PRE_SERIAL span!
        uint32_t span_end = chunk_e;
        if (lane == 0) {
            if (fk == TK_HASH) {
                // `#pragma pack(...)`: skip `#`, `pragma`, `pack`, `(...)`!
                uint32_t p = cur_pos + 1u;
                if (p + 2u < chunk_e && __ldg(kinds + p) == TK_IDENT &&
                    __ldg(kinds + p + 1u) == TK_IDENT && __ldg(kinds + p + 2u) == TK_LPAREN) {
                    p += 3u;
                    int pd = 1;
                    while (p < chunk_e && pd > 0) {
                        uint8_t ck = __ldg(kinds + p);
                        if (ck == TK_LPAREN) pd++;
                        else if (ck == TK_RPAREN) pd--;
                        p++;
                    }
                    span_end = p;
                }
            } else {
                uint32_t p = cur_pos;
                int pd = 0;
                bool params = false, old_style = false; // `int f(a, b) int a; char b; { ... }` goes on until its body
                while (p < chunk_e) {
                    uint8_t k = __ldg(kinds + p);
                    if (k == TK_LPAREN) { if (pd == 0) params = p > cur_pos && __ldg(kinds + p - 1u) == TK_IDENT; pd++; p++; continue; }
                    if (k == TK_RPAREN) {
                        if (pd > 0) pd--;
                        p++;
                        const uint8_t kn = p < chunk_e ? __ldg(kinds + p) : TK_EOF;
                        if (pd == 0 && params) old_style |= kn == TK_IDENT || kn == TK_INT_KW || kn == TK_CHAR_KW || kn == TK_SHORT || kn == TK_LONG || kn == TK_UNSIGNED || kn == TK_SIGNED || kn == TK_FLOAT_KW ||
                                                              kn == TK_DOUBLE || kn == TK_BOOL || kn == TK_VOID || kn == TK_STRUCT || kn == TK_UNION || kn == TK_ENUM || kn == TK_CONST || kn == TK_VOLATILE || kn == TK_REGISTER;
                        continue;
                    }
                    if (pd == 0 && k == TK_LBRACE) {
                        uint32_t rb = (ts.d_match && ts.d_match[p] != UINT32_MAX && ts.d_match[p] < chunk_e)
                                      ? ts.d_match[p] : UINT32_MAX;
                        if (rb == UINT32_MAX) { span_end = chunk_e; break; }
                        uint32_t pa = rb + 1u;
                        if (pa >= chunk_e) { span_end = chunk_e; break; }
                        uint8_t ka = __ldg(kinds + pa);
                        if (ka == TK_SEMI) { span_end = pa + 1u; break; }
                        if (ka == TK_STATIC || ka == TK_EXTERN || ka == TK_TYPEDEF || ka == TK_INLINE ||
                            ka == TK_STATIC_ASSERT || ka == TK_VOID || ka == TK_INT_KW || ka == TK_CHAR_KW ||
                            ka == TK_LONG || ka == TK_UNSIGNED || ka == TK_SIGNED || ka == TK_SHORT ||
                            ka == TK_BOOL || ka == TK_DOUBLE || ka == TK_FLOAT_KW || ka == TK_STRUCT ||
                            ka == TK_UNION || ka == TK_ENUM || ka == TK_HASH || ka == TK_ASM) {
                            span_end = pa; break;
                        }
                        p = pa;
                        continue;
                    }
                    if (pd == 0 && k == TK_SEMI) {
                        if (old_style || (p + 1u < chunk_e && __ldg(kinds + p + 1u) == TK_LBRACE)) { p++; continue; }
                        span_end = p + 1u; break;
                    }
                    p++;
                }
            }
        }
        span_end = __shfl_sync(0xFFFFFFFFu, span_end, 0);
        if (span_end <= cur_pos) span_end = chunk_e;
        if (fk != TK_HASH) emit_serial_span(cur_pos, span_end);
        else if (lane == 0) out_items[n_out++] = { cur_pos, span_end, 0u, 0u, (uint32_t)PRE_PRAGMA << 24, 0u };
        cur_pos = span_end;
    }
    if (lane == 0) out_cnt = n_out;
}

// Low-Register Zero-Spill Multi-Warp Pre-Scan Stream Executor (`CMD = 9`)!
// Processes ALL non-serial PreDeclItems (PRE_FUNC, PRE_FWD_TAG, PRE_STRUCT, PRE_TYPEDEF, PRE_EXTERN_VAR,
// PRE_ENUM, PRE_ADDRESSABLE, PRE_TOP_ASM) in ONE tight 32-lane warp loop! Coalesces PRE_FUNC batches across
// PRE_FWD_TAG & non-typedef PRE_STRUCT (disjoint tag_hash!), returning ONLY on PRE_SERIAL or TU end!
static __device__ __noinline__ void warp_exec_pre_stream(
    const TokenStreamSoA& ts,
    uint32_t tu_id,
    TuEnv& env,
    FuncJob* my_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t& io_n_jobs,
    WarpDeclSmem& ws,
    DeferredFuncDecl* deferred_arr,
    uint32_t* deferred_count,
    uint32_t max_deferred,
    DeferredStructDef* deferred_structs,
    uint32_t* deferred_struct_cnt,
    uint32_t max_deferred_structs,
    PreDeclItem* pre_items,
    const uint32_t* pre_first, // of each window: its first declaration, and how many are left
    const uint32_t* pre_cnts,
    uint32_t pre_end,
    uint32_t& io_pre_chunk,
    uint32_t& io_pre_idx,
    uint32_t& io_pre_cn,
    uint32_t& io_chunk_base,
    uint32_t& io_chunk_rem,
    uint32_t& io_dstr_base,
    uint32_t& io_dstr_rem,
    uint8_t&  io_cached_addr_vsec,
    uint32_t& io_n_decls,
    uint32_t lane,
    DeferredGlobalInit* inits,
    uint32_t* num_inits,
    uint32_t max_inits)
{
    uint32_t pc  = __shfl_sync(0xFFFFFFFFu, io_pre_chunk, 0);
    uint32_t pi  = __shfl_sync(0xFFFFFFFFu, io_pre_idx, 0);
    uint32_t pcn = __shfl_sync(0xFFFFFFFFu, io_pre_cn, 0);
    if (lane == 0) {
        ws.fb_n = 0u;
        ws.out_ok = 0u;
    }
    __syncwarp();

    auto flush_funcs = [&]() {
        uint32_t fbn = __shfl_sync(0xFFFFFFFFu, ws.fb_n, 0);
        if (fbn > 0u) {
            warp_flush_func_batch_inline(ts, tu_id, env, my_jobs, max_jobs_per_tu, io_n_jobs, ws,
                                         deferred_arr, deferred_count, max_deferred,
                                         io_chunk_base, io_chunk_rem, lane);
            __syncwarp();
        }
    };

    while (pc < pre_end) {
        while (pi < pcn) {
            PreDeclItem* base = pre_items + __ldg(pre_first + pc) + pi;
            uint32_t first_meta = __ldg(&base[0].meta);
            uint8_t pk = (uint8_t)(first_meta >> 24);

            if (pk == PRE_FUNC && __ldg(&base[0].extra)) { // in a section
                flush_funcs();
                if (lane == 0) {
                    ws.out_ok = 1u; ws.out_count = base[0].start_pos; ws.out_extra0 = base[0].aux1 + 1u;
                    io_pre_chunk = pc; io_pre_idx = pi + 1u; io_pre_cn = pcn;
                }
                return;
            }
            if (pk == PRE_SECTION) {
                if (lane == 0) {
                    const PreDeclItem it = base[0];
                    if (it.aux0 < env.max_syms) env.syms[it.aux0].section = tu_get_or_add_custom_sec(env, ts.d_src, __ldg(ts.d_off + it.extra) + 1u, __ldg(ts.d_len + it.extra) - 2u, true, false, false, 16u);
                }
                pi++;
                continue;
            }

            // Fast 32-lane coalesced PRE_FUNC batch load!
            if (pk == PRE_FUNC) {
                uint32_t fbn = __shfl_sync(0xFFFFFFFFu, ws.fb_n, 0);
                uint32_t avail = pcn - pi;
                uint32_t room  = 32u - fbn;
                uint32_t take  = (avail < room) ? avail : room;
                PreDeclItem my_it{};
                uint8_t my_k = 0u;
                if (lane < take) {
                    my_it = base[lane];
                    my_k  = (uint8_t)(my_it.meta >> 24);
                }
                uint32_t stop_m = __ballot_sync(0xFFFFFFFFu, lane >= take || my_k != PRE_FUNC || my_it.extra != 0u);
                uint32_t bn = (stop_m != 0u) ? (uint32_t)(__ffs(stop_m) - 1) : take;
                if (lane < bn) {
                    uint32_t dst = fbn + lane;
                    ws.fb_start[dst]  = my_it.start_pos;
                    ws.fb_end[dst]    = my_it.end_pos;
                    ws.fb_ntok[dst]   = my_it.aux0;
                    ws.fb_body_e[dst] = my_it.aux1;
                    ws.fb_meta[dst]   = my_it.meta & 0x00FFFFFFu;
                }
                if (lane == 0) {
                    ws.fb_n = fbn + bn;
                    io_n_decls += bn;
                }
                pi += bn;
                __syncwarp();
                if (fbn + bn == 32u) flush_funcs();
                continue;
            }

            // PRE_FWD_TAG: ONLY touches env.tag_hash -> keep PRE_FUNC batch open!
            if (pk == PRE_FWD_TAG) {
                if (lane == 0) {
                    const PreDeclItem it = base[0];
                    uint8_t fk = (uint8_t)it.start_pos;
                    uint32_t tt = it.aux0;
                    uint64_t h = __ldg(ts.d_val + tt);
                    uint32_t o = __ldg(ts.d_off + tt);
                    uint32_t l = __ldg(ts.d_len + tt);
                    uint32_t tid = 0;
                    if (!tu_lookup_tag_tid(env, ts.d_src, h, ts.d_src + o, l, tid)) {
                        TypeRec tr{};
                        tr.kind = (fk == TK_ENUM) ? TY_ENUM : ((fk == TK_UNION) ? TY_UNION : TY_STRUCT);
                        tr.is_complete = (fk == TK_ENUM) ? 1 : 0;
                        tr.align = (fk == TK_ENUM) ? 4 : 1;
                        tr.size  = (fk == TK_ENUM) ? 4 : 0;
                        tid = tu_alloc_type(env, tr);
                        SymRec sr{};
                        sr.name_hash = h; sr.name_off = o; sr.name_len = l;
                        sr.type_id = tid; sr.kind = SYM_TAG; sr.is_defined = (fk == TK_ENUM) ? 1 : 0;
                        tu_add_sym(env, env.tag_hash, sr);
                    }
                    io_n_decls++;
                }
                pi++;
                continue;
            }

            // PRE_STRUCT: NEVER references function names (only tag_hash / typedefs) -> keep PRE_FUNC batch open!
            if (pk == PRE_STRUCT) {
                uint32_t sub = (first_meta >> 16) & 0xFFu;
                bool is_td = (sub & 4u) != 0u;
                uint32_t fb_s = 0u, fb_e = 0u;
                bool in_order = false; // the name in a sizeof is no type
                if (sub & 16u) {
                    for (uint32_t p = __ldg(&base[0].end_pos) + 1u + lane, rb = __ldg(&base[0].aux0); p < rb; p += 32u) {
                        if (struct_token_order(ts.d_kind, p, rb) != 1u) continue;
                        bool tag;
                        const uint32_t n = sizeof_type_name(ts.d_kind, p, tag);
                        if (n == UINT32_MAX || tag) continue;
                        const int32_t s = tu_find_sym_ro(env, ts.d_src, env.sym_hash, __ldg(ts.d_val + n), ts.d_src + __ldg(ts.d_off + n), __ldg(ts.d_len + n));
                        in_order |= s < 0 || env.syms[s].kind != SYM_TYPEDEF;
                    }
                    in_order = __ballot_sync(0xFFFFFFFFu, in_order) != 0u;
                }
                if (lane == 0) {
                    const PreDeclItem it = base[0];
                    bool is_u     = (sub & 1u) != 0u;
                    bool has_tag  = (sub & 2u) != 0u;
                    bool has_attr = (sub & 8u) != 0u;
                    uint16_t sf = 0u, sa = 0u;
                    if (has_attr) {
                        uint32_t attr_lim = is_td ? it.aux1 : it.extra;
                        TokCursor ac{&ts, it.aux0 + 1u, attr_lim, nullptr};
                        skip_gnu_attrs(ac, env, sf, sa);
                    }
                    uint32_t tid = 0u;
                    if (has_tag) {
                        uint32_t tt = is_td ? it.extra : it.aux1;
                        uint64_t th = __ldg(ts.d_val + tt);
                        uint32_t to = __ldg(ts.d_off + tt);
                        uint32_t tl = __ldg(ts.d_len + tt);
                        if (!tu_lookup_tag_tid(env, ts.d_src, th, ts.d_src + to, tl, tid)) {
                            TypeRec tr{};
                            tr.kind = is_u ? TY_UNION : TY_STRUCT;
                            tr.is_complete = 0; tr.align = 1; tr.size = 0;
                            tid = tu_alloc_type(env, tr);
                            SymRec sr{};
                            sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
                            sr.type_id = tid; sr.kind = SYM_TAG; sr.is_defined = 0;
                            tu_add_sym(env, env.tag_hash, sr);
                        }
                    } else {
                        TypeRec tr{};
                        tr.kind = is_u ? TY_UNION : TY_STRUCT;
                        tr.is_complete = 0; tr.align = 1; tr.size = 0;
                        tid = tu_alloc_type(env, tr);
                    }
                    bool did_def = false;
                    if (deferred_structs && deferred_struct_cnt && !in_order && !env.types[tid].is_complete && env.types[tid].base == 0u) {
                        if (io_dstr_rem == 0u) {
                            uint32_t b = atomicAdd(deferred_struct_cnt, 32u);
                            if (b < max_deferred_structs) {
                                io_dstr_base = b;
                                io_dstr_rem  = (b + 32u <= max_deferred_structs) ? 32u : (max_deferred_structs - b);
                            }
                        }
                        if (io_dstr_rem > 0u) {
                            uint32_t ds_idx = io_dstr_base++;
                            io_dstr_rem--;
                            deferred_structs[ds_idx] = {
                                tu_id, tid, it.end_pos, it.aux0, sf, sa,
                                is_u ? (uint8_t)1 : (uint8_t)0, 0, (sub & 16u) ? STRUCT_WAITS : (uint8_t)0, env.pack_align
                            };
                            env.types[tid].base = ds_idx + 1u;
                            if (sub & 32u) claim_inner_tags(ts, env, it.end_pos, it.aux0, ds_idx);
                            did_def = true;
                        }
                    }
                    if (did_def) {
                        if (is_td) {
                            uint32_t np = it.aux1;
                            uint64_t nh = __ldg(ts.d_val + np);
                            uint32_t no = __ldg(ts.d_off + np);
                            uint32_t nl = __ldg(ts.d_len + np);
                            int32_t ex = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                            if (ex < 0) {
                                SymRec sr{};
                                sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                sr.type_id = tid; sr.kind = SYM_TYPEDEF; sr.is_defined = 1;
                                tu_add_sym(env, env.sym_hash, sr);
                            } else {
                                env.syms[ex].type_id = tid;
                                tu_hot_update_sym(env, nh, nl, ex, SYM_TYPEDEF, tid);
                            }
                        }
                        io_n_decls++;
                    } else {
                        fb_s = it.start_pos;
                        if (is_td) { fb_e = it.aux1 + 1u; while (__ldg(ts.d_kind + fb_e) != TK_SEMI) fb_e++; fb_e++; }
                        else fb_e = it.extra;
                    }
                }
                pi++;
                fb_e = __shfl_sync(0xFFFFFFFFu, fb_e, 0);
                if (fb_e != 0u) {
                    flush_funcs();
                    if (lane == 0) {
                        ws.out_ok = 1u; ws.out_count = fb_s; ws.out_extra0 = fb_e;
                        io_pre_chunk = pc; io_pre_idx = pi; io_pre_cn = pcn;
                    }
                    return;
                }
                continue;
            }

            if (pk == PRE_ASSERT) {
                if (lane == 0 && inits) queue_assert(inits, num_inits, max_inits, tu_id, base[0].start_pos + 1u, base[0].end_pos);
                pi++;
                continue;
            }

            if (pk == PRE_VAR && inits) {
                const uint32_t brackets = first_meta & 3u;
                uint32_t len = 0u, fb_s = 0u, fb_e = 0u;
                if (brackets == 1u) len = warp_string_length(ts, __ldg(&base[0].aux1) + 1u, __ldg(&base[0].end_pos), lane);
                if (brackets == 2u) len = warp_count_elements(ts, __ldg(&base[0].aux1) + 1u, __ldg(&base[0].end_pos) - 1u, lane);
                if (lane == 0) {
                    const PreDeclItem it = base[0];
                    if (declare_var(ts, tu_id, env, it, len, inits, num_inits, max_inits)) io_n_decls++;
                    else { fb_s = it.start_pos; fb_e = it.end_pos + 1u; }
                }
                pi++;
                fb_e = __shfl_sync(0xFFFFFFFFu, fb_e, 0);
                if (fb_e != 0u) {
                    flush_funcs();
                    if (lane == 0) {
                        ws.out_ok = 1u; ws.out_count = fb_s; ws.out_extra0 = fb_e;
                        io_pre_chunk = pc; io_pre_idx = pi; io_pre_cn = pcn;
                    }
                    return;
                }
                continue;
            }

            // PRE_ENUM, PRE_TYPEDEF, PRE_EXTERN_VAR NEVER look up function names -> keep PRE_FUNC batch open for full 32-lane MLP!
            if (pk == PRE_ENUM && (first_meta >> 18 & 3u)) { // only the general way knows these
                flush_funcs();
                if (lane == 0) {
                    ws.out_ok = 1u; ws.out_count = base[0].start_pos - (base[0].aux0 != UINT32_MAX ? 2u : 1u) - (first_meta >> 18 & 1u); ws.out_extra0 = base[0].extra;
                    io_pre_chunk = pc; io_pre_idx = pi + 1u; io_pre_cn = pcn;
                }
                return;
            }
            if (pk == PRE_ENUM) {
                uint32_t lb   = __ldg(&base[0].start_pos);
                uint32_t rb   = __ldg(&base[0].end_pos);
                uint32_t ttok = __ldg(&base[0].aux0);
                bool is_expr  = ((first_meta >> 16) & 1u) != 0u;
                exec_fast_enum_warp_dev(ts, env, lb, rb, ttok, is_expr, lane, ((first_meta >> 16) & 2u) != 0u);
                if (lane == 0) io_n_decls++;
                pi++;
                continue;
            }

            if (pk == PRE_TYPEDEF || pk == PRE_EXTERN_VAR) {
                uint32_t fb_s = 0u, fb_e = 0u;
                if (lane == 0) {
                    const PreDeclItem it = base[0];
                    if (pk == PRE_TYPEDEF) {
                        if (!(it.meta & PRE_ALIGNED) && try_exec_fast_typedef_dev(ts, env, it.start_pos, it.end_pos)) io_n_decls++;
                        else { fb_s = it.start_pos; fb_e = it.extra; }
                    } else {
                        if (try_exec_fast_extern_var_dev(ts, env, it)) io_n_decls++;
                        else { // for a name of a list, all of it: that declares some names again, which changes nothing
                            fb_s = it.start_pos; fb_e = it.end_pos + 1u;
                            while (it.aux0 && __ldg(ts.d_kind + fb_e - 1u) != TK_SEMI) fb_e++;
                        }
                    }
                }
                pi++;
                fb_e = __shfl_sync(0xFFFFFFFFu, fb_e, 0);
                if (fb_e != 0u) {
                    flush_funcs();
                    if (lane == 0) {
                        ws.out_ok = 1u; ws.out_count = fb_s; ws.out_extra0 = fb_e;
                        io_pre_chunk = pc; io_pre_idx = pi; io_pre_cn = pcn;
                    }
                    return;
                }
                continue;
            }

            // Plain text of asm outside of functions: only its place is decided here, because it depends on all before it.
            // k_top_asm_copy writes the text. The first ones get an entry each, all others follow the last one, 32 at a time.
            if (pk == PRE_TOP_ASM && (first_meta & TOP_ASM_PLAIN) && env.asm_text) {
                uint32_t mode = 0u, used = 0u; // 1: an own entry, 2: behind the last one, 0: there is something between
                if (lane == 0) { used = env.asm_text_used; mode = env.num_top_asms < MAX_TOP_ASMS ? 1u : tu_top_asm_joins(env) ? 2u : 0u; }
                mode = __shfl_sync(0xFFFFFFFFu, mode, 0);
                used = __shfl_sync(0xFFFFFFFFu, used, 0);
                if (mode != 0u) {
                    const uint32_t take = mode == 1u ? 1u : std::min(32u, pcn - pi);
                    const bool plain = lane < take && (base[lane].meta >> 24) == PRE_TOP_ASM && (base[lane].meta & TOP_ASM_PLAIN);
                    const uint32_t stop = __ballot_sync(0xFFFFFFFFu, !plain), n = stop ? (uint32_t)__ffs((int)stop) - 1u : 32u;
                    uint32_t sum = lane < n ? base[lane].extra + 1u : 0u; // and a newline
                    const uint32_t mine = sum;
                    for (uint32_t d = 1u; d < 32u; d *= 2u) { const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, sum, d); if (lane >= d) sum += up; }
                    const uint32_t from = mode == 1u ? used : used - 1u, total = __shfl_sync(0xFFFFFFFFu, sum, 31);
                    const bool fits = from + total + 1u <= env.asm_text_cap;
                    if (lane < n && fits) { base[lane].extra = from + sum - mine; base[lane].meta |= TOP_ASM_COPY; }
                    __syncwarp();
                    if (lane == 0) {
                        env.asm_text_used = from + total + 1u; // counts on if it doesn't fit
                        if (fits) { env.asm_text[from + total] = '\0'; tu_add_top_asm(env, from, total); }
                        io_n_decls += n;
                    }
                    pi += n;
                    continue;
                }
            }

            // Remaining kinds (`PRE_ADDRESSABLE`, `PRE_TOP_ASM`, `PRE_EXTERN_TYPEOF`, `PRE_SERIAL`) MAY look up functions -> flush pending PRE_FUNC batch first!
            flush_funcs();

            if (pk == PRE_ADDRESSABLE || pk == PRE_TOP_ASM || pk == PRE_EXTERN_TYPEOF) {
                uint32_t fb_s = 0u, fb_e = 0u;
                if (lane == 0) {
                    const PreDeclItem it = base[0];
                    if (pk == PRE_ADDRESSABLE) {
                        if (try_exec_addressable_dev(ts, env, it.start_pos, it.end_pos, it.aux0, io_cached_addr_vsec)) io_n_decls++;
                        else { fb_s = it.aux1; fb_e = it.extra; }
                    } else if (pk == PRE_EXTERN_TYPEOF) {
                        const uint32_t idt = it.aux0, nt = idt + 2u; // of, name
                        const uint64_t nh = __ldg(ts.d_val + nt);
                        const uint32_t no = __ldg(ts.d_off + nt), nl = __ldg(ts.d_len + nt);
                        const int32_t of = tu_find_sym(env, ts.d_src, env.sym_hash,
                                                       __ldg(ts.d_val + idt), ts.d_src + __ldg(ts.d_off + idt), __ldg(ts.d_len + idt));
                        const int32_t sid = of < 0 ? -1 : tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                        // A function whose type nobody needed so far: the new name gets its declaration, too
                        const bool open = of >= 0 && env.syms[of].kind == SYM_FUNC && env.syms[of].type_id == UINT32_MAX;
                        if (of >= 0 && (sid == of || (sid >= 0 && env.syms[sid].kind == SYM_FUNC && (open || env.types[env.syms[of].type_id].kind == TY_FUNC)))) io_n_decls++; // says nothing new
                        else if (of >= 0 && sid < 0 && (env.syms[of].kind == SYM_FUNC || ((env.syms[of].kind == SYM_VAR || env.syms[of].kind == SYM_TYPEDEF) && env.types[env.syms[of].type_id].is_complete)) &&
                                 !env.syms[of].is_tls && (!open || (deferred_arr && io_chunk_rem > 0u))) {
                            SymRec sr{};
                            sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                            sr.type_id = env.syms[of].type_id;
                            sr.kind = open || env.types[sr.type_id].kind == TY_FUNC ? SYM_FUNC : SYM_VAR;
                            sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
                            if (open) sr.val = (int64_t)io_chunk_base;
                            const int32_t ns = tu_add_sym(env, env.sym_hash, sr);
                            if (open) {
                                DeferredFuncDecl df = deferred_arr[(uint32_t)env.syms[of].val];
                                df.sym_id = (uint32_t)ns; df.job_slot = UINT32_MAX; df.is_def = 0; df.skip = ns < 0;
                                deferred_arr[io_chunk_base++] = df;
                                io_chunk_rem--;
                            }
                            io_n_decls++;
                        } else { fb_s = it.start_pos; fb_e = it.end_pos; }
                    } else { // PRE_TOP_ASM
                        io_n_decls++; // compiled below, by all lanes
                    }
                }
                if (pk == PRE_TOP_ASM) exec_top_asm_fast_dev(ts, env, base[0].aux0, base[0].aux1, true);
                pi++;
                fb_e = __shfl_sync(0xFFFFFFFFu, fb_e, 0);
                if (fb_e != 0u) {
                    if (lane == 0) {
                        ws.out_ok = 1u; ws.out_count = fb_s; ws.out_extra0 = fb_e;
                        io_pre_chunk = pc; io_pre_idx = pi; io_pre_cn = pcn;
                    }
                    return;
                }
                continue;
            }

            // PRE_SERIAL -> return exact serial span [start_pos, end_pos) to serial loop!
            if (lane == 0) {
                const PreDeclItem it = base[0];
                ws.out_ok     = 1u;
                ws.out_count  = it.start_pos;
                ws.out_extra0 = it.end_pos;
                io_pre_chunk  = pc;
                io_pre_idx    = pi + 1u;
                io_pre_cn     = pcn;
            }
            return;
        }
        pc++;
        pi = 0u;
        pcn = (pc < pre_end) ? __ldg(pre_cnts + pc) : 0u;
    }

    flush_funcs();
    if (lane == 0) {
        ws.out_ok    = 0u;
        io_pre_chunk = pc;
        io_pre_idx   = 0u;
        io_pre_cn    = 0u;
    }
}

// 32-thread Warp-Cooperative Phase 3A Decl Pass (called from k_decl_pass<<<workers, 32>>>)
// Supports both normal 1-warp TUs AND Multi-Warp Pre-Scanned Giant TUs (32-at-a-time coalesced PRE_FUNC replay!)
__device__ inline void run_tu_decl_pass_dev_warp(
    const TokenStreamSoA& ts,
    TuDesc& td,
    TuEnv& env,
    FuncJob* my_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t& out_num_jobs,
    DeclScratch* dscr,
    uint32_t init_num_jobs,
    WarpDeclSmem& ws,
    DeferredFuncDecl* deferred_arr,
    uint32_t* deferred_count,
    uint32_t max_deferred,
    DeferredStructDef* deferred_structs = nullptr,
    uint32_t* deferred_struct_cnt = nullptr,
    uint32_t max_deferred_structs = 0,
    DeferredGlobalInit* deferred_inits = nullptr,
    uint32_t* deferred_init_cnt = nullptr,
    uint32_t max_deferred_inits = 0,
    uint32_t* out_3a_stats = nullptr,
    PreDeclItem* pre_items = nullptr,
    const uint32_t* pre_first = nullptr, // see warp_exec_pre_stream(). The windows of the file are [pre_begin, pre_end)
    const uint32_t* pre_cnts = nullptr,
    uint32_t pre_begin = 0u, uint32_t pre_end = 0u)
{
    uint32_t lane = threadIdx.x;
    TokCursor cur{};
    uint32_t n_jobs = init_num_jobs;
    uint64_t clk_scan = 0ULL;
    uint32_t n_breaks = 0u;
    uint32_t n_decls_tot = 0u;

    // Contiguous 32-slot per-TU deferred chunk allocators (cuts L2 atomic contention 32x on all cores)
    uint32_t def_chunk_base = 0;
    uint32_t def_chunk_rem  = 0;
    uint32_t dstr_chunk_base = 0;
    uint32_t dstr_chunk_rem  = 0;

    // Multi-Warp Giant-TU Replay cursor (active when pre_items != nullptr!)
    bool     use_pre   = (pre_items != nullptr && pre_cnts != nullptr);
    uint32_t pre_chunk = pre_begin;
    uint32_t pre_idx   = 0u;
    uint32_t pre_cn    = use_pre && pre_begin < pre_end ? pre_cnts[pre_begin] : 0u;
    uint8_t  cached_addr_vsec = 0u;

    if (lane == 0) {
        if (env.num_types < TID_FIRST_CUSTOM) tu_init_builtin_types(env);
        if (dscr) {
            dscr->init(deferred_arr, deferred_structs, deferred_struct_cnt, max_deferred_structs, td.tu_id);
        }
        cur = TokCursor{&ts, td.tok_start, use_pre ? td.tok_start : (td.tok_start + td.tok_count), dscr};
        ws.cmd             = 0u;
        ws.fb_n            = 0u;
        ws.state           = 0u;
        ws.st_in_decl_list = 0u;
        ws.st_skip_defer   = use_pre ? 1u : 0u;
    }

    while (true) {
        if (lane == 0) {
            uint32_t prev_cmd = ws.cmd;
            ws.cmd = 0;

            // State 3: Resume after 32-lane multi-decl warp scanner + inline batch flusher (`CMD = 5`)!
            if (ws.state == 3u) {
                ws.state = 0u;
                cur.pos = ws.out_count;
                ws.st_skip_defer = 1u; // next decl at cur.pos is guaranteed non-batchable -> go straight to serial!
            }
            // State 6: Resume after low-register Multi-Warp Pre-Scan Stream Executor (`CMD = 9`)!
            else if (ws.state == 6u) {
                ws.state = 0u;
                if (ws.out_ok == 0u) {
                    ws.cmd = 0u;
                    goto tu_done_w;
                }
                cur.pos = ws.out_count;
                cur.end = ws.out_extra0;
                ws.st_skip_defer = 1u;
                n_breaks++;
            }
            // State 5: Resume after 32-lane flat incomplete-array counter (`CMD = 8`) -> enqueue DeferredGlobalInit!
            else if (ws.state == 5u) {
                uint32_t cnt = 1u;
                if (ws.out_ok != 0u) {
                    cnt = ws.out_count ? ws.out_count : 1u;
                } else {
                    cur.pos = ws.st_lbrace;
                    cnt = count_init_array_len(cur, env, env.types[ws.st_decl_tid].base);
                }
                uint32_t etid = env.types[ws.st_decl_tid].base;
                ws.st_decl_tid = tu_make_array(env, etid, cnt, true);
                env.syms[ws.st_sid].type_id = ws.st_decl_tid;
                tu_hot_update_sym(env, env.syms[ws.st_sid].name_hash, env.syms[ws.st_sid].name_len, ws.st_sid, SYM_VAR, ws.st_decl_tid);
                ws.st_sz = env.types[ws.st_decl_tid].size ? env.types[ws.st_decl_tid].size : 8u;
                ws.st_doff = tu_alloc_data(env, ws.st_sz, ws.st_al);
                uint32_t di = (deferred_inits && deferred_init_cnt) ? atomicAdd(deferred_init_cnt, 1u) : max_deferred_inits;
                if (di < max_deferred_inits) {
                    deferred_inits[di] = { td.tu_id, (uint32_t)ws.st_sid, ws.st_decl_tid, ws.st_doff, ws.st_sz, ws.st_al, ws.st_lbrace, ws.st_rbrace, ws.st_vsec, {0,0,0} };
                    cur.pos = ws.st_rbrace + 1u;
                } else {
                    cur.pos = ws.st_lbrace;
                    emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                    ws.cmd = 4; ws.p0 = ws.st_lbrace; ws.p1 = cur.pos;
                    ws.state = 2u;
                    goto dispatch_warp;
                }
                env.syms[ws.st_sid].linkage = (ws.st_dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                env.syms[ws.st_sid].section = ws.st_vsec;
                env.syms[ws.st_sid].val = (int64_t)ws.st_doff;
                env.syms[ws.st_sid].is_defined = 1;
                tu_upsert_cdata_item(env, (uint32_t)ws.st_sid, ws.st_doff, ws.st_sz, ws.st_al, ws.st_vsec);
                ws.state = 0u;
                ws.st_in_decl_list = cur.match(TK_COMMA) ? 1u : 0u;
                if (!ws.st_in_decl_list) {
                    cur.match(TK_SEMI);
                    if (cur.pos == ws.st_start_pos) cur.pos++;
                }
            }
            // State 4: Stepping through fields of a giant TY_STRUCT (e.g. twinvqdec.c `tab` with huge int16_t[] members!)
            else if (ws.state == 4u) {
                if (prev_cmd != 0) {
                    if (ws.out_ok != 0u) {
                        cur.pos = ws.gs_cur_rb + 1u;
                    } else {
                        ws.gs_pure_lit = 0u;
                        cur.pos = ws.gs_cur_lb;
                        emit_global_init(cur, env, ws.gs_cur_foff, ws.gs_cur_ftid, 1, ws.st_vsec);
                    }
                    ws.gs_fidx++;
                    if (!cur.match(TK_COMMA)) cur.pos = ws.gs_end_rb;
                }
                while (cur.pos < ws.gs_end_rb && cur.kind() != TK_RBRACE && (ws.gs_fidx < ws.gs_nfields || cur.kind() == TK_DOT)) {
                    if (cur.kind() == TK_DOT || (cur.kind() == TK_IDENT && cur.kind(1) == TK_COLON)) { // .field = value, or field: value
                        if (cur.kind(1) == TK_IDENT && cur.kind(2) == TK_ASSIGN) {
                            uint64_t fh = cur.tok_val(1);
                            uint32_t fl = cur.tok_len(1);
                            uint32_t found = ws.gs_nfields;
                            for (uint32_t k = 0; k < ws.gs_nfields; k++) {
                                const FieldRec& cf = env.fields[ws.gs_fstart + k];
                                if (cf.name_hash == fh && cf.name_len == fl) { found = k; break; }
                            }
                            if (found < ws.gs_nfields) {
                                go_to_field(cur, env, ws, found);
                                cur.pos += 3u;
                            } else {
                                ws.gs_pure_lit = 0u;
                                cur.pos = ws.st_lbrace;
                                emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                                break;
                            }
                        } else {
                            ws.gs_pure_lit = 0u;
                            cur.pos = ws.st_lbrace;
                            emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                            break;
                        }
                    }
                    while (ws.gs_fidx < ws.gs_nfields && field_is_padding(env.fields[ws.gs_fstart + ws.gs_fidx])) ws.gs_fidx++;
                    if (ws.gs_fidx >= ws.gs_nfields) break;
                    const FieldRec& f = env.fields[ws.gs_fstart + ws.gs_fidx];
                    const TypeRec& ft = env.types[f.type_id];
                    uint32_t flb = cur.pos;
                    uint32_t frb = (cur.kind() == TK_LBRACE && ts.d_match && ts.d_match[flb] != UINT32_MAX && ts.d_match[flb] < ws.gs_end_rb)
                                   ? ts.d_match[flb] : UINT32_MAX;
                    if (ft.kind == TY_ARRAY && frb != UINT32_MAX && frb > flb + 64u) {
                        const TypeRec& et = env.types[ft.base];
                        if ((ty_is_int(et) || ty_is_float(et)) &&
                            (et.size == 1 || et.size == 2 || et.size == 4 || et.size == 8 || et.size == 16)) {
                            ws.gs_cur_lb = flb; ws.gs_cur_rb = frb;
                            ws.gs_cur_foff = ws.st_doff + f.offset; ws.gs_cur_ftid = f.type_id;
                            ws.cmd = 1; ws.p0 = flb; ws.p1 = frb; ws.p2 = ws.gs_cur_foff;
                            ws.p3 = ft.is_complete ? ft.array_len : UINT32_MAX;
                            ws.p4 = et.size; ws.p5 = et.kind;
                            ws.out_ok = 0; ws.out_count = 0;
                            goto dispatch_warp;
                        } else if (et.kind == TY_ARRAY && et.is_complete && et.array_len > 0) {
                            const TypeRec& st2 = env.types[et.base];
                            if ((ty_is_int(st2) || ty_is_float(st2)) &&
                                (st2.size == 1 || st2.size == 2 || st2.size == 4 || st2.size == 8)) {
                                ws.gs_cur_lb = flb; ws.gs_cur_rb = frb;
                                ws.gs_cur_foff = ws.st_doff + f.offset; ws.gs_cur_ftid = f.type_id;
                                ws.cmd = 2; ws.is_2d = 1; ws.nfields = et.array_len; ws.fsz[0] = (uint8_t)st2.size;
                                ws.p0 = flb; ws.p1 = frb; ws.p2 = ws.gs_cur_foff;
                                ws.p3 = ft.is_complete ? ft.array_len : UINT32_MAX;
                                ws.p4 = et.size; ws.p5 = st2.kind;
                                ws.out_ok = 0; ws.out_count = 0;
                                goto dispatch_warp;
                            }
                        }
                    }
                    ws.gs_pure_lit = 0u;
                    emit_global_field_init(cur, env, ws.st_doff, f, 1, ws.st_vsec, nullptr);
                    ws.gs_fidx++;
                    if (!cur.match(TK_COMMA)) break;
                }
                cur.pos = ws.gs_end_rb + 1u;
                if (!ws.gs_pure_lit && cur.pos > ws.st_lbrace + 64u) {
                    ws.cmd = 4; ws.p0 = ws.st_lbrace; ws.p1 = cur.pos;
                    ws.state = 2u;
                    goto dispatch_warp;
                }
                env.syms[ws.st_sid].linkage = (ws.st_dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                env.syms[ws.st_sid].section = ws.st_vsec;
                env.syms[ws.st_sid].val = (int64_t)ws.st_doff;
                env.syms[ws.st_sid].is_defined = 1;
                tu_upsert_cdata_item(env, (uint32_t)ws.st_sid, ws.st_doff, ws.st_sz, ws.st_al, ws.st_vsec);
                ws.state = 0u;
                ws.st_in_decl_list = cur.match(TK_COMMA) ? 1u : 0u;
                if (!ws.st_in_decl_list) {
                    cur.match(TK_SEMI);
                    if (cur.pos == ws.st_start_pos) cur.pos++;
                }
            }
            // Resume from warp-parallel array initializer (state == 1) or warp ref_scan (state == 2)
            else if (ws.state == 1u) {
                bool handled = false;
                if (ws.out_ok != 0u) {
                    if (ws.st_is_incomp) {
                        uint32_t cnt = ws.out_count ? ws.out_count : 1u;
                        uint32_t etid = env.types[ws.st_decl_tid].base;
                        ws.st_decl_tid = tu_make_array(env, etid, cnt, true);
                        env.syms[ws.st_sid].type_id = ws.st_decl_tid;
                        tu_hot_update_sym(env, env.syms[ws.st_sid].name_hash, env.syms[ws.st_sid].name_len, ws.st_sid, SYM_VAR, ws.st_decl_tid);
                        ws.st_sz = env.types[ws.st_decl_tid].size ? env.types[ws.st_decl_tid].size : 8u;
                        if (prev_cmd == 6) {
                            // CMD=6 already called tu_alloc_data before running parallel emit_global_init!
                            ws.st_doff = ws.p2;
                        } else {
                            uint32_t padded = (ws.st_sz + ws.st_al - 1u) & ~(ws.st_al - 1u);
                            if (padded == 0) padded = ws.st_al;
                            if (ws.st_doff + padded <= env.data_cap) env.data_size = ws.st_doff + padded;
                        }
                    }
                    cur.pos = ws.st_rbrace + 1u;
                    // For general braced arrays (`CMD=6`), run 32-lane ref_scan so all symbol refs get `is_referenced = 1`!
                    if (prev_cmd == 6 && cur.pos > ws.st_lbrace + 64u) {
                        ws.cmd = 4; ws.p0 = ws.st_lbrace; ws.p1 = cur.pos;
                        ws.state = 2u;
                        goto dispatch_warp;
                    }
                    handled = true;
                } else if (!ws.st_tried_expr && prev_cmd == 1 && ws.p4 > 0 && ws.p4 <= 8 &&
                           ty_is_int(env.types[env.types[ws.st_decl_tid].base])) {
                    ws.st_tried_expr = 1u;
                    ws.cmd = 3;
                    ws.out_ok = 0;
                    ws.out_count = 0;
                    goto dispatch_warp;
                } else if (!ws.st_tried_expr && prev_cmd == 2) {
                    // Failed flat 2D/3D/struct fast-path (e.g. plane8_lut `1U << plane`) -> try general 32-lane braced array!
                    uint8_t fk1 = __ldg(ts.d_kind + ws.st_lbrace + 1u);
                    uint32_t etid = env.types[ws.st_decl_tid].base;
                    if ((fk1 == TK_LBRACE || fk1 == TK_LBRACK) && env.types[etid].size > 0) {
                        ws.st_tried_expr = 1u;
                        ws.cmd = 6;
                        ws.p0 = ws.st_lbrace; ws.p1 = ws.st_rbrace; ws.p2 = ws.st_doff;
                        ws.p3 = ws.st_is_incomp ? UINT32_MAX : env.types[ws.st_decl_tid].array_len;
                        ws.p4 = env.types[etid].size;
                        ws.p5 = etid;
                        ws.out_ok = 0; ws.out_count = 0;
                        goto dispatch_warp;
                    }
                }

                if (!handled) {
                    cur.pos = ws.st_lbrace;
                    if (ws.st_is_incomp) {
                        uint32_t cnt = count_init_array_len(cur, env, env.types[ws.st_decl_tid].base);
                        ws.st_decl_tid = tu_make_array(env, env.types[ws.st_decl_tid].base, cnt, true);
                        env.syms[ws.st_sid].type_id = ws.st_decl_tid;
                        tu_hot_update_sym(env, env.syms[ws.st_sid].name_hash, env.syms[ws.st_sid].name_len, ws.st_sid, SYM_VAR, ws.st_decl_tid);
                        ws.st_sz = env.types[ws.st_decl_tid].size ? env.types[ws.st_decl_tid].size : 8u;
                        ws.st_doff = tu_alloc_data(env, ws.st_sz, ws.st_al);
                    }
                    uint32_t gi_start = cur.pos;
                    emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                    if (cur.pos > gi_start + 64u) {
                        ws.cmd = 4;
                        ws.p0 = gi_start;
                        ws.p1 = cur.pos;
                        ws.state = 2u;
                        goto dispatch_warp;
                    } else {
                        uint64_t last_ref_h = 0;
                        const uint8_t* tkinds = ts.d_kind;
                        for (uint32_t gp = gi_start; gp < cur.pos; gp++) {
                            if (__ldg(tkinds + gp) == TK_IDENT &&
                                (gp == gi_start || (__ldg(tkinds + gp - 1) != TK_DOT && __ldg(tkinds + gp - 1) != TK_ARROW))) {
                                uint64_t rh = __ldg(ts.d_val + gp);
                                if (rh == last_ref_h) continue;
                                last_ref_h = rh;
                                int32_t rsid = tu_find_sym(env, ts.d_src, env.sym_hash,
                                                           rh, ts.d_src + __ldg(ts.d_off + gp), __ldg(ts.d_len + gp));
                                if (rsid >= 0) env.syms[rsid].is_referenced = 1;
                            }
                        }
                    }
                }
                env.syms[ws.st_sid].linkage = (ws.st_dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                env.syms[ws.st_sid].section = ws.st_vsec;
                env.syms[ws.st_sid].val = (int64_t)ws.st_doff;
                env.syms[ws.st_sid].is_defined = 1;
                tu_upsert_cdata_item(env, (uint32_t)ws.st_sid, ws.st_doff, ws.st_sz, ws.st_al, ws.st_vsec);
                ws.state = 0u;
                ws.st_in_decl_list = cur.match(TK_COMMA) ? 1u : 0u;
                if (!ws.st_in_decl_list) {
                    cur.match(TK_SEMI);
                    if (cur.pos == ws.st_start_pos) cur.pos++;
                }
            } else if (ws.state == 2u) {
                env.syms[ws.st_sid].linkage = (ws.st_dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                env.syms[ws.st_sid].section = ws.st_vsec;
                env.syms[ws.st_sid].val = (int64_t)ws.st_doff;
                env.syms[ws.st_sid].is_defined = 1;
                tu_upsert_cdata_item(env, (uint32_t)ws.st_sid, ws.st_doff, ws.st_sz, ws.st_al, ws.st_vsec);
                ws.state = 0u;
                ws.st_in_decl_list = cur.match(TK_COMMA) ? 1u : 0u;
                if (!ws.st_in_decl_list) {
                    cur.match(TK_SEMI);
                    if (cur.pos == ws.st_start_pos) cur.pos++;
                }
            }

            // Main top-level declaration loop (runs until TU done or warp-parallel op queued!)
            while (true) {
                if (use_pre && !ws.st_in_decl_list && cur.pos >= cur.end) {
                    if (pre_chunk >= pre_end) break;
                    ws.cmd   = 9u;
                    ws.state = 6u;
                    goto dispatch_warp;
                }
                if (cur.pos >= cur.end || cur.kind() == TK_EOF) {
                    cur.pos = cur.end;
                    ws.st_in_decl_list = 0u;
                    if (use_pre) continue;
                    break;
                }
                if (!ws.st_in_decl_list) {
                    if (!use_pre && !ws.st_skip_defer) {
                        if (cur.match(TK_SEMI)) continue;
                        uint8_t fk = cur.kind();
                        if (fk == TK_STATIC_ASSERT) {
                            cur.pos = tu_static_assert(env, ts, td.tu_id, cur.pos, cur.end, deferred_inits, deferred_init_cnt, max_deferred_inits); continue;
                        }
                        // Dispatch 32-lane multi-decl batch scanner for any non-ASM/non-pragma decl (handles typedef, struct, enum, extern, funcs)!
                        bool is_obvious_serial = (fk == TK_ASM || fk == TK_HASH);
                        if (deferred_arr && deferred_count && !is_obvious_serial) {
                            ws.cmd   = 5;
                            ws.p0    = cur.pos;
                            ws.p1    = cur.end;
                            ws.state = 3u;
                            goto dispatch_warp;
                        }
                    }
                    ws.st_skip_defer = 0u;
                    if (cur.pos >= cur.end || cur.kind() == TK_EOF) break;
                    if (cur.match(TK_SEMI)) continue;
                    uint8_t fk = cur.kind();
                    if (fk == TK_STATIC_ASSERT) {
                        cur.pos = tu_static_assert(env, ts, td.tu_id, cur.pos, cur.end, deferred_inits, deferred_init_cnt, max_deferred_inits); continue;
                    }
                    if (fk == TK_ASM) {
                        cur.pos++;
                        while (cur.kind() == TK_VOLATILE || cur.kind() == TK_CONST || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO) cur.pos++;
                        if (cur.kind() == TK_LPAREN) {
                            uint32_t save_p = cur.pos;
                            cur.pos++;
                            if (cur.kind() == TK_STR && env.asm_text) {
                                uint32_t a_s = cur.pos;
                                while (cur.kind() == TK_STR) cur.pos++;
                                exec_top_asm_fast_dev(ts, env, a_s, cur.pos, false);
                            }
                            cur.pos = save_p;
                            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        }
                        cur.match(TK_SEMI);
                        continue;
                    }

                    // Handle preserved `#pragma pack(...)` directives (e.g. Linux ACPICA `include/acpi/acrestyp.h`)
                    if (try_parse_pragma_pack(cur, env)) continue;

                    ws.st_start_pos = cur.pos;

                    uint16_t tfl = 0, tal = 0;
                    DeclAttrInfo tattr{};
                    ws.st_base_tid = parse_type_specifiers(cur, env, tfl, tal, 0, nullptr, &tattr);
                    ws.st_flags = tfl; ws.st_align_ov = tal; ws.st_base_attr = tattr;

                    if (cur.match(TK_SEMI)) {
                        continue;
                    }
                }

                bool first_decl = !ws.st_in_decl_list;
                ws.st_in_decl_list = 0u;
                while (cur.pos < cur.end && cur.kind() != TK_SEMI && cur.kind() != TK_EOF) {
                    uint32_t name_tok = UINT32_MAX;
                    DeclAttrInfo dattr = ws.st_base_attr;
                    uint16_t dflags = ws.st_flags;
                    uint16_t dalign = ws.st_align_ov;
                    uint32_t decl_tid = parse_declarator(cur, env, ws.st_base_tid, name_tok, false, 0, nullptr, &dflags, &dalign, &dattr);
                    skip_gnu_attrs(cur, env, dflags, dalign, &dattr.asm_off, &dattr.asm_len, &dattr);
                    if (dattr.mode_bytes != 0 || dattr.vector_bytes != 0) decl_tid = tu_apply_type_attrs(env, cur, decl_tid, dattr);
                    uint32_t asm_off = dattr.asm_off, asm_len = dattr.asm_len;

                    // K&R old-style function parameter declarations before '{'
                    if (first_decl && env.types[decl_tid].kind == TY_FUNC && cur.kind() != TK_LBRACE &&
                        cur.kind() != TK_SEMI && cur.kind() != TK_COMMA && cur.kind() != TK_ASSIGN &&
                        is_type_start(cur, env)) {
                        env.types[decl_tid].is_packed = FN_OLD_STYLE;
                        while (cur.pos < cur.end && cur.kind() != TK_LBRACE && cur.kind() != TK_EOF) {
                            uint32_t kb = cur.pos;
                            uint16_t kf = 0, ka = 0;
                            uint32_t kbase = parse_type_specifiers(cur, env, kf, ka, 0);
                            while (cur.pos < cur.end && cur.kind() != TK_SEMI && cur.kind() != TK_LBRACE) {
                                uint32_t knt = UINT32_MAX;
                                uint32_t ktid = parse_declarator(cur, env, kbase, knt, false, 0);
                                if (env.types[ktid].kind == TY_ARRAY) ktid = tu_make_ptr(env, env.types[ktid].base);
                                if (knt != UINT32_MAX) {
                                    const TypeRec& ft = env.types[decl_tid];
                                    for (uint32_t p = 0; p < ft.members_count; p++) {
                                        FuncParamRec& pr = env.params[ft.members_start + p];
                                        if (pr.name_hash == ts.d_val[knt] && pr.name_len == ts.d_len[knt]) pr.type_id = ktid;
                                    }
                                }
                                if (!cur.match(TK_COMMA)) break;
                            }
                            cur.match(TK_SEMI);
                            if (cur.pos == kb) cur.pos++;
                        }
                    }

                    if (name_tok != UINT32_MAX) {
                        uint64_t nh = ts.d_val[name_tok];
                        uint32_t no = ts.d_off[name_tok];
                        uint32_t nl = ts.d_len[name_tok];

                        if (dflags & SF_TYPEDEF) {
                            if (dalign > 0 && decl_tid < env.max_types) {
                                if (!env.types[decl_tid].is_complete &&
                                    (env.types[decl_tid].kind == TY_STRUCT || env.types[decl_tid].kind == TY_UNION)) {
                                    ensure_type_complete(env, &ts, decl_tid, cur.dscr, 0);
                                }
                                decl_tid = tu_align_type(env, decl_tid, dalign);
                            }
                            int32_t ex = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                            if (ex < 0) {
                                SymRec sr{};
                                sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                sr.type_id = decl_tid; sr.kind = SYM_TYPEDEF; sr.is_defined = 1;
                                tu_add_sym(env, env.sym_hash, sr);
                            } else {
                                env.syms[ex].type_id = decl_tid;
                                tu_hot_update_sym(env, nh, nl, ex, SYM_TYPEDEF, decl_tid);
                            }
                        } else if (first_decl && env.types[decl_tid].kind == TY_FUNC && cur.kind() == TK_LBRACE) {
                            bool is_gnu_ext_inl = ((dflags & SF_EXTERN) != 0) && ((dflags & SF_INLINE) != 0);
                            uint8_t link = ((dflags & SF_STATIC) || is_gnu_ext_inl) ? LINK_STATIC : LINK_GLOBAL;
                            uint8_t fsec = (dattr.sec_len > 0)
                                ? tu_get_or_add_custom_sec(env, ts.d_src, dattr.sec_off, dattr.sec_len, true, false, false, dalign ? dalign : 16)
                                : SEC_TEXT;
                            int32_t sid = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                            if (sid < 0) {
                                SymRec sr{};
                                sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                sr.type_id = decl_tid; sr.kind = SYM_FUNC; sr.linkage = link; sr.declared_static = (dflags & SF_STATIC) ? 1 : 0;
                                sr.section = fsec; sr.is_defined = 1;
                                sr.is_weak = weak_mark(dflags);
                                sr.marks = sym_marks(dflags);
                                sr.asm_name_off = asm_off; sr.asm_name_len = asm_len;
                                sid = tu_add_sym(env, env.sym_hash, sr);
                            } else {
                                if (env.syms[sid].type_id == UINT32_MAX && deferred_arr) {
                                    deferred_arr[(uint32_t)env.syms[sid].val].skip = 1;
                                    env.syms[sid].val = 0;
                                }
                                env.syms[sid].type_id = decl_tid;
                                env.syms[sid].linkage = tu_merge_func_linkage(env.syms[sid], (dflags & SF_STATIC) != 0, link);
                                env.syms[sid].section = fsec;
                                if (env.syms[sid].is_defined) { env.syms[sid].has_old_body = 1; env.syms[sid].is_inline_asm = 0; }
                                env.syms[sid].is_defined = 1;
                                if (weak_mark(dflags)) env.syms[sid].is_weak = weak_mark(dflags);
                                env.syms[sid].marks |= sym_marks(dflags);
                                if (asm_len > 0) { env.syms[sid].asm_name_off = asm_off; env.syms[sid].asm_name_len = asm_len; }
                                tu_hot_update_sym(env, nh, nl, sid, SYM_FUNC, decl_tid);
                            }
                            if (dattr.ctor_prio != 0 || dattr.dtor_prio != 0) tu_add_init_entries(env, ts.d_src, sid, dattr);
                            uint32_t body_s = cur.pos;
                            uint32_t body_e = (ts.d_match[body_s] != UINT32_MAX && ts.d_match[body_s] < cur.end)
                                              ? ts.d_match[body_s] : body_s;
                            if (body_e == body_s) {
                                cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                                body_e = (cur.pos > body_s) ? (cur.pos - 1) : body_s;
                            } else cur.pos = body_e + 1;
                            if (sid >= 0) {
                                uint32_t tlen = body_e - body_s + 1;
                                bool is_si = (((dflags & SF_STATIC) || is_gnu_ext_inl) && (dflags & SF_INLINE) && !(dflags & SF_USED));
                                bool is_static_cand = (((dflags & SF_STATIC) || is_gnu_ext_inl) && !(dflags & SF_USED));
                                uint32_t job_cap_lim = (is_si && max_jobs_per_tu > 4096u) ? (max_jobs_per_tu - 4096u) : max_jobs_per_tu;
                                bool is_empty_stub = (!(dflags & SF_WEAK) && tlen == 2 &&
                                                      __ldg(ts.d_kind + body_s) == TK_LBRACE && __ldg(ts.d_kind + body_e) == TK_RBRACE);
                                if (is_empty_stub) env.syms[sid].is_inline_asm = 3;
                                if (n_jobs >= job_cap_lim) env.overflow |= 1u << TBL_JOBS;
                        if (n_jobs < job_cap_lim) {
                                    FuncJob& fj = my_jobs[tu_func_job_slot(env, my_jobs, n_jobs, (uint32_t)sid)];
                                    fj.tu_id = td.tu_id; fj.sym_id = (uint32_t)sid; fj.type_id = decl_tid;
                                    fj.body_start = body_s; fj.body_end = body_e; fj.tok_len = tlen;
                                    fj.code_off = 0; fj.code_len = 0; fj.reloc_off = 0; fj.reloc_count = 0;
                                    fj.text_sec_off = 0; fj.error_code = 0;
                                    fj.func_flags = (is_si ? 1u : 0u) | ((dflags & SF_USED) ? 32u : 0u) | (is_static_cand ? 128u : 0u);
                                }
                            }
                            goto next_top_decl_w;
                        } else if (env.types[decl_tid].kind == TY_FUNC) {
                            int32_t sid = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                            if (sid < 0) {
                                SymRec sr{};
                                sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                sr.type_id = decl_tid; sr.kind = SYM_FUNC;
                                sr.linkage = (dflags & SF_STATIC) ? LINK_STATIC : ((dattr.alias_len > 0) ? LINK_GLOBAL : LINK_EXTERN); sr.declared_static = (dflags & SF_STATIC) ? 1 : 0;
                                sr.section = SEC_UNDEF; sr.is_defined = (dattr.alias_len > 0) ? 1 : 0;
                                sr.is_weak = weak_mark(dflags);
                                sr.marks = sym_marks(dflags);
                                sr.is_alias = (dattr.alias_len > 0) ? 1 : 0;
                                sr.alias_off = dattr.alias_off; sr.alias_len = dattr.alias_len;
                                sr.asm_name_off = asm_off; sr.asm_name_len = asm_len;
                                sid = tu_add_sym(env, env.sym_hash, sr);
                            } else {
                                if (weak_mark(dflags)) env.syms[sid].is_weak = weak_mark(dflags);
                                env.syms[sid].marks |= sym_marks(dflags);
                                if (dattr.alias_len > 0) {
                                    env.syms[sid].is_alias = 1;
                                    env.syms[sid].alias_off = dattr.alias_off;
                                    env.syms[sid].alias_len = dattr.alias_len;
                                    env.syms[sid].is_defined = 1;
                                    env.syms[sid].linkage = tu_merge_func_linkage(env.syms[sid], (dflags & SF_STATIC) != 0, LINK_GLOBAL);
                                }
                                if (asm_len > 0) { env.syms[sid].asm_name_off = asm_off; env.syms[sid].asm_name_len = asm_len; }
                            }
                            if (dattr.ctor_prio != 0 || dattr.dtor_prio != 0) tu_add_init_entries(env, ts.d_src, sid, dattr);
                        } else {
                            bool has_init = cur.match(TK_ASSIGN);
                            bool is_alias = (dattr.alias_len > 0);
                            bool is_reg   = ((dflags & SF_REGISTER) != 0);
                            bool is_extern = (((dflags & SF_EXTERN) != 0) && !has_init && !is_alias) || is_reg;
                            uint8_t link = is_reg ? LINK_LOCAL : ((dflags & SF_STATIC) ? LINK_STATIC : (is_extern ? LINK_EXTERN : LINK_GLOBAL));

                            bool is_incomp_arr = (has_init && env.types[decl_tid].kind == TY_ARRAY && !env.types[decl_tid].is_complete);
                            uint32_t lb = cur.pos;
                            uint32_t rb = (has_init && cur.kind() == TK_LBRACE && ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < cur.end)
                                          ? ts.d_match[lb] : UINT32_MAX;
                            bool want_warp_arr = (has_init && env.types[decl_tid].kind == TY_ARRAY && rb != UINT32_MAX && rb > lb + 64u);

                            if (is_incomp_arr && !want_warp_arr) {
                                uint32_t cnt = count_init_array_len(cur, env, env.types[decl_tid].base);
                                decl_tid = tu_make_array(env, env.types[decl_tid].base, cnt, true);
                                is_incomp_arr = false;
                            }

                            for (uint32_t t = decl_tid; env.types[t].kind == TY_ARRAY; t = env.types[t].base) if (env.types[t].is_vla) { tu_decl_error(env, &ts, name_tok, ERR_VLA); break; }
                            int32_t sid = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                            const bool sym_is_new = sid < 0 || !env.syms[sid].is_defined; // so there is no entry in cdata_items yet
                            if (sid < 0) {
                                SymRec sr{};
                                sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                sr.type_id = decl_tid; sr.kind = SYM_VAR;
                                sr.linkage = link;
                                sr.is_weak = weak_mark(dflags);
                                sr.marks = sym_marks(dflags);
                                if (name_tok > 0u && ts.d_kind[name_tok - 1u] == TK_STAR) sr.marks |= SM_PLAIN_POINTER;
                                sr.is_alias = is_alias ? 1 : 0;
                                sr.alias_off = dattr.alias_off; sr.alias_len = dattr.alias_len;
                                sr.asm_name_off = asm_off; sr.asm_name_len = asm_len;
                                if (is_reg) sr.section = SEC_REGVAR;
                                if (is_alias) sr.is_defined = 1;
                                sid = tu_add_sym(env, env.sym_hash, sr);
                            } else {
                                if (env.types[decl_tid].is_complete) {
                                    env.syms[sid].type_id = decl_tid;
                                    tu_hot_update_sym(env, nh, nl, sid, SYM_VAR, decl_tid);
                                }
                                if (weak_mark(dflags)) env.syms[sid].is_weak = weak_mark(dflags);
                                env.syms[sid].marks |= sym_marks(dflags);
                                if (is_reg) { env.syms[sid].section = SEC_REGVAR; env.syms[sid].linkage = LINK_LOCAL; env.syms[sid].is_defined = 0; }
                                if (is_alias) {
                                    env.syms[sid].is_alias = 1;
                                    env.syms[sid].alias_off = dattr.alias_off;
                                    env.syms[sid].alias_len = dattr.alias_len;
                                    env.syms[sid].is_defined = 1;
                                    env.syms[sid].linkage = link;
                                }
                                if (asm_len > 0) { env.syms[sid].asm_name_off = asm_off; env.syms[sid].asm_name_len = asm_len; }
                            }

                            if ((dflags & SF_THREAD) && sid >= 0) {
                                env.syms[sid].is_tls = 1;
                                if (!is_extern) tu_use_tls_section(env, dattr, has_init);
                            }
                            if (has_init && sid >= 0) {
                                ensure_type_complete(env, &ts, decl_tid, (DeclScratchHdr*)dscr, 0);
                                const TypeRec& vt = env.types[decl_tid];
                                if (is_const_number(vt, dflags)) { env.syms[sid].body_start = cur.pos; env.syms[sid].body_end = cur.end; }
                                uint32_t al = (dalign > vt.align) ? dalign : (vt.align ? vt.align : 1);
                                uint8_t vsec = (dattr.sec_len > 0)
                                    ? tu_get_or_add_custom_sec(env, ts.d_src, dattr.sec_off, dattr.sec_len, false, (dflags & SF_CONST) != 0, false, al)
                                    : ((env.syms[sid].is_defined && env.syms[sid].section >= SEC_FIRST_CUSTOM) ? env.syms[sid].section : SEC_DATA);

                                // Phase 3B-Init Deferral: offload braced struct/array inits (>64 tokens, or >8 tokens in custom sections!) on all cores
                                if (deferred_inits && deferred_init_cnt && rb != UINT32_MAX &&
                                    (rb > lb + 64u || (vsec >= SEC_FIRST_CUSTOM && vt.kind == TY_STRUCT && vt.is_complete && rb > lb + 8u))) {
                                    if (vt.kind == TY_STRUCT && vt.is_complete) {
                                        bool has_flex = (vt.members_count > 0 &&
                                                         env.types[env.fields[vt.members_start + vt.members_count - 1].type_id].kind == TY_ARRAY &&
                                                         !env.types[env.fields[vt.members_start + vt.members_count - 1].type_id].is_complete);
                                        if (!has_flex) {
                                            uint32_t di = atomicAdd(deferred_init_cnt, 1u);
                                            if (di < max_deferred_inits) {
                                                uint32_t sz = vt.size ? vt.size : 8u;
                                                uint32_t doff = tu_alloc_data(env, sz, al);
                                                deferred_inits[di] = { td.tu_id, (uint32_t)sid, decl_tid, doff, sz, al, lb, rb, vsec, {0,0,0} };
                                                env.syms[sid].linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                                                env.syms[sid].section = vsec;
                                                env.syms[sid].val = (int64_t)doff;
                                                env.syms[sid].is_defined = 1;
                                                tu_upsert_cdata_item(env, (uint32_t)sid, doff, sz, al, vsec, sym_is_new);
                                                cur.pos = rb + 1u;
                                                first_decl = false;
                                                if (!cur.match(TK_COMMA)) break;
                                                continue;
                                            }
                                        }
                                    } else if (vt.kind == TY_ARRAY) {
                                        if (is_incomp_arr) {
                                            uint8_t fk1 = __ldg(ts.d_kind + lb + 1u);
                                            if (fk1 != TK_LBRACK) {
                                                // 32-lane warp flat OR positional braced-array element count (`CMD = 8`, crushes hqxvlc.c!) -> State 5 enqueues DeferredGlobalInit!
                                                ws.st_sid = sid; ws.st_decl_tid = decl_tid; ws.st_al = al;
                                                ws.st_dflags = dflags; ws.st_vsec = vsec; ws.st_lbrace = lb; ws.st_rbrace = rb;
                                                ws.cmd = 8; ws.p0 = lb; ws.p1 = rb;
                                                ws.out_ok = 0; ws.out_count = 0;
                                                ws.state = 5u;
                                                goto dispatch_warp;
                                            }
                                            // Fast O(nelems) d_match count for inner-braced arrays (`{ { ... }, [i]={ ... }, ... }`)!
                                            uint32_t cnt = 0u;
                                            {
                                                bool fok = true;
                                                uint32_t p = lb + 1u, cidx = 0u, max_i = 0u;
                                                while (p < rb) {
                                                    uint8_t kp = __ldg(ts.d_kind + p);
                                                    if (kp == TK_LBRACK) {
                                                        uint32_t q = p + 1u;
                                                        uint32_t qlim = (p + 64u < rb) ? (p + 64u) : rb;
                                                        int brd = 1;
                                                        bool has_ell = false;
                                                        while (q < qlim && brd > 0) {
                                                            uint8_t qk = __ldg(ts.d_kind + q);
                                                            if (qk == TK_LBRACK) brd++;
                                                            else if (qk == TK_RBRACK) brd--;
                                                            else if (qk == TK_ELLIPSIS) has_ell = true;
                                                            if (brd > 0) q++;
                                                        }
                                                        if (brd != 0 || has_ell || q + 2u >= rb || __ldg(ts.d_kind + q + 1u) != TK_ASSIGN) { fok = false; break; }
                                                        TokCursor ic{&ts, p + 1u, q, (DeclScratchHdr*)dscr};
                                                        int64_t idx_v = parse_const_expr(ic, env, 0);
                                                        if (idx_v < 0 || idx_v >= 1000000LL) { fok = false; break; }
                                                        cidx = (uint32_t)idx_v;
                                                        p = q + 2u;
                                                        kp = __ldg(ts.d_kind + p);
                                                    }
                                                    if (kp != TK_LBRACE) { fok = false; break; }
                                                    uint32_t er = (ts.d_match && ts.d_match[p] != UINT32_MAX && ts.d_match[p] < rb) ? ts.d_match[p] : UINT32_MAX;
                                                    if (er == UINT32_MAX) { fok = false; break; }
                                                    p = er + 1u;
                                                    cidx++;
                                                    if (cidx > max_i) max_i = cidx;
                                                    if (p < rb && __ldg(ts.d_kind + p) == TK_COMMA) p++;
                                                }
                                                cnt = fok ? (max_i ? max_i : 1u) : count_init_array_len(cur, env, vt.base);
                                            }
                                            decl_tid = tu_make_array(env, vt.base, cnt, true);
                                            env.syms[sid].type_id = decl_tid;
                                            tu_hot_update_sym(env, nh, nl, sid, SYM_VAR, decl_tid);
                                            is_incomp_arr = false;
                                        }
                                        uint32_t di = atomicAdd(deferred_init_cnt, 1u);
                                        if (di < max_deferred_inits) {
                                            const TypeRec& vt_c = env.types[decl_tid];
                                            uint32_t sz = vt_c.size ? vt_c.size : 8u;
                                            uint32_t doff = tu_alloc_data(env, sz, al);
                                            deferred_inits[di] = { td.tu_id, (uint32_t)sid, decl_tid, doff, sz, al, lb, rb, vsec, {0,0,0} };
                                            env.syms[sid].linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                                            env.syms[sid].section = vsec;
                                            env.syms[sid].val = (int64_t)doff;
                                            env.syms[sid].is_defined = 1;
                                            tu_upsert_cdata_item(env, (uint32_t)sid, doff, sz, al, vsec, sym_is_new);
                                            cur.pos = rb + 1u;
                                            first_decl = false;
                                            if (!cur.match(TK_COMMA)) break;
                                            continue;
                                        }
                                    }
                                }

                                // Giant struct of big numeric arrays (e.g. twinvqdec.c `tab`, 195K tokens!) -> unwrap fields with warp array init!
                                if (vt.kind == TY_STRUCT && vt.members_count > 0 && rb != UINT32_MAX && rb > lb + 1024u) {
                                    bool has_flex = !names_direct_members(ts, env, vt, lb, rb); // or this, which is in the way, too
                                    const FieldRec& last_f = env.fields[vt.members_start + vt.members_count - 1];
                                    if (env.types[last_f.type_id].kind == TY_ARRAY && !env.types[last_f.type_id].is_complete) has_flex = true;
                                    if (!has_flex) {
                                        uint32_t sz = vt.size ? vt.size : 8u;
                                        uint32_t doff = tu_alloc_data(env, sz, al);
                                        ws.st_sid = sid; ws.st_decl_tid = decl_tid; ws.st_doff = doff; ws.st_sz = sz;
                                        ws.st_al = al; ws.st_dflags = dflags; ws.st_vsec = vsec; ws.st_lbrace = lb; ws.st_rbrace = rb;
                                        ws.gs_fidx = ws.gs_top = 0u; ws.gs_nfields = vt.members_count; ws.gs_fstart = vt.members_start;
                                        ws.gs_end_rb = rb; ws.gs_pure_lit = 1u;
                                        cur.pos = lb + 1u;
                                        ws.state = 4u;
                                        // Process first field (may dispatch warp!)
                                        while (cur.pos < ws.gs_end_rb && cur.kind() != TK_RBRACE && (ws.gs_fidx < ws.gs_nfields || cur.kind() == TK_DOT)) {
                                            if (cur.kind() == TK_DOT || (cur.kind() == TK_IDENT && cur.kind(1) == TK_COLON)) { // .field = value, or field: value
                                                if (cur.kind(1) == TK_IDENT && cur.kind(2) == TK_ASSIGN) {
                                                    uint64_t fh = cur.tok_val(1);
                                                    uint32_t fl = cur.tok_len(1);
                                                    uint32_t found = ws.gs_nfields;
                                                    for (uint32_t k = 0; k < ws.gs_nfields; k++) {
                                                        const FieldRec& cf = env.fields[ws.gs_fstart + k];
                                                        if (cf.name_hash == fh && cf.name_len == fl) { found = k; break; }
                                                    }
                                                    if (found < ws.gs_nfields) {
                                                        go_to_field(cur, env, ws, found);
                                                        cur.pos += 3u;
                                                    } else {
                                                        ws.gs_pure_lit = 0u;
                                                        cur.pos = ws.st_lbrace;
                                                        emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                                                        break;
                                                    }
                                                } else {
                                                    ws.gs_pure_lit = 0u;
                                                    cur.pos = ws.st_lbrace;
                                                    emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                                                    break;
                                                }
                                            }
                                            while (ws.gs_fidx < ws.gs_nfields && field_is_padding(env.fields[ws.gs_fstart + ws.gs_fidx])) ws.gs_fidx++;
                                            if (ws.gs_fidx >= ws.gs_nfields) break;
                                            const FieldRec& f = env.fields[ws.gs_fstart + ws.gs_fidx];
                                            const TypeRec& ft = env.types[f.type_id];
                                            uint32_t flb = cur.pos;
                                            uint32_t frb = (cur.kind() == TK_LBRACE && ts.d_match && ts.d_match[flb] != UINT32_MAX && ts.d_match[flb] < ws.gs_end_rb)
                                                           ? ts.d_match[flb] : UINT32_MAX;
                                            if (ft.kind == TY_ARRAY && frb != UINT32_MAX && frb > flb + 64u) {
                                                const TypeRec& et = env.types[ft.base];
                                                if ((ty_is_int(et) || ty_is_float(et)) &&
                                                    (et.size == 1 || et.size == 2 || et.size == 4 || et.size == 8 || et.size == 16)) {
                                                    ws.gs_cur_lb = flb; ws.gs_cur_rb = frb;
                                                    ws.gs_cur_foff = ws.st_doff + f.offset; ws.gs_cur_ftid = f.type_id;
                                                    ws.cmd = 1; ws.p0 = flb; ws.p1 = frb; ws.p2 = ws.gs_cur_foff;
                                                    ws.p3 = ft.is_complete ? ft.array_len : UINT32_MAX;
                                                    ws.p4 = et.size; ws.p5 = et.kind;
                                                    ws.out_ok = 0; ws.out_count = 0;
                                                    goto dispatch_warp;
                                                } else if (et.kind == TY_ARRAY && et.is_complete && et.array_len > 0) {
                                                    const TypeRec& st2 = env.types[et.base];
                                                    if ((ty_is_int(st2) || ty_is_float(st2)) &&
                                                        (st2.size == 1 || st2.size == 2 || st2.size == 4 || st2.size == 8)) {
                                                        ws.gs_cur_lb = flb; ws.gs_cur_rb = frb;
                                                        ws.gs_cur_foff = ws.st_doff + f.offset; ws.gs_cur_ftid = f.type_id;
                                                        ws.cmd = 2; ws.is_2d = 1; ws.nfields = et.array_len; ws.fsz[0] = (uint8_t)st2.size;
                                                        ws.p0 = flb; ws.p1 = frb; ws.p2 = ws.gs_cur_foff;
                                                        ws.p3 = ft.is_complete ? ft.array_len : UINT32_MAX;
                                                        ws.p4 = et.size; ws.p5 = st2.kind;
                                                        ws.out_ok = 0; ws.out_count = 0;
                                                        goto dispatch_warp;
                                                    }
                                                }
                                            }
                                            ws.gs_pure_lit = 0u;
                                            emit_global_field_init(cur, env, ws.st_doff, f, 1, ws.st_vsec, nullptr);
                                            ws.gs_fidx++;
                                            if (!cur.match(TK_COMMA)) break;
                                        }
                                        cur.pos = ws.gs_end_rb + 1u;
                                        ws.state = 0u;
                                        if (!ws.gs_pure_lit && cur.pos > ws.st_lbrace + 64u) {
                                            ws.cmd = 4; ws.p0 = ws.st_lbrace; ws.p1 = cur.pos;
                                            ws.state = 2u;
                                            goto dispatch_warp;
                                        }
                                        env.syms[sid].linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                                        env.syms[sid].section = vsec;
                                        env.syms[sid].val = (int64_t)doff;
                                        env.syms[sid].is_defined = 1;
                                        tu_upsert_cdata_item(env, (uint32_t)sid, doff, sz, al, vsec);
                                        first_decl = false;
                                        if (!cur.match(TK_COMMA)) break;
                                        continue;
                                    }
                                }

                                if (want_warp_arr) {
                                    const TypeRec& et = env.types[vt.base];
                                    uint32_t wcmd = 0;
                                    if ((ty_is_int(et) || ty_is_float(et)) &&
                                        (et.size == 1 || et.size == 2 || et.size == 4 || et.size == 8 || et.size == 16)) {
                                        wcmd = 1;
                                        ws.p4 = et.size;
                                        ws.p5 = et.kind;
                                    } else if (et.kind == TY_STRUCT && et.members_count > 0 && et.members_count <= 8) {
                                        bool f_ok = true;
                                        for (uint32_t k = 0; k < et.members_count; k++) {
                                            const FieldRec& f = env.fields[et.members_start + k];
                                            const TypeRec& ft = env.types[f.type_id];
                                            if (f.bit_width > 0 || field_is_padding(f) || (!ty_is_int(ft) && !ty_is_float(ft)) || ft.size == 0 || ft.size > 8) {
                                                f_ok = false; break;
                                            }
                                            ws.foff[k]  = f.offset;
                                            ws.fkind[k] = ft.kind;
                                            ws.fsz[k]   = (uint8_t)ft.size;
                                        }
                                        if (f_ok) {
                                            wcmd = 2;
                                            ws.is_2d = 0;
                                            ws.nfields = et.members_count;
                                            ws.p4 = et.size;
                                            ws.p5 = 0;
                                        }
                                    } else if (et.kind == TY_ARRAY && et.is_complete && et.array_len > 0) {
                                        const TypeRec& st = env.types[et.base];
                                        if ((ty_is_int(st) || ty_is_float(st)) &&
                                            (st.size == 1 || st.size == 2 || st.size == 4 || st.size == 8)) {
                                            wcmd = 2;
                                            ws.is_2d = 1;
                                            ws.nfields = et.array_len;
                                            ws.fsz[0] = (uint8_t)st.size;
                                            ws.p4 = et.size;
                                            ws.p5 = st.kind;
                                        } else if (st.kind == TY_ARRAY && st.is_complete && st.array_len > 0) {
                                            const TypeRec& st3 = env.types[st.base];
                                            if ((ty_is_int(st3) || ty_is_float(st3)) &&
                                                (st3.size == 1 || st3.size == 2 || st3.size == 4 || st3.size == 8)) {
                                                wcmd = 2;
                                                ws.is_2d = 2;
                                                ws.d1_len  = et.array_len;
                                                ws.nfields = st.array_len;
                                                ws.fsz[0]  = (uint8_t)st3.size;
                                                ws.p4 = et.size;
                                                ws.p5 = st3.kind;
                                            }
                                        }
                                    }
                                    // General 32-lane warp-parallel braced-array initializer (`CMD = 6`) for ANY complex struct/2D array!
                                    if (wcmd == 0 && et.size > 0) {
                                        uint8_t fk1 = __ldg(ts.d_kind + lb + 1u);
                                        if (fk1 == TK_LBRACE || fk1 == TK_LBRACK) {
                                            wcmd = 6;
                                            ws.p4 = et.size;
                                            ws.p5 = vt.base;
                                        }
                                    }
                                    if (wcmd != 0) {
                                        uint32_t doff = 0;
                                        uint32_t sz = vt.size ? vt.size : 8u;
                                        if (is_incomp_arr) {
                                            doff = (env.data_size + al - 1u) & ~(al - 1u);
                                        } else {
                                            doff = tu_alloc_data(env, sz, al);
                                        }
                                        ws.st_sid = sid; ws.st_decl_tid = decl_tid; ws.st_doff = doff; ws.st_sz = sz;
                                        ws.st_al = al; ws.st_dflags = dflags;
                                        ws.st_vsec = vsec; ws.st_lbrace = lb; ws.st_rbrace = rb;
                                        ws.st_is_incomp = is_incomp_arr ? 1u : 0u; ws.st_tried_expr = 0u;
                                        ws.cmd = wcmd;
                                        ws.p0 = lb; ws.p1 = rb; ws.p2 = doff;
                                        ws.p3 = vt.is_complete ? vt.array_len : UINT32_MAX;
                                        ws.out_ok = 0; ws.out_count = 0;
                                        ws.state = 1u;
                                        goto dispatch_warp;
                                    }
                                }

                                if (is_incomp_arr) {
                                    uint32_t cnt = count_init_array_len(cur, env, env.types[decl_tid].base);
                                    decl_tid = tu_make_array(env, env.types[decl_tid].base, cnt, true);
                                    env.syms[sid].type_id = decl_tid;
                                    tu_hot_update_sym(env, nh, nl, sid, SYM_VAR, decl_tid);
                                }
                                const TypeRec& vt2 = env.types[decl_tid];
                                uint32_t sz = vt2.size ? vt2.size : 8u;
                                if (vt2.kind == TY_STRUCT) sz += struct_flex_extra_bytes(cur, env, decl_tid);
                                uint32_t doff = tu_alloc_data(env, sz, al);
                                uint32_t gi_start = cur.pos;
                                emit_global_init(cur, env, doff, decl_tid, 0, vsec);

                                if (cur.pos > gi_start + 64u) {
                                    ws.st_sid = sid; ws.st_decl_tid = decl_tid; ws.st_doff = doff; ws.st_sz = sz;
                                    ws.st_al = al; ws.st_dflags = dflags;
                                    ws.st_vsec = vsec;
                                    ws.cmd = 4; ws.p0 = gi_start; ws.p1 = cur.pos;
                                    ws.state = 2u;
                                    goto dispatch_warp;
                                } else {
                                    uint64_t last_ref_h = 0;
                                    const uint8_t* tkinds = ts.d_kind;
                                    for (uint32_t gp = gi_start; gp < cur.pos; gp++) {
                                        if (__ldg(tkinds + gp) == TK_IDENT &&
                                            (gp == gi_start || (__ldg(tkinds + gp - 1) != TK_DOT && __ldg(tkinds + gp - 1) != TK_ARROW))) {
                                            uint64_t rh = __ldg(ts.d_val + gp);
                                            if (rh == last_ref_h) continue;
                                            last_ref_h = rh;
                                            int32_t rsid = tu_find_sym(env, ts.d_src, env.sym_hash,
                                                                       rh, ts.d_src + __ldg(ts.d_off + gp), __ldg(ts.d_len + gp));
                                            if (rsid >= 0) env.syms[rsid].is_referenced = 1;
                                        }
                                    }
                                }
                                env.syms[sid].linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                                env.syms[sid].section = vsec;
                                env.syms[sid].val = (int64_t)doff;
                                env.syms[sid].is_defined = 1;
                                tu_upsert_cdata_item(env, (uint32_t)sid, doff, sz, al, vsec, sym_is_new);
                            } else if (!is_extern && !is_alias && sid >= 0 && !env.syms[sid].is_defined) {
                                ensure_type_complete(env, &ts, decl_tid, (DeclScratchHdr*)dscr, 0);
                                const TypeRec& vt = env.types[decl_tid];
                                uint32_t al = (dalign > vt.align) ? dalign : (vt.align ? vt.align : 1);
                                uint32_t sz = vt.size ? vt.size : 8;
                                uint8_t vsec = (dattr.sec_len > 0)
                                    ? tu_get_or_add_custom_sec(env, ts.d_src, dattr.sec_off, dattr.sec_len, false, (dflags & SF_CONST) != 0, true, al)
                                    : SEC_BSS;
                                env.syms[sid].linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                                env.syms[sid].section = vsec;
                                env.syms[sid].is_defined = 1;
                                if (vsec >= SEC_FIRST_CUSTOM) {
                                    env.syms[sid].val = 0;
                                    tu_upsert_cdata_item(env, (uint32_t)sid, UINT32_MAX, sz, al, vsec);
                                } else if (vsec == SEC_DATA) {
                                    env.syms[sid].val = (int64_t)tu_alloc_data(env, sz, al);
                                } else if (vsec == SEC_RODATA) {
                                    env.syms[sid].val = (int64_t)tu_alloc_rodata(env, sz, al);
                                } else {
                                    env.syms[sid].val = (int64_t)tu_alloc_bss(env, sz, al);
                                }
                            }
                        }
                    }
                    first_decl = false;
                    if (!cur.match(TK_COMMA)) break;
                }
                cur.match(TK_SEMI);
                if (cur.pos == ws.st_start_pos) cur.pos++;
            next_top_decl_w:;
            }
            // Mark any unused slots in the last 32-slot deferred chunks as skip/done!
            tu_done_w:;
            while (def_chunk_rem > 0u) {
                deferred_arr[def_chunk_base++].skip = 1;
                def_chunk_rem--;
            }
            while (dstr_chunk_rem > 0u) {
                DeferredStructDef& pad_ds = deferred_structs[dstr_chunk_base++];
                pad_ds.done = 1;
                pad_ds.parsed = 1;
                dstr_chunk_rem--;
            }
            ws.cmd = 0; // TU finished!
        }

    dispatch_warp:
        __syncwarp();
        uint32_t cmd = ws.cmd;
        if (cmd == 0u) break;
        if (cmd == 1u)      warp_exec_flat_numeric(ts, env, ws, lane);
        else if (cmd == 2u) warp_exec_flat_struct_or_2d(ts, env, ws, lane);
        else if (cmd == 3u) warp_exec_int_expr_array(ts, env, ws, dscr, lane);
        else if (cmd == 4u) warp_exec_ref_scan(ts, env, ws, lane);
        else if (cmd == 5u) {
            uint64_t ts0 = (lane == 0 && out_3a_stats) ? clock64() : 0ULL;
            warp_exec_scan_batch(ts, td.tu_id, env, my_jobs, max_jobs_per_tu, n_jobs, ws,
                                 deferred_arr, deferred_count, max_deferred,
                                 deferred_structs, deferred_struct_cnt, max_deferred_structs,
                                 def_chunk_base, def_chunk_rem, lane, deferred_inits, deferred_init_cnt, max_deferred_inits);
            if (lane == 0 && out_3a_stats) {
                clk_scan += (clock64() - ts0);
                n_breaks++;
                n_decls_tot += ws.out_extra0;
            }
        }
        else if (cmd == 6u) warp_exec_general_braced_array(ts, env, ws, dscr, lane);
        else if (cmd == 7u) warp_exec_str_ptr_array(ts, env, ws, lane);
        else if (cmd == 8u) warp_exec_count_flat_array(ts, ws, lane);
        else if (cmd == 9u) {
            uint64_t ts0 = (lane == 0 && out_3a_stats) ? clock64() : 0ULL;
            warp_exec_pre_stream(ts, td.tu_id, env, my_jobs, max_jobs_per_tu, n_jobs, ws,
                                 deferred_arr, deferred_count, max_deferred,
                                 deferred_structs, deferred_struct_cnt, max_deferred_structs,
                                 pre_items, pre_first, pre_cnts, pre_end, pre_chunk, pre_idx, pre_cn,
                                 def_chunk_base, def_chunk_rem, dstr_chunk_base, dstr_chunk_rem,
                                 cached_addr_vsec, n_decls_tot, lane,
                                 deferred_inits, deferred_init_cnt, max_deferred_inits);
            if (lane == 0 && out_3a_stats) clk_scan += (clock64() - ts0);
        }
        __syncwarp();
    }

    if (lane == 0) {
        env.single_threaded = 0;
        env.settled_types   = env.num_types;
        env.settled_syms    = env.num_syms;
        env.sym_hash_ro     = 1; // sym_hash is immutable during parallel Phase 3B -> L1D-cached reads!
        out_num_jobs = n_jobs;
        if (out_3a_stats) {
            out_3a_stats[0] = (uint32_t)(clk_scan >> 10);
            out_3a_stats[1] = n_breaks;
            out_3a_stats[2] = n_decls_tot;
        }
    }
}

