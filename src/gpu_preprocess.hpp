#pragma once
#include "common.hpp"
#include <mutex>
#include "gpu_cub.hpp"
#include <vector>
#include <algorithm>
#include <functional>

// ============================================================
// GPU-Resident C99 Preprocessor v2 (High-Throughput Architecture)
// ============================================================
// Pass 0 (Hoisted ONCE per process into GpuPpVfsCache):
//   - 9-state Lexical DFA monoid scan across entire VFS
//   - Parallel directive pre-decoding (kind, pre-resolved #include file_id,
//     folded #if 0/1/defined(X)/!defined(X), pre-hashed arg_hash)
//   - Shared immutable VfsMacroDef pool (0 bytes per-TU macro text/params!)
//   - VFS-wide global macro-name & undef Bloom filters
//   - O(1) #if/#elif/#else/#endif skip-jump links + 1-bit include-guard promotion
//   - Pre-classified GAP_WS_ONLY & GAP_RAW_COPY_SAFE flags
//   - Template snapshot of CLI -D predefs + -include forced headers (cloned in <0.5ms!)
// Pass 1 (k_pp_skeleton):
//   - Persistent LPT work-stealing across 40 SMs (<<<min(tus,640), 1>>>)
//   - Compact 16-byte PpMacroVer + 16KB per-TU Bloom filter + SMEM stacks
//   - O(1) #if skipping, O(1) pre-resolved includes, 1-bit guard skips
// Pass 2 (Single-Pass k_pp_expand_single_pass + uint4 Coalesced Gather):
//   - All 40 SMs active (160 blocks x 128 threads), TU-grouped tiles
//   - 16KB __shared__ per-TU Bloom filter (95-99.6% non-macro reject in 2 SMEM cycles!)
//   - Fast paths: CHK_TMPL_BLOB, CHK_RAW_COPY_SAFE, VMD_EMPTY, VMD_SIMPLE_LIT
//   - Single-pass staging buffer with exact rare-overflow retry + uint4 gather

static constexpr uint32_t PP_MAX_PARAMS     = 32000; // VfsMacroDef::num_params has 16 bits
// Stacks in shared memory. A file that needs more goes to k_pp_skeleton, which has larger ones.
static constexpr uint32_t PP_MAX_INC_DEPTH  = 64;
static constexpr uint32_t PP_MAX_IF_DEPTH   = 128;
static constexpr uint32_t PP_DEEP_INC_DEPTH = 201;  // gcc's limit
static constexpr uint32_t PP_DEEP_IF_DEPTH  = 1024;
static constexpr uint32_t PP_CHUNK_TARGET   = 4096;
static constexpr uint32_t PP_BLOOM_WORDS    = 4096;  // 16 KB = 131,072 bits per TU
static constexpr uint32_t PP_BLOOM_MASK     = (PP_BLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t PP_GBLOOM_WORDS   = 16384; // 64 KB = 524,288 bits VFS-wide
static constexpr uint32_t PP_GBLOOM_MASK    = (PP_GBLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t PP_UBLOOM_WORDS   = 4096;  // 16 KB = 131,072 bits VFS-wide #undefs
static constexpr uint32_t PP_UBLOOM_MASK    = (PP_UBLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t PP_HBLOOM_WORDS   = 8192;  // 32 KB = 262,144 bits heavy macros (<0.05% FP rate!)
static constexpr uint32_t PP_HBLOOM_MASK    = (PP_HBLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t VFS_DFA_CHUNK     = 256;

// Bytes of UTF-8 sequences are part of names, as in gcc.
__host__ __device__ __forceinline__ bool pp_is_name_start(unsigned char c) { return c >= 0x80 || is_ident_start_ch(c); }
__host__ __device__ __forceinline__ bool pp_is_name_cont(unsigned char c)  { return c >= 0x80 || is_ident_cont_ch(c); }
#define is_ident_start_ch pp_is_name_start
#define is_ident_cont_ch  pp_is_name_cont

enum DirKind : uint8_t {
    DIR_OTHER        = 0,
    DIR_DEFINE       = 1,
    DIR_UNDEF        = 2,
    DIR_INCLUDE      = 3,
    DIR_INCLUDE_NEXT = 4,
    DIR_IFDEF        = 5,
    DIR_IFNDEF       = 6,
    DIR_IF           = 7,
    DIR_IF_0         = 8,
    DIR_IF_1         = 9,
    DIR_ELIF         = 10,
    DIR_ELSE         = 11,
    DIR_ENDIF        = 12,
    DIR_PRAGMA_ONCE  = 13,
    DIR_ELIF_0       = 14,
    DIR_ELIF_1       = 15,
    DIR_PRAGMA_PACK  = 16,
    // The kinds from here on send a file to k_pp_skeleton.
    DIR_LINE         = 17, // #line, or # 12 "file"
    DIR_ERROR        = 18,
    DIR_WARNING      = 19,
    DIR_BAD          = 20, // unknown, or one the compiler can't honour
};

// What can be wrong with a file; PP_MESSAGES has the texts.
enum PpErr : int32_t {
    PPE_NONE = 0,
    PPE_INCLUDE, PPE_INCLUDE_FORM, PPE_INCLUDE_DEPTH, PPE_ERROR, PPE_DIRECTIVE, PPE_IF, PPE_NO_NAME, PPE_DEFINE, PPE_LINE,
    PPE_OPEN_IF, PPE_ELSE, PPE_ENDIF, PPE_AFTER_ELSE, PPE_OPEN_COMMENT, PPE_IF_DEPTH,
    PPE_OPEN_CALL, PPE_FEW_ARGS, PPE_MANY_ARGS, PPE_TOO_BIG, PPE_COUNTER, PPE_HAS_INCLUDE, PPE_BASE_FILE,
    PPE_OPEN_STR, PPE_OPEN_CHR, PPE_EMPTY_CHR, PPE_STRAY, PPE_INT_SUFFIX, PPE_FLOAT_SUFFIX, PPE_OCTAL, PPE_NO_DIGITS, PPE_IMAGINARY,
    PPE_NO_FLOAT128, PPE_PRAGMA, PPE_PASTE, PPE_HAS,
    PPN_WARNING,     // not an error: #warning
    PPN_HAS_INCLUDE, // not an error: __has_include of a header that is not in the VFS
};
static const char* const PP_MESSAGES[] = {
    "", "", "#include expects \"FILENAME\" or <FILENAME>", "#include nested depth 200 exceeds maximum of 200", "", "invalid preprocessing directive",
    "invalid expression in", "macro names must be identifiers in", "invalid macro definition", "invalid #line directive",
    "unterminated conditional directive", "#else or #elif without #if", "#endif without #if", "#else or #elif after #else", "unterminated comment",
    "too many nested conditional directives",
    "unterminated argument list invoking macro", "too few arguments for macro", "too many arguments for macro", "macro expansion is too large", "__COUNTER__ in a directive is not supported",
    "unsupported argument of __has_include", "",
    "missing terminating \" character", "missing terminating ' character", "empty character constant", "stray character in program",
    "invalid suffix on integer constant", "invalid suffix on floating constant", "invalid digit in octal constant", "no digits in constant or exponent",
    "imaginary constants are not supported", "__float128 constants are not supported", "unsupported pragma", "pasting does not give a valid token in macro",
    "__has_include outside of a directive, or __has_attribute without its argument",
    "", "",
};

enum GapFlags : uint8_t {
    GAP_WS_ONLY          = 1 << 0, // gap contains only whitespace/comments -> emit 0 chunks!
    GAP_RAW_COPY_SAFE    = 1 << 1, // no macro hits, no comments, no \\\n, no __LINE__/__FILE__/__COUNTER__
    GAP_UNBAL_OPEN_PAREN = 1 << 2, // gap has unclosed '(' (only then does Pass 1 need scan_paren_bal!)
    GAP_HAS_HEAVY        = 1 << 3, // gap references a heavy macro (pre-computed in k_vfs_classify_gaps!)
};

enum VmdFlags : uint8_t {
    VMD_EMPTY          = 1 << 0, // body_len == 0 (e.g. __user, __iomem, __rcu, av_cold)
    VMD_SIMPLE_LIT     = 1 << 1, // object-like, no #, no macro hits in body -> direct puts!
    VMD_HAS_HASH       = 1 << 2, // body contains '#' (stringify or ## token paste)
    VMD_FUNC_NO_RESCAN = 1 << 3, // function-like, no #, no non-param macro hits, no param(...) -> direct to out!
    VMD_PASTE_SUFFIX   = 1 << 4, // 1-param `P ## SFX` (e.g. UINT64_C(c) c ## UL) -> direct numeric paste!
    VMD_SIMPLE_INT     = 1 << 5, // object-like single (optionally parenthesized) integer literal -> direct #if eval!
    VMD_FUNC_CONST     = 1 << 6, // function-like, no #, no macros, uses ZERO params (e.g. __compiletime_assert, trace_*)!
    VMD_CALL_WRAPPER   = 1 << 7, // function-like body is strictly `CALLEE(...)` -> live-collapsible if CALLEE -> VMD_FUNC_CONST!
};

enum ChunkFlags : uint8_t {
    CHK_NORMAL        = 0,
    CHK_RAW_COPY_SAFE = 1 << 0,
    CHK_TMPL_BLOB     = 1 << 1,
    CHK_TU_END        = 1 << 2,
    CHK_CACHEABLE     = 1 << 3,
    CHK_HAS_CONT      = 1 << 4, // leader chunk whose macro/paren arg list continues across #if/#else/#endif
    CHK_CONT_PREV     = 1 << 5, // absorbed into preceding CHK_HAS_CONT leader (emits 0 bytes!)
    CHK_HEAVY         = 1 << 6, // contains heavy macro -> scheduled FIRST (LPT) in Pass 2!
    CHK_DROP_LAST     = 1 << 7, // the last pre-split piece of the gap has a chunk of its own
    CHK_LEVEL_SHIFT   = 8,      // bits 8-15: __INCLUDE_LEVEL__
};

struct VfsMacroParam {
    uint64_t hash;
    uint32_t off; // offset in d_vmd_text
    uint32_t len;
};

enum VmdIfKind : uint8_t {
    IFK_NONE         = 0,
    IFK_IS_ENABLED   = 1, // Linux kconfig.h IS_ENABLED(opt)
    IFK_IS_BUILTIN   = 2, // Linux kconfig.h IS_BUILTIN(opt)
    IFK_IS_MODULE    = 3, // Linux kconfig.h IS_MODULE(opt)
    IFK_IS_REACHABLE = 4, // Linux kconfig.h IS_REACHABLE(opt)
    IFK_GNUC_PREREQ  = 5, // glibc __GNUC_PREREQ(maj, min)
    IFK_PREFIX_PASTE = 6, // 1-param `PREFIX ## P0` (e.g. glibc __GLIBC_USE(F) -> __GLIBC_USE_ ## F)
};

enum VmdExtraFlags : uint8_t {
    VMDX_NONE           = 0,
    VMDX_INT_UNSIGNED   = 1 << 0, // simple_int_val is unsigned
    VMDX_IS_LIT_ONE     = 1 << 1, // trimmed body is literally "1" (for Linux kconfig IS_ENABLED/IS_BUILTIN)
    VMDX_FUNC_CONST_INT = 1 << 2, // VMD_FUNC_CONST whose body is a simple integer literal (simple_int_val valid!)
    VMDX_SINGLE_IDENT   = 1 << 3, // object-like macro whose trimmed body is a single identifier (alias candidate!)
    VMDX_PAREN_ARG      = 1 << 4, // VMD_FUNC_NO_RESCAN whose trimmed body is literally `param_k` or `(param_k)`!
    VMDX_SIMPLE_PASTE   = 1 << 5, // 1-param single `PFX##P` or `P##SFX` template with no other macros -> direct emit!
};

// Pre-compiled template segment for VMD_FUNC_NO_RESCAN macros (crushes gf128mul.c / xpmdec.c 5x-10x!)
struct VfsNrSeg {
    uint16_t lit_off;
    uint16_t lit_len;
    int16_t  param_idx; // -1 if trailing literal only
    uint16_t _pad;
};

// Shared immutable macro definition parsed ONCE across entire VFS!
struct VfsMacroDef {
    uint64_t name_hash;
    int64_t  simple_int_val; // pre-parsed integer value for VMD_SIMPLE_INT / VMDX_FUNC_CONST_INT
    uint32_t name_off;       // offset in d_vmd_text
    uint32_t name_len;
    uint32_t body_off;       // offset in d_vmd_text
    uint32_t body_len;
    uint32_t param_start;    // index in d_vmd_params
    uint32_t nr_seg_off;     // index in d_nr_segs (valid when nr_seg_cnt > 0)
    uint16_t nr_seg_cnt;     // number of VfsNrSeg segments for VMD_FUNC_NO_RESCAN
    int16_t  num_params;     // -1 = object-like, >=0 = function-like
    uint8_t  is_variadic;
    uint8_t  has_named_va;
    uint8_t  flags;          // VmdFlags
    uint8_t  paste_sfx_off;
    uint8_t  paste_sfx_len;
    uint8_t  if_kind;        // VmdIfKind
    uint8_t  extra_flags;    // VmdExtraFlags
    uint8_t  _pad_vmd;
    uint32_t if_bc : 31;         // 1 + where the code for its value in an #if is, or 0 without one
    uint32_t if_args_apart : 1;  // the parameters are in parentheses there, so that the arguments may be any expression
};

// Pre-compiled 16-byte #if/#elif bytecode instruction (built ONCE in Pass 0 on all cores)
enum IfBcOp : uint8_t {
    IBC_END            = 0,
    IBC_PUSH_INT       = 1,  // val = int64_t, flags&1 = is_u
    IBC_PUSH_DEFINED   = 2,  // val = hash, aux = vfs.d_data off, len = ident len, flags&1 = negated (!defined)
    IBC_PUSH_IDENT     = 3,  // val = hash, aux = vfs.d_data off, len = ident len
    IBC_CALL_GNUC_PRQ  = 4,  // val = (maj<<16)|min
    IBC_CALL_KCFG      = 5,  // flags = if_kind (1..4), val = hash(OPT), aux = off(OPT), len = len(OPT); next inst = hash(OPT_MODULE)
    IBC_ARG_HASH2      = 6,  // companion slot for IBC_CALL_KCFG: val = hash(OPT_MODULE)
    IBC_CALL_PFX_PASTE = 7,  // __GLIBC_USE(F): val = hash("__GLIBC_USE_"+F), aux = off(F), len = len(F)
    IBC_CALL_UNDEF_CHK = 8,  // ID(...): val = hash(ID), aux = off(ID), len = len(ID) -> 0 if undef, simple_int if VMDX_FUNC_CONST_INT
    IBC_UNARY          = 9,  // flags: 0=+, 1=-, 2=~, 3=!
    IBC_BINOP          = 10, // flags = PpIfOp (IOP_BOR..IOP_MOD)
    IBC_JZ_KEEP        = 11, // short-circuit &&: if top==0 -> top=0, pc=aux; else pop
    IBC_JNZ_KEEP       = 12, // short-circuit ||: if top!=0 -> top=1, pc=aux; else pop
    IBC_TO_BOOL        = 13, // top = (top != 0) ? 1 : 0
    IBC_TERN_JZ        = 14, // pop cond; if cond==0 -> pc=aux
    IBC_JMP            = 15, // pc=aux
    IBC_HAS            = 16, // __has_include(...) and its relatives: flags = the answer, val/aux/len = the operator's name
    IBC_CALL           = 17, // ID(...) with its arguments on the stack: val/aux/len = ID, flags = number << 1 | (each is a number, a name or in parentheses)
    IBC_PARAM          = 18, // the argument number aux of the macro around it
    IBC_AC             = 19, // _AC(number, suffix) of Linux: flags&1 = the suffix makes it unsigned
};

struct alignas(16) IfBcInst {
    uint64_t val;
    uint32_t aux;
    uint16_t len;
    uint8_t  op;
    uint8_t  flags;
};

static constexpr uint16_t PP_HASH_EMPTY = 0xFFFFu;

// Compact 16-byte per-TU epoch-stamped macro version (separate-chained + 16-bit hash tag!)
struct PpMacroVer {
    uint32_t def_id;      // index in d_vmd_defs
    uint32_t def_epoch;
    uint32_t undef_epoch; // UINT32_MAX while active
    uint16_t next;        // next entry in hash bucket (PP_HASH_EMPTY = end)
    uint16_t tag16;       // (uint16_t)(name_hash >> 32) -> 99.998% collision reject without reading sh.defs!
};

struct PpChunk {
    uint32_t tu_id;
    int32_t  file_id;
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t epoch;
    uint32_t flags;       // ChunkFlags
    uint32_t dir_id;      // VfsDirEntry index for d_dir_cache, or UINT32_MAX if uncacheable
};

// How many macros a cached piece of text may depend on. Pieces of the Linux headers name up to several hundred,
// and a piece that is not cached is expanded again for every file.
static constexpr uint32_t PP_MAX_CACHE_DEPS = 1024;
// PpTuState::err_code: a per-file table was full. The host grows it and reruns the pass.
static constexpr int32_t  PP_ERR_MACROS     = -11;
static constexpr int32_t  PP_ERR_CHUNKS     = -12;
static constexpr int32_t  PP_ERR_SCRATCH    = -13;
static constexpr uint32_t PP_MACRO_LIMIT    = 65534u; // macro indices are 16 bits wide

struct HdrCacheMeta {
    uint32_t out_off;
    uint32_t out_len;
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t dep_off;
    uint16_t dep_cnt;
    uint16_t counters;    // how many numbers of __COUNTER__ it uses; they are marks in the text
};

struct HdrCacheDep {
    uint64_t hash;
    uint32_t def_id;      // active VfsMacroDef id, or UINT32_MAX if undefined
    uint32_t _pad;
};

struct PpHdrCacheDev {
    uint32_t*       state;        // [num_buckets * 2]: 0=empty, 1=filling, 2=ready, 3=uncacheable
    HdrCacheMeta*   meta;         // [num_buckets * 2]
    HdrCacheDep*    deps;         // [deps_cap]
    uint32_t*       deps_bump;
    uint32_t        deps_cap;
    char*           buf;          // [buf_cap]
    uint32_t*       buf_bump;
    uint32_t        buf_cap;
    const uint32_t* global_bloom; // VFS-wide macro Bloom filter
    uint32_t        bucket_mask;  // num_buckets - 1 (power of 2)
};

__device__ __forceinline__ uint32_t hc_bucket_of(uint32_t src_off, uint32_t src_len, uint32_t mask) {
    uint64_t k = ((uint64_t)src_off << 24) ^ ((uint64_t)src_len * 0x9e3779b97f4a7c15ULL);
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return (uint32_t)k & mask;
}

// The CPU expands the few pieces that would keep one core of the GPU busy for long, with the same functions. These
// are the ones that HIP has only for the GPU.
#if defined(__HIP_PLATFORM_NVIDIA__)
// nvcc can't tell apart two functions of which one is for the CPU, so each is one function with both in it.
#ifdef __HIP_DEVICE_COMPILE__
#define PP_GPU_OR_CPU(gpu, cpu) return gpu
#else
#define PP_GPU_OR_CPU(gpu, cpu) return cpu
#endif
// A plain load, as on AMD: some of the pointers are to shared memory, which __ldg() of CUDA can't read.
template <typename T> __host__ __device__ __forceinline__ T pp_ldg(const T* p) { return *p; }
__host__ __device__ __forceinline__ int pp_popcll(unsigned long long v) { PP_GPU_OR_CPU(__popcll(v), __builtin_popcountll(v)); }
__host__ __device__ __forceinline__ uint32_t pp_funnelshift_r(uint32_t lo, uint32_t hi, uint32_t n) {
    PP_GPU_OR_CPU(__funnelshift_r(lo, hi, n), (uint32_t)(((uint64_t)hi << 32 | lo) >> (n & 31u)));
}
#undef PP_GPU_OR_CPU
#define __ldg pp_ldg
#define __popcll pp_popcll
#define __funnelshift_r pp_funnelshift_r
#else
template <typename T> __host__ __forceinline__ T __ldg(const T* p) { return *p; }
__host__ __forceinline__ int __popcll(unsigned long long v) { return __builtin_popcountll(v); }
__host__ __forceinline__ uint32_t __funnelshift_r(uint32_t lo, uint32_t hi, uint32_t n) { return (uint32_t)(((uint64_t)hi << 32 | lo) >> (n & 31u)); }
#endif

struct PpDepLog {
    uint64_t hash[PP_MAX_CACHE_DEPS];
    uint32_t def_id[PP_MAX_CACHE_DEPS];
    static constexpr uint32_t HTAB = PP_MAX_CACHE_DEPS * 2u;
    uint16_t htab[HTAB]; // open-addressed O(1) index into hash[] (0xFFFF = empty)
    uint32_t cnt;
    bool     overflow;

    __host__ __device__ __forceinline__ void reset() {
        cnt = 0;
        overflow = false;
        uint32_t* p32 = (uint32_t*)htab;
        for (uint32_t i = 0; i < HTAB / 2u; i++) p32[i] = 0xFFFFFFFFu;
    }

    __host__ __device__ __forceinline__ void record(uint64_t h, uint32_t did) {
        if (overflow) return;
        uint32_t slot = (uint32_t)(h ^ (h >> 17)) & (HTAB - 1u);
        for (uint32_t p = 0; p < HTAB; p++) {
            uint16_t idx = htab[(slot + p) & (HTAB - 1u)];
            if (idx == 0xFFFFu) {
                if (cnt < PP_MAX_CACHE_DEPS) {
                    htab[(slot + p) & (HTAB - 1u)] = (uint16_t)cnt;
                    hash[cnt] = h;
                    def_id[cnt] = did;
                    cnt++;
                } else {
                    overflow = true;
                }
                return;
            }
            if (hash[idx] == h) {
                if (def_id[idx] != did) overflow = true;
                return;
            }
        }
        overflow = true;
    }
};

__host__ __device__ __forceinline__ uint32_t ld_acquire_u32(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_NVIDIA__)
    const uint32_t v = *(const volatile uint32_t*)p; // nvcc takes __atomic_load_n() for a function of the CPU
    __threadfence();
    return v;
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

__host__ __device__ __forceinline__ void st_release_u32(uint32_t* p, uint32_t v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_NVIDIA__)
    __threadfence();
    *(volatile uint32_t*)p = v;
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

struct PpTuState {
    uint16_t*   hash_head;
    uint32_t    hash_cap;
    PpMacroVer* macros;
    uint32_t    num_macros;
    uint32_t    max_macros;
    uint32_t*   bloom;       // [PP_BLOOM_WORDS] = 16 KB per TU
    uint32_t*   pragma_once;
    uint32_t    epoch;
    int32_t     err_code;
    uint32_t*   seen;     // bit per file: included at least once, for make dependencies
    int32_t     base_fid; // the main file, for __BASE_FILE__; -1 in the -include files, which are expanded once for all
};

// Something to tell the user about a file. The slots [0, num_tus) hold the error that ended each
// file, the ones after them warnings and questions.
struct PpNote {
    int32_t  code;     // PpErr
    uint32_t tu;
    int32_t  file_id;  // as PpChunk::file_id
    uint32_t line;
    uint32_t off, len; // the text of a directive in vfs.d_data
    uint16_t quoted, next;
    uint32_t name_len;
    char     name[220]; // of a header
};
struct PpNotes {
    PpNote*   list;
    uint32_t* count; // of the slots after the first num_tus
    uint32_t  num_tus, cap;

    __host__ __device__ PpNote* add() const {
#if defined(__HIP_DEVICE_COMPILE__)
        const uint32_t k = atomicAdd(count, 1u);
        return num_tus + k < cap ? list + num_tus + k : nullptr;
#else
        return nullptr; // only for #if, which the CPU does not evaluate
#endif
    }
};

// ftlc-style Per-Header Pass-1 Macro-Batch Replay Log (16B uint4 actions, persists across waves!)
enum PpP1ActKind : uint8_t {
    P1ACT_DEF         = 0,
    P1ACT_UNDEF       = 1,
    P1ACT_INC         = 2,
    P1ACT_CHUNK       = 3,
    P1ACT_PRAGMA_PACK = 4,
};

struct alignas(16) PpP1Act {
    uint64_t w0; // DEF: name_hash | UNDEF: arg_hash | INC: target_fid | CHUNK/PACK: (src_len<<32)|src_off
    uint32_t w1; // DEF: def_id    | UNDEF: arg_off  | INC: 0          | CHUNK: dir_id | PACK: 0
    uint32_t w2; // bits 0..23: line_start/arg_len | bits 24..27: cflags | bits 28..31: PpP1ActKind
};

struct PpP1HdrMeta {
    uint32_t act_off;
    uint32_t act_cnt;
    uint32_t dep_off;
    uint32_t dep_cnt;
};

struct PpP1HdrCache {
    uint32_t*     state;    // [num_files]: 0=empty, 1=recording, 2=ready, 3=uncacheable
    PpP1HdrMeta*  meta;     // [num_files]
    PpP1Act*      acts;     // [acts_cap]
    HdrCacheDep*  deps;     // [deps_cap]
    uint32_t*     bumps;    // [0]=act_bump, [1]=dep_bump, [2]=replay_hits, [3]=fills
    uint32_t      acts_cap;
    uint32_t      deps_cap;
};

// Dep-verified per-directive #if/#elif fallback memoization cache (eliminates repeated slow #if fallbacks!)
struct PpIfFbMeta {
    uint32_t dep_off;
    uint16_t dep_cnt;
    uint8_t  res_bool;
    uint8_t  _pad;
};

struct PpIfFbCache {
    uint32_t*    state;    // [total_dirs]: 0=empty, 1=filling, 2=ready, 3=uncacheable
    PpIfFbMeta*  meta;     // [total_dirs]
    HdrCacheDep* deps;     // [deps_cap]
    uint32_t*    dep_bump;
    uint32_t     deps_cap;
    const uint32_t* global_bloom;
};

struct PpVfsShared {
    const VfsMacroDef*   defs;
    const VfsMacroParam* params;
    const char*          text;
    const char*          tmpl_pp_buf;
    uint32_t             tmpl_pp_len;
    const IfBcInst*      if_bc;
    const VfsNrSeg*      nr_segs;
    uint8_t                 chars;
    PpNotes              notes;
    bool                 assembler = false; // `# text' is a comment, and ## may join anything
    const uint32_t*      digit_names = nullptr; // Bloom filter for pp_mark_matters(), or null: no marks
};

// Enriched VFS Directive Entry (built ONCE in Pass 0!)
struct VfsDirEntry {
    uint32_t global_start;
    uint32_t global_hash;
    uint32_t global_end;
    uint32_t global_nl;
    uint32_t end_global_nl;
    uint64_t arg_hash;      // pre-hashed ident for IFDEF/IFNDEF/UNDEF
    uint32_t arg_off;       // offset in vfs.d_data (for IFDEF/IFNDEF/UNDEF)
    uint32_t arg_len;
    int32_t  resolved_fid;  // >=0 resolved include, -1 missing, -2 computed macro include
    uint32_t alt_dir_idx;   // O(1) jump to matching #elif/#else/#endif on false branch
    uint32_t endif_dir_idx; // O(1) jump to matching #endif when skipping taken branch
    uint32_t macro_def_id;  // index into d_vmd_defs for DIR_DEFINE
    uint8_t  kind;          // DirKind
    uint8_t  gap_flags;     // GapFlags for gap preceding this directive
    uint8_t  _pad[2];
};

// Lock-free per-thread bump-stack scratchpad in VRAM
struct PpScratch {
    char*    base;
    uint32_t pos;
    uint32_t cap;

    __host__ __device__ __forceinline__ uint32_t mark() const { return pos; }
    __host__ __device__ __forceinline__ void restore(uint32_t m) { pos = m; }
    __host__ __device__ __forceinline__ char* alloc(uint32_t bytes, uint32_t& out_cap) {
        pos = (pos + 7u) & ~7u;
        uint32_t rem = (pos < cap) ? (cap - pos) : 0;
        uint32_t take = (bytes < rem) ? bytes : rem;
        char* ptr = base + pos;
        pos += (take + 7u) & ~7u;
        out_cap = take;
        return ptr;
    }
};

__host__ __device__ __forceinline__ void bloom_set(uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    bloom[b1 >> 5] |= (1u << (b1 & 31));
    bloom[b2 >> 5] |= (1u << (b2 & 31));
}

__device__ __forceinline__ void bloom_set_atomic(uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    atomicOr(&bloom[b1 >> 5], 1u << (b1 & 31));
    atomicOr(&bloom[b2 >> 5], 1u << (b2 & 31));
}

__host__ __device__ __forceinline__ bool bloom_test(const uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    return ((bloom[b1 >> 5] >> (b1 & 31)) & 1u) && ((bloom[b2 >> 5] >> (b2 & 31)) & 1u);
}

__host__ __device__ __forceinline__ bool bloom_test_ldg(const uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    return ((__ldg(&bloom[b1 >> 5]) >> (b1 & 31)) & 1u) && ((__ldg(&bloom[b2 >> 5]) >> (b2 & 31)) & 1u);
}

// ============================================================
// VFS Path Normalization & Lookup
// ============================================================
__host__ __device__ __noinline__ uint32_t dev_norm_join_path(
    const char* dir, uint32_t dir_len,
    const char* rel, uint32_t rel_len,
    char* out, uint32_t out_cap)
{
    char tmp[384];
    uint32_t tlen = 0;
    if (rel_len > 0 && rel[0] == '/') {
        for (uint32_t i = 0; i < rel_len && tlen + 1 < 384; i++) tmp[tlen++] = rel[i];
    } else {
        for (uint32_t i = 0; i < dir_len && tlen + 1 < 384; i++) tmp[tlen++] = dir[i];
        if (tlen > 0 && tmp[tlen - 1] != '/' && tlen + 1 < 384) tmp[tlen++] = '/';
        for (uint32_t i = 0; i < rel_len && tlen + 1 < 384; i++) tmp[tlen++] = rel[i];
    }

    uint16_t seg_s[32], seg_l[32];
    int nseg = 0;
    bool abs = (tlen > 0 && tmp[0] == '/');
    uint32_t i = 0;
    while (i < tlen) {
        while (i < tlen && tmp[i] == '/') i++;
        uint32_t j = i;
        while (j < tlen && tmp[j] != '/') j++;
        uint32_t sl = j - i;
        if (sl > 0) {
            if (sl == 1 && tmp[i] == '.') {
            } else if (sl == 2 && tmp[i] == '.' && tmp[i+1] == '.') {
                if (nseg > 0) nseg--;
            } else if (nseg < 32) {
                seg_s[nseg] = (uint16_t)i;
                seg_l[nseg] = (uint16_t)sl;
                nseg++;
            }
        }
        i = j;
    }

    uint32_t o = 0;
    if (abs && o < out_cap) out[o++] = '/';
    for (int k = 0; k < nseg; k++) {
        if (k > 0 && o < out_cap) out[o++] = '/';
        for (uint32_t c = 0; c < seg_l[k] && o < out_cap; c++) out[o++] = tmp[seg_s[k] + c];
    }
    return o;
}

__host__ __device__ __noinline__ int32_t vfs_lookup_path(const GpuVfs& vfs, const char* path, uint32_t len) {
    uint64_t h = fnv1a_hash(path, len);
    uint32_t mask = vfs.hash_cap - 1;
    uint32_t slot = (uint32_t)(h & mask);
    for (uint32_t probe = 0; probe < vfs.hash_cap; probe++) {
        const VfsLookupSlot& s = vfs.d_hash[slot];
        if (s.file_id < 0) return -1;
        if (s.key_hash == h && s.key_len == len &&
            dev_streq(vfs.d_paths + s.key_off, s.key_len, path, len)) {
            return s.file_id;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

// `unit` is the C file that is compiled, or -1 if that is not known. The result is then -2 if it depends on it.
__host__ __device__ __noinline__ int32_t vfs_resolve_include(
    const GpuVfs& vfs, int32_t cur_file_id,
    const char* rel, uint32_t rel_len,
    bool is_quoted, bool is_next, int32_t unit)
{
    char cand[384];
    int32_t cur_inc_dir = (cur_file_id >= 0) ? vfs.d_files[cur_file_id].include_dir_id : -1;

    if (is_quoted && !is_next && cur_file_id >= 0) {
        const VfsFileEntry& cf = vfs.d_files[cur_file_id];
        uint32_t clen = dev_norm_join_path(vfs.d_paths + cf.dir_off, cf.dir_len, rel, rel_len, cand, 384);
        int32_t id = vfs_lookup_path(vfs, cand, clen);
        if (id >= 0) return id;
    }

    int start_dir = is_next ? (cur_inc_dir + 1) : 0;
    if (start_dir < 0) start_dir = 0;
    const bool unknown = vfs.own_hi > vfs.own_lo && unit < 0;
    const uint32_t own_from = unit >= 0 ? vfs.d_files[unit].guard_off : 0u, own_to = unit >= 0 ? own_from + vfs.d_files[unit].guard_len : 0u;
    for (int d = start_dir; d < (int)vfs.num_inc_dirs; d++) {
        const bool own = (uint32_t)d >= vfs.own_lo && (uint32_t)d < vfs.own_hi;
        if (own && !unknown && ((uint32_t)d < own_from || (uint32_t)d >= own_to)) {
            d = (int)((uint32_t)d < own_from ? own_from : vfs.own_hi) - 1;
            continue;
        }
        const char* idir = vfs.d_paths + vfs.d_inc_off[d];
        uint32_t ilen = vfs.d_inc_len[d];
        if (ilen >> 31) { // -iquote
            if (!is_quoted) continue;
            ilen &= 0x7FFFFFFFu;
        }
        uint32_t clen = dev_norm_join_path(idir, ilen, rel, rel_len, cand, 384);
        int32_t id = vfs_lookup_path(vfs, cand, clen);
        if (id >= 0) return own && unknown ? -2 : id;
    }
    return -1;
}

// ============================================================
// Macro Table Operations (Epoch-Aware, Compact Shared VfsMacroDef)
// ============================================================
// Fast 4-byte funnel-shifted read-only global string compare (4x fewer __ldg serial latencies on long macro names!)
__host__ __device__ __forceinline__ bool pp_streq_global(const char* a, const char* b, uint32_t len) {
    uint32_t i = 0;
    if (len >= 4u) {
        uint32_t end4 = len & ~3u;
        uint32_t am = (uint32_t)((uintptr_t)a & 3u);
        uint32_t bm = (uint32_t)((uintptr_t)b & 3u);
        const uint32_t* ap = (const uint32_t*)((uintptr_t)a & ~uintptr_t(3u));
        const uint32_t* bp = (const uint32_t*)((uintptr_t)b & ~uintptr_t(3u));
        uint32_t ash = am << 3, bsh = bm << 3;
        uint32_t aw0 = __ldg(ap++);
        uint32_t bw0 = __ldg(bp++);
        for (; i < end4; i += 4u) {
            uint32_t wa = aw0;
            if (am) { uint32_t aw1 = __ldg(ap++); wa = __funnelshift_r(aw0, aw1, ash); aw0 = aw1; }
            else if (i + 4u < end4) aw0 = __ldg(ap++);
            uint32_t wb = bw0;
            if (bm) { uint32_t bw1 = __ldg(bp++); wb = __funnelshift_r(bw0, bw1, bsh); bw0 = bw1; }
            else if (i + 4u < end4) bw0 = __ldg(bp++);
            if (wa != wb) return false;
        }
    }
    for (; i < len; i++) {
        if (__ldg(&a[i]) != __ldg(&b[i])) return false;
    }
    return true;
}

// Fast 4-byte funnel-shifted generic string compare (works on both global and local/stack pointers!)
__host__ __device__ __forceinline__ bool pp_streq_fast(const char* a, const char* b, uint32_t len) {
    uint32_t i = 0;
    if (len >= 4u) {
        uint32_t end4 = len & ~3u;
        uint32_t am = (uint32_t)((uintptr_t)a & 3u);
        uint32_t bm = (uint32_t)((uintptr_t)b & 3u);
        const uint32_t* ap = (const uint32_t*)((uintptr_t)a & ~uintptr_t(3u));
        const uint32_t* bp = (const uint32_t*)((uintptr_t)b & ~uintptr_t(3u));
        uint32_t ash = am << 3, bsh = bm << 3;
        uint32_t aw0 = *ap++;
        uint32_t bw0 = *bp++;
        for (; i < end4; i += 4u) {
            uint32_t wa = aw0;
            if (am) { uint32_t aw1 = *ap++; wa = __funnelshift_r(aw0, aw1, ash); aw0 = aw1; }
            else if (i + 4u < end4) aw0 = *ap++;
            uint32_t wb = bw0;
            if (bm) { uint32_t bw1 = *bp++; wb = __funnelshift_r(bw0, bw1, bsh); bw0 = bw1; }
            else if (i + 4u < end4) bw0 = *bp++;
            if (wa != wb) return false;
        }
    }
    for (; i < len; i++) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

__host__ __device__ __noinline__ int32_t pp_find_macro_epoch(
    const PpTuState& st, const PpVfsShared& sh,
    const char* name, uint32_t len, uint64_t h, uint32_t query_epoch)
{
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st.macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= query_epoch && query_epoch < mv.undef_epoch) {
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == h && hd.name_len == len &&
                pp_streq_fast(sh.text + hd.name_off, name, len)) {
                return (int32_t)cur;
            }
        }
        cur = mv.next;
    }
    return -1;
}

__host__ __device__ __forceinline__ void pp_undef_macro(
    PpTuState& st, const PpVfsShared& sh,
    const char* name, uint32_t len, uint64_t h)
{
    if (!bloom_test(st.bloom, PP_BLOOM_MASK, h)) return; // O(1) Bloom short-circuit!
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        PpMacroVer& mv = st.macros[cur];
        if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag) {
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == h && hd.name_len == len &&
                pp_streq_fast(sh.text + hd.name_off, name, len)) {
                st.epoch++;
                mv.undef_epoch = st.epoch;
                return;
            }
        }
        cur = mv.next;
    }
}

__host__ __device__ __forceinline__ void pp_install_macro_def(
    PpTuState& st, const PpVfsShared& sh, uint32_t def_id, uint64_t pre_nh = 0ULL)
{
    if (st.num_macros >= st.max_macros || st.num_macros >= 65534u) { st.err_code = PP_ERR_MACROS; return; }
    uint64_t nh = pre_nh ? pre_nh : sh.defs[def_id].name_hash;
    uint16_t tag = (uint16_t)(nh >> 32);
    uint32_t b = (uint32_t)(nh & (st.hash_cap - 1u));
    uint16_t head = st.hash_head[b];
    if (head == PP_HASH_EMPTY || !bloom_test(st.bloom, PP_BLOOM_MASK, nh)) {
        // Guaranteed brand-new macro -> ZERO chain walk, ZERO sh.defs/sh.text reads, single 128-bit STG.128!
        uint32_t ep = ++st.epoch;
        uint32_t mid = st.num_macros++;
        *(uint4*)&st.macros[mid] = make_uint4(def_id, ep, UINT32_MAX, (uint32_t)head | ((uint32_t)tag << 16));
        st.hash_head[b] = (uint16_t)mid;
        bloom_set(st.bloom, PP_BLOOM_MASK, nh);
        return;
    }
    const VfsMacroDef& nd = sh.defs[def_id];
    uint16_t cur = head;
    while (cur != PP_HASH_EMPTY) {
        PpMacroVer& mv = st.macros[cur];
        if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag) {
            if (mv.def_id == def_id) return; // Identical active def -> skip redundant install!
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == nh && hd.name_len == nd.name_len &&
                pp_streq_global(sh.text + hd.name_off, sh.text + nd.name_off, nd.name_len)) {
                st.epoch++;
                mv.undef_epoch = st.epoch;
                uint32_t mid = st.num_macros++;
                st.macros[mid] = {def_id, st.epoch, UINT32_MAX, head, tag};
                st.hash_head[b] = (uint16_t)mid;
                return;
            }
        }
        cur = mv.next;
    }
    st.epoch++;
    uint32_t mid = st.num_macros++;
    st.macros[mid] = {def_id, st.epoch, UINT32_MAX, head, tag};
    st.hash_head[b] = (uint16_t)mid;
    bloom_set(st.bloom, PP_BLOOM_MASK, nh);
}

// ============================================================
// Output Buffer Helper (Always Tracks Exact Required Length!)
// ============================================================
__host__ __device__ __noinline__ void pp_copy_long(char* d, const char* s, uint32_t take) {
    uint32_t i = 0;
    while (i < take && (((uintptr_t)(d + i)) & 3u) != 0u) { d[i] = s[i]; i++; }
    uint32_t rem = take - i;
    if (rem >= 4u) {
        uint32_t end4 = i + (rem & ~3u);
        uint32_t s_mis = (uint32_t)(((uintptr_t)(s + i)) & 3u);
        if (s_mis == 0u) {
            for (; i < end4; i += 4u) *(uint32_t*)(d + i) = *(const uint32_t*)(s + i);
        } else {
            const uint32_t* sp = (const uint32_t*)(((uintptr_t)(s + i)) & ~uintptr_t(3u));
            uint32_t sh = s_mis << 3;
            uint32_t w0 = *sp++;
            for (; i < end4; i += 4u) {
                uint32_t w1 = *sp++;
                *(uint32_t*)(d + i) = __funnelshift_r(w0, w1, sh);
                w0 = w1;
            }
        }
    }
    for (; i < take; i++) d[i] = s[i];
}

struct PpOutBuf {
    char*    buf;
    uint32_t cap;
    uint32_t len;
    bool     overflow;

    __host__ __device__ __forceinline__ void putc(char c) {
        if (len < cap) buf[len] = c;
        else overflow = true;
        len++;
    }
    __host__ __device__ __forceinline__ void puts(const char* s, uint32_t n) {
        uint32_t avail = (len < cap) ? (cap - len) : 0u;
        uint32_t take  = (n < avail) ? n : avail;
        char* d = buf + len;
        if (take >= 16u) {
            pp_copy_long(d, s, take);
        } else {
            for (uint32_t i = 0; i < take; i++) d[i] = s[i];
        }
        if (take < n) overflow = true;
        len += n;
    }
    __host__ __device__ __forceinline__ void put_uint(uint32_t v) {
        char tmp[16];
        int k = 0;
        if (v == 0) tmp[k++] = '0';
        else { while (v > 0) { tmp[k++] = '0' + (v % 10); v /= 10; } }
        for (int i = k - 1; i >= 0; i--) putc(tmp[i]);
    }
};

struct PpSpanSkip {
    uint32_t s;
    uint32_t e;
};

__host__ __device__ __forceinline__ int hideset_index(const int32_t* hs, int hs_len, int32_t mid) {
    for (int i = 0; i < hs_len; i++) if (hs[i] == mid) return i;
    return -1;
}

__host__ __device__ __forceinline__ bool hideset_contains(const int32_t* hs, int hs_len, int32_t mid) {
    return hideset_index(hs, hs_len, mid) >= 0;
}

// Put in front of a macro's name that turned up while that macro was being expanded. C forbids
// expanding such a name ever again (C99 6.10.3.4p2), but the text is scanned again when it is an
// argument or the result of another macro. No valid source has this byte outside a literal, and
// the lexer reads it as a space.
static constexpr char PP_PAINT = '\x01';

// Keeps an expansion apart from the text around it, so that the lexer can't join two tokens. The
// source had no space there, so # leaves it out.
static constexpr char PP_SEP = '\x02';

// A name that is pasted with ## becomes a new token, which may expand.
__host__ __device__ __forceinline__ void pp_unpaint_tail(PpOutBuf& out) {
    if (out.len == 0 || out.len > out.cap) return;
    uint32_t s = out.len;
    while (s > 0 && is_ident_cont_ch((unsigned char)out.buf[s - 1])) s--;
    if (s == 0 || s == out.len || out.buf[s - 1] != PP_PAINT) return;
    for (uint32_t k = s; k < out.len; k++) out.buf[k - 1] = out.buf[k];
    out.len--;
}

// Paints a macro's name in out[s0, len), the expansion of one of its arguments, for the paths that
// skip the scan of the finished text. Only a name without a "(" after it can still be there.
__host__ __device__ __noinline__ void pp_paint_name(PpOutBuf& out, uint32_t s0, const char* name, uint32_t name_len) {
    uint32_t i = s0;
    while (i < out.len && out.len < out.cap) {
        const char c = out.buf[i];
        if (c == '"' || c == '\'') {
            i++;
            while (i < out.len && out.buf[i] != c) i += (out.buf[i] == '\\') ? 2 : 1;
            i++;
            continue;
        }
        if (!is_ident_cont_ch((unsigned char)c)) { i++; continue; }
        uint32_t j = i + 1;
        while (j < out.len && is_ident_cont_ch((unsigned char)out.buf[j])) j++;
        if (j - i == name_len && dev_streq(out.buf + i, name_len, name, name_len) &&
            !(i > s0 && out.buf[i - 1] == PP_PAINT)) {
            for (uint32_t k = out.len; k > i; k--) out.buf[k] = out.buf[k - 1];
            out.buf[i] = PP_PAINT;
            out.len++;
            j++;
        }
        i = j;
    }
}

__host__ __device__ __forceinline__ uint32_t pp_remove_paint(char* buf, uint32_t len) {
    uint32_t n = 0;
    for (uint32_t k = 0; k < len; k++) if (buf[k] != PP_PAINT) buf[n++] = buf[k];
    return n;
}

// 256-byte character class LUT in constant cache (1-cycle L1C hit vs 15 serial branches!)
// 0=PASS (emit verbatim), 1=IDENT_START (a-zA-Z_$), 2=DIGIT (0-9), 3=SPECIAL (\0,PP_PAINT,\n,\\,/,\",')
SHARED_TABLE(uint8_t, PP_CC, 256,
    3,3,0,0,0,0,0,0, 0,0,3,0,0,0,0,0, // 0x00..0x0F (\0=3, PP_PAINT=3, \n=3)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x10..0x1F
    0,0,3,0,1,0,0,3, 0,0,0,0,0,0,0,3, // 0x20..0x2F ("=3, $=1, '=3, /=3)
    2,2,2,2,2,2,2,2, 2,2,0,0,0,0,0,0, // 0x30..0x3F (0-9=2)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x40..0x4F (A-O=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,3,0,0,1, // 0x50..0x5F (P-Z=1, \=3, _=1)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x60..0x6F (a-o=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,0,0,0,0, // 0x70..0x7F (p-z=1)
    1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1
)
#if defined(__HIP_PLATFORM_NVIDIA__) && defined(__HIP_DEVICE_COMPILE__)
#define PP_CC PP_CC_GPU
#endif

// 256-byte LUT for pp_collect_func_args: 0=plain char (skip in tight loop), 1=special (\n, ", ', (, ), ,, /, \)
SHARED_TABLE(uint8_t, PP_ARG_CC, 256,
    0,0,0,0,0,0,0,0, 0,0,1,0,0,0,0,0, // 0x00..0x0F (\n=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x10..0x1F
    0,0,1,0,0,0,0,1, 1,1,0,0,1,0,0,1, // 0x20..0x2F ("=1, '=1, (=1, )=1, ,=1, /=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x30..0x3F
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x40..0x4F
    0,0,0,0,0,0,0,0, 0,0,0,0,1,0,0,0, // 0x50..0x5F (\=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x60..0x6F
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x70..0x7F
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0
)
#if defined(__HIP_PLATFORM_NVIDIA__) && defined(__HIP_DEVICE_COMPILE__)
#define PP_ARG_CC PP_ARG_CC_GPU
#endif

// Cross-frame per-worker 64-entry hideset-independent call memoization cache for Pass 2 stragglers
// (works BOTH in root_out_buf AND inside sub_buf via 16KB per-worker text pool -> collapses mm/debug.c gfpflag_names,
//  UL(1)/BIT(...), printk.c this_cpu_xchg, IP6_*_STATS, blk-flush, tcp.h WARN_ONCE!)
static constexpr uint32_t PP_CCACHE_SIZE     = 128;
static constexpr uint32_t PP_CCACHE_MASK     = 127;
static constexpr uint32_t PP_CCACHE_TEXT_CAP = 32768;

struct PpCallCacheEntry {
    uint64_t h1;
    uint64_t h2;
    uint64_t exp_bloom[4]; // 256-bit 2-hash bloom of macro `mid`s expanded inside call (<6% FP at 50 macros, 32B!)
    uint32_t def_id;
    uint32_t arg_len;      // UINT32_MAX for object-like macros
    uint32_t out_off;      // bit 31 = 1 -> root_out_buf + (out_off & 0x7FFFFFFF), bit 31 = 0 -> cc_text + out_off
    uint32_t out_len;
    uint32_t tag;          // chunk sequence counter -> O(1) invalidation between chunks!
    uint32_t _pad;
};

struct PpCallCache {
    PpCallCacheEntry entries[PP_CCACHE_SIZE];
    uint32_t         seq;
    uint32_t         text_pos;
};

__host__ __device__ __forceinline__ void pp_exp_bloom_set(uint64_t eb[4], int32_t mid) {
    uint32_t m = (uint32_t)mid;
    uint32_t b1 = m & 255u;
    uint32_t b2 = ((m * 2654435761u) >> 24) & 255u;
    eb[b1 >> 6] |= (1ULL << (b1 & 63u));
    eb[b2 >> 6] |= (1ULL << (b2 & 63u));
}

__host__ __device__ __forceinline__ bool pp_exp_bloom_test(const uint64_t eb[4], int32_t mid) {
    uint32_t m = (uint32_t)mid;
    uint32_t b1 = m & 255u;
    uint32_t b2 = ((m * 2654435761u) >> 24) & 255u;
    return (((eb[b1 >> 6] >> (b1 & 63u)) & 1ULL) != 0ULL) &&
           (((eb[b2 >> 6] >> (b2 & 63u)) & 1ULL) != 0ULL);
}

__host__ __device__ __noinline__ bool pp_ccache_lookup(
    const PpCallCache* cc, const char* cc_text, const char* root_out,
    uint32_t def_id, const char* a, uint32_t alen,
    const int32_t* eff_hs, int eff_hs_len,
    uint64_t& out_h1, uint64_t& out_h2, uint32_t& out_slot,
    const char*& out_ptr, uint32_t& out_len)
{
    uint32_t a1 = 2166136261u, a2 = 5381u ^ alen;
    uint32_t b1 = 0x9e3779b9u ^ def_id, b2 = 0x85ebca6bu ^ (alen * 2654435761u);
    if (a && alen != UINT32_MAX) {
        for (uint32_t q = 0; q < alen; q++) {
            uint32_t ch = (uint32_t)(unsigned char)__ldg(a + q);
            a1 = (a1 ^ ch) * 16777619u;
            a2 = ((a2 << 5) + a2) ^ ch;
            b1 = ch + (b1 << 6) + (b1 << 16) - b1;
            b2 = (b2 ^ (ch * 0x27d4eb2du)) * 2246822519u;
        }
    }
    uint64_t h1 = ((uint64_t)a1 << 32) | (uint64_t)a2;
    uint64_t h2 = ((uint64_t)b1 << 32) | (uint64_t)b2;
    uint32_t slot = (a1 ^ a2 ^ (def_id * 2654435761u)) & PP_CCACHE_MASK;
    out_h1 = h1; out_h2 = h2; out_slot = slot;
    const PpCallCacheEntry& ce = cc->entries[slot];
    if (ce.tag != cc->seq || ce.def_id != def_id || ce.arg_len != alen || ce.h1 != h1 || ce.h2 != h2) {
        return false;
    }
    if (eff_hs_len > 0) {
        // 100% sound hideset-independence check: verify NO macro in caller's hideset was expanded inside cached call!
        for (int k = 0; k < eff_hs_len; k++) {
            if (pp_exp_bloom_test(ce.exp_bloom, eff_hs[k])) return false;
        }
    }
    if (ce.out_off & 0x80000000u) {
        if (!root_out) return false;
        out_ptr = root_out + (ce.out_off & 0x7FFFFFFFu);
    } else {
        if (!cc_text) return false;
        out_ptr = cc_text + ce.out_off;
    }
    out_len = ce.out_len;
    return true;
}

__host__ __device__ __noinline__ void pp_ccache_store(
    PpCallCache* cc, char* cc_text, const char* root_out,
    uint32_t slot, uint64_t h1, uint64_t h2, const uint64_t exp_bloom[4],
    uint32_t def_id, uint32_t arg_len, const char* src_buf, uint32_t src_off, uint32_t out_len)
{
    uint32_t stored_off = 0u;
    if (cc_text && out_len <= 1024u && cc->text_pos + out_len <= PP_CCACHE_TEXT_CAP) {
        uint32_t tp = cc->text_pos;
        const char* sp = src_buf + src_off;
        char* dp = cc_text + tp;
        for (uint32_t k = 0; k < out_len; k++) dp[k] = sp[k];
        cc->text_pos = (tp + out_len + 3u) & ~3u;
        stored_off = tp;
    } else if (root_out && src_buf == root_out && src_off < 0x80000000u) {
        stored_off = src_off | 0x80000000u;
    } else {
        return;
    }
    PpCallCacheEntry& ce = cc->entries[slot];
    ce.h1 = h1; ce.h2 = h2;
    ce.exp_bloom[0] = exp_bloom[0]; ce.exp_bloom[1] = exp_bloom[1];
    ce.exp_bloom[2] = exp_bloom[2]; ce.exp_bloom[3] = exp_bloom[3];
    ce.def_id = def_id; ce.arg_len = arg_len; ce.out_off = stored_off; ce.out_len = out_len;
    ce.tag = cc->seq; ce._pad = 0u;
}

// Stands for a number of __COUNTER__ while it is not known how many the text before has used: a 0, this byte and six
// digits, the how manieth in its piece of text it is. That way the text of a header is the same in every file. No
// valid source has this byte outside a literal, and if a file has it anyway nothing is marked. The preprocessor takes
// it for a part of a name or number, as all bytes above 127.
static constexpr unsigned char PP_CTR_MARK = 0xFE;
static constexpr uint32_t PP_CTR_WIDTH = 8u, PP_CTR_MAX = 999999u;
__host__ __device__ __noinline__ void pp_put_counter_mark(PpOutBuf& out, uint32_t k) {
    out.putc('0'); out.putc((char)PP_CTR_MARK);
    for (uint32_t d = 100000u; d; d /= 10u) out.putc((char)('0' + k / d % 10u));
}
__host__ __device__ __forceinline__ uint64_t pp_digit_hash(uint64_t h, unsigned char c) { return (h ^ c) * 1099511628211ULL; }
static constexpr uint64_t PP_DIGIT_SEED = 14695981039346656037ULL;
static constexpr uint32_t PP_DIGIT_WORDS = 1u << 17, PP_DIGIT_MASK = PP_DIGIT_WORDS * 32u - 1u;
// Is there a mark in a name, and is there a macro that has the same name with some number there, as NAME_ ## __COUNTER__
// and a macro NAME_3? Then the text depends on the number.
__host__ __device__ __noinline__ bool pp_mark_matters(const char* name, uint32_t len, const uint32_t* digit_names) {
    uint64_t h = PP_DIGIT_SEED;
    uint32_t marks = 0;
    for (uint32_t k = 0; k < len; k++) {
        const bool mark = k + 1u < len && (unsigned char)name[k + 1u] == PP_CTR_MARK;
        h = pp_digit_hash(h, mark ? PP_CTR_MARK : (unsigned char)name[k]);
        if (mark) { marks++; k += PP_CTR_WIDTH - 1u; }
    }
    return marks > 1u || (marks == 1u && bloom_test(digit_names, PP_DIGIT_MASK, h));
}

// What an expansion needs to know and what it found out.
struct PpExpCtx {
    const PpTuState*   st;
    const PpVfsShared* sh;
    const GpuVfs*      vfs;
    const uint32_t*    bloom;
    PpScratch*         scr;
    PpDepLog*          deps;
    const uint32_t*    gbloom;
    int32_t            file_id;
    uint32_t           epoch;
    const uint32_t*    mut_bloom = nullptr;   // stop with hit_mut at a macro that is in here
    bool               hit_mut = false;
    bool               for_if_expr = false;   // the line of an #if: `defined` and __has_include work
    bool               used_dynamic_builtin = false;
    bool               bare_func = false;     // a function-like macro's name went through without a "(" after it
    bool               shortcuts = true;      // macros that only pass their arguments through are not scanned again
    bool               redo = false;          // ... but this text needs it: start over without them
    bool               too_big = false;       // a stack or buffer was full: the result is not usable
    bool               saw_pragma = false;    // the output has _Pragma
    PpCallCache*       ccache = nullptr;
    char*              cc_text = nullptr;
    const char*        root_out_buf = nullptr;
    int                min_hs_hit = 9999;
    uint64_t           call_exp_bloom[4] = {0, 0, 0, 0};
    int                stk_max = 0;           // frames the caller has room for
    uint32_t           sub_base = 65536u, sub_max = 196608u; // least and greatest size of the buffer for a macro's body
    uint32_t           counter_base = 0, counter_used = 0;   // __COUNTER__
    bool               counter_marks = false; // write PP_CTR_MARK and which number it is, not the number
    bool               number_matters = false; // the text is not the same for every number
    uint32_t           work = 0, max_work = UINT32_MAX;      // characters read and written so far; too_big after so many
    uint32_t           inc_level = 0, tu = 0;
    int32_t            err = PPE_NONE;        // PpErr of the first misuse of a macro, with its line and definition
    uint32_t           err_line = 0, err_def = 0;

    __host__ __device__ __forceinline__ void fail(int32_t code, uint32_t line, uint32_t def) {
        if (err == PPE_NONE) { err = code; err_line = line; err_def = def; }
    }
};

// Verify an already-expanded parameter slice (>=128B) is balanced & safe to skip during rescanning
__host__ __device__ __noinline__ bool pp_is_clean_span(const char* s, uint32_t len) {
    if (len < 128u) return false;
    uint32_t e = len;
    while (e > 0 && is_space_ch((unsigned char)s[e - 1])) e--;
    if (e == 0 || is_ident_cont_ch((unsigned char)s[e - 1])) return false;
    int pd = 0;
    uint32_t i = 0;
    while (i < e) {
        char c = s[i];
        if (c == '(') { pd++; i++; }
        else if (c == ')') { if (--pd < 0) return false; i++; }
        else if (c == '"' || c == '\'') {
            char q = c; i++;
            while (i < e && s[i] != q) {
                if (s[i] == '\\') { if (i + 1 >= e) return false; i += 2; }
                else i++;
            }
            if (i >= e) return false;
            i++;
        } else if (c == '\\') {
            return false;
        } else if (c == '/' && i + 1 < e && (s[i + 1] == '/' || s[i + 1] == '*')) {
            return false;
        } else {
            i++;
        }
    }
    return (pd == 0);
}

// Names the preprocessor computes. Except for _Pragma and __HIP_CC_STEM__ they are predefined as macros
// that stand for themselves, so a program can test for them and redefine them.
enum PpBuiltin : uint8_t {
    PPB_NONE = 0, PPB_LINE, PPB_FILE, PPB_COUNTER, PPB_STEM, PPB_BASE_FILE, PPB_FILE_NAME, PPB_INCLUDE_LEVEL, PPB_PRAGMA,
    // Only in #if. The [[attributes]] of __has_c_attribute are not supported, so its answer is 0.
    PPB_HAS_INCLUDE, PPB_HAS_INCLUDE_NEXT, PPB_HAS_ATTRIBUTE, PPB_HAS_BUILTIN, PPB_HAS_C_ATTRIBUTE,
};
__host__ __device__ __noinline__ uint8_t pp_builtin_id_ni(const char* s, uint32_t n) {
    switch (n) {
        case 7:  return dev_streq_cstr(s, 7, "_Pragma") ? PPB_PRAGMA : PPB_NONE;
        case 8:  return dev_streq_cstr(s, 8, "__LINE__") ? PPB_LINE : dev_streq_cstr(s, 8, "__FILE__") ? PPB_FILE : PPB_NONE;
        case 11: return dev_streq_cstr(s, 11, "__COUNTER__") ? PPB_COUNTER : PPB_NONE;
        case 13: return dev_streq_cstr(s, 13, "__BASE_FILE__") ? PPB_BASE_FILE : dev_streq_cstr(s, 13, "__FILE_NAME__") ? PPB_FILE_NAME :
                        dev_streq_cstr(s, 13, "__has_include") ? PPB_HAS_INCLUDE : dev_streq_cstr(s, 13, "__has_builtin") ? PPB_HAS_BUILTIN : PPB_NONE;
        case 14: return dev_streq_cstr(s, 14, "__HIP_CC_STEM__") ? PPB_STEM : PPB_NONE;
        case 15: return dev_streq_cstr(s, 15, "__has_attribute") ? PPB_HAS_ATTRIBUTE : PPB_NONE;
        case 17: return dev_streq_cstr(s, 17, "__INCLUDE_LEVEL__") ? PPB_INCLUDE_LEVEL : dev_streq_cstr(s, 17, "__has_c_attribute") ? PPB_HAS_C_ATTRIBUTE : PPB_NONE;
        case 18: return dev_streq_cstr(s, 18, "__has_include_next") ? PPB_HAS_INCLUDE_NEXT : PPB_NONE;
        case 19: return dev_streq_cstr(s, 19, "__has_cpp_attribute") ? PPB_HAS_C_ATTRIBUTE : PPB_NONE;
        default: return PPB_NONE;
    }
}
__host__ __device__ __forceinline__ uint8_t pp_builtin_id(const char* s, uint32_t n) {
    if (n < 7u || n > 19u || s[0] != '_' || (s[1] != '_' && s[1] != 'P')) return PPB_NONE;
    return pp_builtin_id_ni(s, n);
}
__host__ __device__ __forceinline__ bool pp_is_special_builtin(const char* s, uint32_t n) { return pp_builtin_id(s, n) != PPB_NONE; }

// Fast numeric-literal-aware + Bloom-filtered check whether a slice needs macro expansion!
__host__ __device__ __forceinline__ bool pp_slice_needs_expand(
    const char* s, uint32_t len,
    const uint32_t* bloom, const uint32_t* gbloom,
    PpDepLog* deps = nullptr)
{
    uint32_t k = 0;
    while (k < len) {
        unsigned char c = (unsigned char)s[k];
        if (c == '/' || c == '\\') return true;
        if (c == '"' || c == '\'') {
            char q = (char)c; k++;
            while (k < len && s[k] != q) {
                if (s[k] == '\\' && k + 1 < len) { if (s[k + 1] == '\n') return true; k += 2; }
                else k++;
            }
            if (k < len) k++;
            continue;
        }
        if (is_digit_ch(c)) {
            bool hex = (c == '0' && k + 1 < len && (s[k + 1] == 'x' || s[k + 1] == 'X'));
            k++;
            while (k < len) {
                unsigned char nc = (unsigned char)s[k];
                if (is_ident_cont_ch(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        k++;
                        if (k < len && (s[k] == '+' || s[k] == '-')) k++;
                        continue;
                    }
                    k++;
                } else break;
            }
            continue;
        }
        if (is_ident_start_ch(c)) {
            uint64_t ih = 14695981039346656037ULL;
            ih ^= c; ih *= 1099511628211ULL;
            uint32_t j = k + 1;
            bool mark = false;
            while (j < len && is_ident_cont_ch((unsigned char)s[j])) {
                mark |= (unsigned char)s[j] == PP_CTR_MARK;
                ih ^= (unsigned char)s[j++]; ih *= 1099511628211ULL;
            }
            uint32_t ilen = j - k;
            if (mark || (c == '_' && pp_is_special_builtin(s + k, ilen))) return true;
            bool in_gb = (!gbloom || bloom_test_ldg(gbloom, PP_GBLOOM_MASK, ih));
            if (in_gb) {
                if (bloom_test(bloom, PP_BLOOM_MASK, ih)) return true;
                if (deps) deps->record(ih, UINT32_MAX);
            }
            k = j;
            continue;
        }
        k++;
    }
    return false;
}

__host__ __device__ __noinline__ void pp_emit_arg_stringified(
    const char* arg_buf, uint32_t aoff, uint32_t alen, bool valid, PpOutBuf& dst)
{
    dst.putc('"');
    if (valid) {
        const char* a = arg_buf + aoff;
        uint32_t al = alen;
        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
        bool in_str = false, in_chr = false, prev_sp = false;
        for (uint32_t k = 0; k < al; k++) {
            char ch = a[k];
            if ((ch == PP_PAINT || ch == PP_SEP) && !in_str && !in_chr) continue;
            if (!in_str && !in_chr && is_space_ch((unsigned char)ch)) {
                if (!prev_sp) { dst.putc(' '); prev_sp = true; }
                continue;
            }
            prev_sp = false;
            if (ch == '"' && !in_chr) {
                in_str = !in_str;
                dst.putc('\\'); dst.putc('"');
            } else if (ch == '\\') {
                dst.putc('\\');
                if (in_str || in_chr) dst.putc('\\');
                if (k + 1 < al && (in_str || in_chr)) {
                    k++;
                    if (a[k] == '"' || a[k] == '\\') dst.putc('\\');
                    dst.putc(a[k]);
                }
            } else {
                if (ch == '\'' && !in_str) in_chr = !in_chr;
                dst.putc(ch);
            }
        }
    }
    dst.putc('"');
}

__host__ __device__ __forceinline__ int pp_find_param_idx(
    const VfsMacroDef& m, const PpVfsShared& sh,
    const char* id, uint32_t ilen, uint64_t ih)
{
    if (m.num_params < 0) return -1;
    if (m.is_variadic && !m.has_named_va && ilen == 11 && id[0] == '_' && dev_streq_cstr(id, 11, "__VA_ARGS__")) {
        return m.num_params;
    }
    int tot = m.num_params + (m.has_named_va ? 1 : 0);
    for (int k = 0; k < tot; k++) {
        const VfsMacroParam& pr = sh.params[m.param_start + k];
        if (pr.hash == ih && pr.len == ilen && dev_streq(sh.text + pr.off, pr.len, id, ilen)) {
            return k;
        }
    }
    return -1;
}

// Skips spaces, comments and line splices.
__host__ __device__ __noinline__ uint32_t pp_skip_gap_ni(const char* in, uint32_t in_len, uint32_t k) {
    while (k < in_len) {
        if (is_space_ch((unsigned char)in[k])) { k++; continue; }
        if (k + 1 >= in_len) break;
        if (in[k] == '\\' && in[k + 1] == '\n') { k += 2; continue; }
        if (in[k] == '/' && in[k + 1] == '*') {
            k += 2;
            while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) k++;
            k += 2;
            continue;
        }
        if (in[k] == '/' && in[k + 1] == '/') { k += 2; while (k < in_len && in[k] != '\n') k++; continue; }
        break;
    }
    return k < in_len ? k : in_len;
}
__host__ __device__ __forceinline__ uint32_t pp_skip_gap(const char* in, uint32_t in_len, uint32_t k) {
    while (k < in_len && is_space_ch((unsigned char)in[k])) k++;
    return (k < in_len && (in[k] == '/' || in[k] == '\\')) ? pp_skip_gap_ni(in, in_len, k) : k;
}

// The arguments of a call.
struct PpArgs {
    const char* buf;   // the text the offsets refer to
    uint32_t*   off;
    uint32_t*   len;
    int         n;     // may be more than there is room for
    uint32_t    lines; // line ends in the call
    bool        closed;
};

// Splits the arguments that start at in[k], after the "(", and moves k behind the ")".
__host__ __device__ __noinline__ void pp_split_args_ni(const char* in, uint32_t in_len, uint32_t& k, const VfsMacroDef& m, int max_args, PpArgs& a, bool& messy) {
    int pdepth = 1;
    uint32_t cur_as = k;
    a.buf = in; a.n = 0; a.lines = 0; a.closed = false;
    auto finish = [&](uint32_t end) {
        if (a.n < max_args) { a.off[a.n] = cur_as; a.len[a.n] = end - cur_as; }
        a.n++;
    };
    while (k < in_len) {
        while (k < in_len && PP_ARG_CC[(unsigned char)__ldg(in + k)] == 0) k++;
        if (k >= in_len) break;
        const char ac = __ldg(in + k);
        if (ac == '\n') { a.lines++; k++; continue; }
        if (ac == '\\' && k + 1 < in_len && in[k + 1] == '\n') { a.lines++; k += 2; messy = true; continue; }
        if (ac == '/' && k + 1 < in_len && (in[k + 1] == '/' || in[k + 1] == '*')) {
            messy = true;
            const bool block = in[k + 1] == '*';
            k += 2;
            if (!block) { while (k < in_len && in[k] != '\n') k++; continue; }
            while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) { if (in[k] == '\n') a.lines++; k++; }
            k += 2;
            continue;
        }
        if (ac == '"' || ac == '\'') {
            k++;
            while (k < in_len && in[k] != ac && in[k] != '\n') {
                if (in[k] == '\\' && k + 1 < in_len) { if (in[k + 1] == '\n') { a.lines++; messy = true; } k += 2; }
                else k++;
            }
            if (k < in_len && in[k] == ac) k++;
            continue;
        }
        if (ac == '(') pdepth++;
        else if (ac == ')') {
            if (--pdepth == 0) {
                bool blank = true;
                for (uint32_t q = cur_as; q < k && blank; q++) blank = is_space_ch((unsigned char)in[q]);
                // `f()` has one empty argument, unless f takes none.
                if (!(a.n == 0 && m.num_params == 0 && !m.is_variadic && (blank || messy))) finish(k);
                k++;
                a.closed = true;
                return;
            }
        } else if (ac == ',' && pdepth == 1 && (!m.is_variadic || a.n < m.num_params)) {
            finish(k);
            cur_as = k + 1;
        }
        k++;
    }
    if (k > in_len) k = in_len;
}

// As above. Arguments with comments or line splices are copied without them, because # and ## must not see them.
// The copy has as many line ends, for the __LINE__ in an argument; `gap_lines` are those before the "(".
__host__ __device__ __noinline__ void pp_collect_args_ni(PpExpCtx& ctx, const char* in, uint32_t in_len, uint32_t& k, const VfsMacroDef& m, uint32_t gap_lines, PpArgs& a) {
    uint32_t cap = 0;
    const uint32_t room = (uint32_t)m.num_params + 2u;
    a.off = (uint32_t*)ctx.scr->alloc(room * 2u * sizeof(uint32_t), cap);
    a.len = a.off + room;
    if (cap < room * 2u * sizeof(uint32_t)) { ctx.too_big = true; a.n = 0; a.lines = 0; a.closed = true; return; }
    const uint32_t start = k;
    bool messy = false;
    pp_split_args_ni(in, in_len, k, m, (int)room, a, messy);
    if ((!messy && gap_lines == 0) || !a.closed) return;
    char* b = ctx.scr->alloc(k - start + gap_lines + 1u, cap);
    if (cap < k - start + gap_lines + 1u) { ctx.too_big = true; return; }
    uint32_t n = 0;
    uint32_t pend = 0; // splices to write as line ends at the next space
    for (; n < gap_lines; n++) b[n] = '\n';
    for (uint32_t i = start; i < k;) {
        const char c = in[i];
        if (c == '"' || c == '\'') {
            b[n++] = c; i++;
            while (i < k && in[i] != c) {
                if (in[i] == '\\' && in[i + 1] == '\n') { i += 2; pend++; continue; }
                if (in[i] == '\\') b[n++] = in[i++];
                b[n++] = in[i++];
            }
            if (i < k) b[n++] = in[i++];
            continue;
        }
        if (c == '\\' && in[i + 1] == '\n') { i += 2; pend++; continue; }
        if (pend && (is_space_ch((unsigned char)c) || (n > 0 && is_space_ch((unsigned char)b[n - 1])))) for (; pend; pend--) b[n++] = '\n';
        if (c == '/' && (in[i + 1] == '*' || in[i + 1] == '/')) {
            const uint32_t e = pp_skip_gap_ni(in, k, i);
            b[n++] = ' ';
            for (; i < e; i++) if (in[i] == '\n') b[n++] = '\n';
            continue;
        }
        b[n++] = c; i++;
    }
    const uint32_t lines = a.lines;
    uint32_t bk = 0;
    messy = false;
    pp_split_args_ni(b, n, bk, m, (int)room, a, messy);
    a.lines = lines;
}

__host__ __device__ __forceinline__ int32_t pp_check_args(const VfsMacroDef& m, int n, bool closed) {
    if (!closed) return PPE_OPEN_CALL;
    if (n < m.num_params) return PPE_FEW_ARGS;
    return !m.is_variadic && n > m.num_params ? PPE_MANY_ARGS : PPE_NONE;
}

// Cold helper: follow C99 object-like macro alias chains. hop_hs has room for 8 more entries.
__host__ __device__ __noinline__ void pp_follow_obj_alias(
    PpExpCtx& ctx, const char* in, uint32_t in_len, uint32_t j,
    int32_t& mid, int32_t* hop_hs, int& eff_hs_len)
{
    const PpTuState& st = *ctx.st;
    const PpVfsShared& sh = *ctx.sh;
    const uint32_t* bloom = ctx.bloom;
    PpDepLog* deps = ctx.deps;
    const uint32_t* gbloom = ctx.gbloom;
    for (int hop = 0; hop < 8 && sh.defs[st.macros[mid].def_id].num_params < 0; hop++) {
        const VfsMacroDef& om = sh.defs[st.macros[mid].def_id];
        const char* ob = sh.text + om.body_off;
        uint32_t ol = om.body_len;
        while (ol > 0 && is_space_ch((unsigned char)*ob)) { ob++; ol--; }
        while (ol > 0 && is_space_ch((unsigned char)ob[ol - 1])) ol--;
        if (ol == 0 || !is_ident_start_ch((unsigned char)ob[0])) return;
        uint32_t q = 1;
        while (q < ol && is_ident_cont_ch((unsigned char)ob[q])) q++;
        if (q != ol || pp_is_special_builtin(ob, ol)) return;
        const uint64_t nh = fnv1a_hash(ob, ol);
        if (ctx.mut_bloom && bloom_test_ldg(ctx.mut_bloom, PP_GBLOOM_MASK, nh)) { ctx.hit_mut = true; return; }
        const int32_t nmid = (bloom_test(bloom, PP_BLOOM_MASK, nh) &&
                              st.hash_head[(uint32_t)(nh & (st.hash_cap - 1))] != PP_HASH_EMPTY)
                             ? pp_find_macro_epoch(st, sh, ob, ol, nh, ctx.epoch) : -1;
        if (deps) {
            if (nmid >= 0) deps->record(nh, st.macros[nmid].def_id);
            else if (gbloom && bloom_test_ldg(gbloom, PP_GBLOOM_MASK, nh)) deps->record(nh, UINT32_MAX);
        }
        if (nmid < 0 || nmid == mid || hideset_contains(hop_hs, eff_hs_len, nmid)) return;
        if (sh.defs[st.macros[nmid].def_id].num_params >= 0) {
            const uint32_t pk = pp_skip_gap(in, in_len, j);
            if (pk >= in_len || in[pk] != '(') return;
        }
        hop_hs[eff_hs_len++] = mid;
        mid = nmid;
    }
}

// A copy of a hideset with room for `extra` more entries, or null.
__host__ __device__ __forceinline__ int32_t* pp_copy_hideset(PpExpCtx& ctx, const int32_t* hs, int n, int extra) {
    uint32_t cap = 0;
    const uint32_t bytes = (uint32_t)(n + extra) * sizeof(int32_t);
    int32_t* r = (int32_t*)ctx.scr->alloc(bytes, cap);
    if (cap < bytes) { ctx.too_big = true; return nullptr; }
    for (int k = 0; k < n; k++) r[k] = hs[k];
    return r;
}

// 256-byte LUT for ITF_SUBST when has_hash==true: 0=safe batch copy (punctuation), 1=ident, 2=digit, 3=ws/quote/#
SHARED_TABLE(uint8_t, PP_CC_SUB, 256,
    0,0,0,0,0,0,0,0, 0,3,3,0,0,3,0,0, // 0x00..0x0F (\t,\n,\r=3)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x10..0x1F
    3,0,3,3,1,0,0,3, 0,0,0,0,0,0,0,0, // 0x20..0x2F (' '=3, "=3, #=3, $=1, '=3)
    2,2,2,2,2,2,2,2, 2,2,0,0,0,0,0,0, // 0x30..0x3F (0-9=2)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x40..0x4F (A-O=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,0,0,0,1, // 0x50..0x5F (P-Z=1, _=1)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x60..0x6F (a-o=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,0,0,0,0, // 0x70..0x7F (p-z=1)
    1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1,
    1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1
)
#if defined(__HIP_PLATFORM_NVIDIA__) && defined(__HIP_DEVICE_COMPILE__)
#define PP_CC_SUB PP_CC_SUB_GPU
#endif

__host__ __device__ __noinline__ void pp_out_puts_ni(PpOutBuf& out, const char* s, uint32_t n) {
    out.puts(s, n);
}

// ============================================================
// Outlined Cold Helpers + Explicit-Stack Iterative Macro Expander (k_pp_expand_misses)
// Eliminates 231KB mutual recursion & ~300 local-memory ABI spills per macro call!
// ============================================================
__host__ __device__ __noinline__ bool pp_slice_needs_expand_ni(
    const char* s, uint32_t len,
    const uint32_t* bloom, const uint32_t* gbloom, PpDepLog* deps)
{
    return pp_slice_needs_expand(s, len, bloom, gbloom, deps);
}

// Writes a file's name as a string. Names that #line gives are at -2 - file_id in the source text.
__host__ __device__ __noinline__ void pp_put_file_name_ni(const GpuVfs& vfs, int32_t file_id, bool last_part, PpOutBuf& out) {
    const char* p = nullptr;
    uint32_t n = 0, s = 0;
    const bool given = file_id <= -2;
    if (given) {
        p = vfs.d_data + (uint32_t)(-2 - file_id);
        while (p[n] != '"' && p[n] != '\n') n += p[n] == '\\' ? 2u : 1u;
    } else if (file_id >= 0 && file_id < (int32_t)vfs.num_files) {
        const uint64_t name = vfs.d_files[file_id].path_hash; // see HostVfsBuilder::display_names
        p = vfs.d_paths + (uint32_t)(name >> 32);
        n = (uint32_t)name;
    }
    if (last_part) for (uint32_t q = 0; q < n; q++) if (p[q] == '/') s = q + 1;
    out.putc('"');
    for (; s < n; s++) {
        if (!given && (p[s] == '"' || p[s] == '\\')) out.putc('\\');
        out.putc(p[s]);
    }
    out.putc('"');
}

__host__ __device__ constexpr uint64_t pp_name_hash(const char* s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) { h ^= (unsigned char)*s++; h *= 1099511628211ULL; }
    return h;
}

// The answers of gcc 13 to __has_attribute.
__host__ __device__ __noinline__ bool pp_has_attribute_ni(const char* s, uint32_t n) {
    if (n > 4 && s[0] == '_' && s[1] == '_' && s[n - 1] == '_' && s[n - 2] == '_') { s += 2; n -= 4; }
    switch (fnv1a_hash(s, n)) {
#define A(x) case pp_name_hash(#x):
        A(access) A(alias) A(aligned) A(alloc_align) A(alloc_size) A(always_inline) A(artificial) A(assume_aligned) A(cf_check)
        A(cleanup) A(cold) A(common) A(const) A(constructor) A(copy) A(deprecated) A(designated_init) A(destructor) A(error)
        A(externally_visible) A(fallthrough) A(fd_arg) A(fentry_name) A(flatten) A(force_align_arg_pointer) A(format) A(format_arg)
        A(gnu_inline) A(hot) A(ifunc) A(indirect_return) A(interrupt) A(leaf) A(malloc) A(may_alias) A(mode) A(ms_abi) A(naked) A(no_icf)
        A(no_instrument_function) A(no_profile_instrument_function) A(no_reorder) A(no_sanitize) A(no_sanitize_address)
        A(no_sanitize_thread) A(no_sanitize_undefined) A(no_split_stack) A(no_stack_limit) A(no_stack_protector) A(nocf_check) A(noclone)
        A(nocommon) A(noinline) A(noipa) A(nonnull) A(nonstring) A(noplt) A(noreturn) A(nothrow) A(optimize) A(packed)
        A(patchable_function_entry) A(pure) A(regparm) A(retain) A(returns_nonnull) A(returns_twice) A(scalar_storage_order) A(section)
        A(sentinel) A(simd) A(stack_protect) A(strict_flex_array) A(symver) A(sysv_abi) A(target) A(target_clones) A(tls_model)
        A(transparent_union) A(unavailable) A(uninitialized) A(unused) A(used) A(vector_size) A(visibility) A(warn_if_not_aligned)
        A(warn_unused_result) A(warning) A(weak) A(weakref) A(zero_call_used_regs)
#undef A
            return true;
        default: return false;
    }
}

// __has_builtin is true for the builtins this compiler implements, not for all of gcc's: programs
// ask because they have another way.
__host__ __device__ __noinline__ bool pp_has_builtin_ni(const char* s, uint32_t n) {
    switch (fnv1a_hash(s, n)) {
#define B(x) case pp_name_hash("__builtin_" #x):
        B(add_overflow) B(alloca) B(bswap16) B(bswap32) B(bswap64) B(choose_expr) B(clz) B(clzl) B(clzll) B(constant_p) B(ctz) B(ctzl)
        B(ctzll) B(dynamic_object_size) B(expect) B(extract_return_addr) B(ffs) B(ffsl) B(ffsll) B(frame_address) B(huge_val) B(inf) B(inff)
        B(memcmp) B(memcpy) B(memmove) B(memset) B(mul_overflow) B(nan) B(nanf) B(object_size) B(offsetof) B(popcount) B(popcountl)
        B(popcountll) B(prefetch) B(return_address) B(strlen) B(sub_overflow) B(trap) B(types_compatible_p) B(unreachable) B(va_arg)
        B(va_copy) B(va_end) B(va_start)
#undef B
            return true;
        default: return false;
    }
}

// Evaluates `__has_include(...)` and its relatives; k is after the name.
__host__ __device__ __noinline__ void pp_emit_has_ni(PpExpCtx& ctx, uint8_t id, const char* in, uint32_t in_len, uint32_t& k, uint32_t line, PpOutBuf& out) {
    k = pp_skip_gap(in, in_len, k);
    if (k >= in_len || in[k] != '(') { ctx.fail(PPE_IF, line, 0u); return; }
    k = pp_skip_gap(in, in_len, k + 1u);
    while (k < in_len && in[k] == PP_PAINT) k++;
    bool yes = false;
    if (id == PPB_HAS_INCLUDE || id == PPB_HAS_INCLUDE_NEXT) {
        const char* s = in + k;
        uint32_t n = in_len - k;
        const bool named = n && is_ident_start_ch((unsigned char)*s);
        if (named) {
            uint32_t e = 0;
            while (e < n && is_ident_cont_ch((unsigned char)s[e])) e++;
            k += e;
            n = e;
            for (int hop = 0; hop < 16 && n && is_ident_start_ch((unsigned char)*s); hop++) {
                const uint64_t h = fnv1a_hash(s, n);
                if (ctx.mut_bloom) { ctx.hit_mut = true; return; }
                const int32_t mid = bloom_test(ctx.bloom, PP_BLOOM_MASK, h) ? pp_find_macro_epoch(*ctx.st, *ctx.sh, s, n, h, ctx.epoch) : -1;
                if (ctx.deps) ctx.deps->record(h, mid >= 0 ? ctx.st->macros[mid].def_id : UINT32_MAX);
                if (mid < 0) break;
                const VfsMacroDef& d = ctx.sh->defs[ctx.st->macros[mid].def_id];
                if (d.num_params >= 0) break;
                s = ctx.sh->text + d.body_off;
                n = d.body_len;
            }
        }
        if (n < 2u || (*s != '<' && *s != '"')) { ctx.fail(PPE_HAS_INCLUDE, line, 0u); return; }
        const char close = *s == '<' ? '>' : '"';
        uint32_t e = 1;
        while (e < n && s[e] != close) e++;
        if (e >= n) { ctx.fail(PPE_HAS_INCLUDE, line, 0u); return; }
        if (!named) k += e + 1u;
        const int32_t r = vfs_resolve_include(*ctx.vfs, ctx.file_id, s + 1, e - 1u, close == '"', id == PPB_HAS_INCLUDE_NEXT, -1);
        if (r == -2) { ctx.fail(PPE_IF, line, 0u); return; } // the file is then compiled on its own
        yes = r >= 0;
        if (!yes && ctx.mut_bloom) { ctx.hit_mut = true; return; } // evaluated for each file instead
        if (!yes && ctx.sh->notes.list) {
            // The host may not have loaded it; it looks for the file and starts over if there is one.
            if (PpNote* note = ctx.sh->notes.add()) {
                note->code = PPN_HAS_INCLUDE; note->tu = ctx.tu; note->file_id = ctx.file_id; note->line = line;
                note->quoted = close == '"'; note->next = id == PPB_HAS_INCLUDE_NEXT;
                note->name_len = e - 1u < sizeof(note->name) ? e - 1u : 0u;
                for (uint32_t q = 0; q < note->name_len; q++) note->name[q] = s[1 + q];
            }
        }
    } else {
        uint32_t s = k;
        while (k < in_len && is_ident_cont_ch((unsigned char)in[k])) k++;
        if (k + 2 < in_len && in[k] == ':' && in[k + 1] == ':') { // gnu::name
            s = k += 2;
            while (k < in_len && is_ident_cont_ch((unsigned char)in[k])) k++;
        }
        if (k == s) { ctx.fail(PPE_IF, line, 0u); return; }
        yes = id == PPB_HAS_BUILTIN ? pp_has_builtin_ni(in + s, k - s) : id == PPB_HAS_ATTRIBUTE && pp_has_attribute_ni(in + s, k - s);
    }
    k = pp_skip_gap(in, in_len, k);
    if (k >= in_len || in[k] != ')') { ctx.fail(PPE_IF, line, 0u); return; }
    k++;
    out.putc(' '); out.putc(yes ? '1' : '0'); out.putc(' ');
}

// Writes the value of the name in[i, j). Returns false if it is to be treated as any other name:
// because the program redefined it, or for _Pragma, which pp_rewrite_pragmas() replaces later.
__host__ __device__ __noinline__ bool pp_emit_builtin_ni(PpExpCtx& ctx, uint8_t id, uint32_t line, const char* in, uint32_t in_len, uint32_t i, uint32_t& j, uint64_t h, PpOutBuf& out) {
    if (id == PPB_PRAGMA) { ctx.saw_pragma = true; return false; }
    const GpuVfs& vfs = *ctx.vfs;
    if (id != PPB_STEM) {
        const int32_t mid = pp_find_macro_epoch(*ctx.st, *ctx.sh, in + i, j - i, h, ctx.epoch);
        if (ctx.deps) ctx.deps->record(h, mid >= 0 ? ctx.st->macros[mid].def_id : UINT32_MAX);
        if (mid < 0) return false;
        const VfsMacroDef& d = ctx.sh->defs[ctx.st->macros[mid].def_id];
        if (d.num_params >= 0 || d.body_len != j - i || !dev_streq(ctx.sh->text + d.body_off, d.body_len, in + i, j - i)) return false;
    }
    if (id >= PPB_HAS_INCLUDE) {
        const uint32_t k = pp_skip_gap(in, in_len, j);
        if (k >= in_len) { pp_out_puts_ni(out, in + i, j - i); return true; } // a macro for the name: see pp_iter_try_trail_hop_ni()
        // __has_attribute and __has_builtin work in the text of the program too.
        if (!ctx.for_if_expr && (id == PPB_HAS_INCLUDE || id == PPB_HAS_INCLUDE_NEXT || in[k] != '(')) { ctx.fail(PPE_HAS, line, 0u); return true; }
        pp_emit_has_ni(ctx, id, in, in_len, j, line, out);
        return true;
    }
    if (ctx.mut_bloom) { ctx.hit_mut = true; return true; }
    ctx.used_dynamic_builtin = true;
    // The cache of header text checks the position and the macros, so these must stay out of it.
    if (ctx.deps && ((id == PPB_COUNTER && !ctx.counter_marks) || id == PPB_BASE_FILE || id == PPB_INCLUDE_LEVEL)) ctx.deps->overflow = true;
    switch (id) {
        case PPB_LINE:          out.put_uint(line); break;
        case PPB_FILE:          pp_put_file_name_ni(vfs, ctx.file_id, false, out); break;
        case PPB_FILE_NAME:     pp_put_file_name_ni(vfs, ctx.file_id, true, out); break;
        case PPB_INCLUDE_LEVEL: out.put_uint(ctx.inc_level); break;
        case PPB_BASE_FILE:
            if (ctx.st->base_fid < 0) ctx.fail(PPE_BASE_FILE, line, 0u);
            pp_put_file_name_ni(vfs, ctx.st->base_fid, false, out);
            break;
        case PPB_COUNTER:
            // The numbers used in earlier chunks are not known when an #if is evaluated.
            if (ctx.for_if_expr) ctx.fail(PPE_COUNTER, line, 0u);
            if (ctx.counter_marks) pp_put_counter_mark(out, ctx.counter_used++);
            else out.put_uint(ctx.counter_base + ctx.counter_used++);
            break;
        case PPB_STEM: {
            const int32_t fid = ctx.file_id >= 0 ? ctx.file_id : ctx.st->base_fid;
            out.putc('"');
            if (fid >= 0 && fid < (int32_t)vfs.num_files) {
                const VfsFileEntry& f = vfs.d_files[fid];
                const char* p = vfs.d_paths + f.path_off;
                uint32_t s0 = 0, e0 = f.path_len;
                for (uint32_t q = 0; q < f.path_len; q++) if (p[q] == '/') s0 = q + 1;
                for (uint32_t q = f.path_len; q > s0; q--) if (p[q - 1] == '.') { e0 = q - 1; break; }
                for (uint32_t q = s0; q < e0; q++) out.putc(p[q] == '-' ? '_' : p[q]);
            }
            out.putc('"');
            break;
        }
    }
    return true;
}

// Writes 1 or 0 for `defined NAME` or `defined(NAME)`; k is after `defined`.
__host__ __device__ __noinline__ void pp_emit_defined_ni(PpExpCtx& ctx, const char* in, uint32_t in_len, uint32_t& k, uint32_t line, PpOutBuf& out) {
    k = pp_skip_gap(in, in_len, k);
    const bool paren = k < in_len && in[k] == '(';
    if (paren) k = pp_skip_gap(in, in_len, k + 1u);
    while (k < in_len && in[k] == PP_PAINT) k++;
    const uint32_t s = k;
    while (k < in_len && is_ident_cont_ch((unsigned char)in[k])) k++;
    const uint32_t e = k;
    if (paren) { k = pp_skip_gap(in, in_len, k); if (k >= in_len || in[k] != ')') { ctx.fail(PPE_IF, line, 0u); return; } k++; }
    if (e == s || is_digit_ch((unsigned char)in[s])) { ctx.fail(PPE_IF, line, 0u); return; }
    const uint64_t h = fnv1a_hash(in + s, e - s);
    if (ctx.mut_bloom && bloom_test_ldg(ctx.mut_bloom, PP_GBLOOM_MASK, h)) { ctx.hit_mut = true; return; }
    const int32_t mid = bloom_test(ctx.bloom, PP_BLOOM_MASK, h) ? pp_find_macro_epoch(*ctx.st, *ctx.sh, in + s, e - s, h, ctx.epoch) : -1;
    if (ctx.deps) {
        if (mid >= 0) ctx.deps->record(h, ctx.st->macros[mid].def_id);
        else if (ctx.gbloom && bloom_test_ldg(ctx.gbloom, PP_GBLOOM_MASK, h)) ctx.deps->record(h, UINT32_MAX);
    }
    out.putc(' '); out.putc(mid >= 0 ? '1' : '0'); out.putc(' ');
}

// Replaces each _Pragma("...") in finished text: `pack` by a line with the directive, which the
// parser understands, and the others by spaces. Both are shorter than the operator.
__host__ __device__ __noinline__ void pp_rewrite_pragmas_ni(PpExpCtx& ctx, uint32_t line, char* b, uint32_t n) {
    uint32_t i = 0;
    while (i < n) {
        const char c = b[i];
        if (c == '\n') line++;
        if (c == '"' || c == '\'') {
            for (i++; i < n && b[i] != c && b[i] != '\n'; i++) if (b[i] == '\\') i++;
            i++;
            continue;
        }
        if (!is_ident_cont_ch((unsigned char)c)) { i++; continue; }
        const uint32_t s = i;
        while (i < n && is_ident_cont_ch((unsigned char)b[i])) i++;
        if (i - s != 7u || !dev_streq_cstr(b + s, 7u, "_Pragma")) continue;
        uint32_t k = i;
        while (k < n && is_space_ch((unsigned char)b[k])) k++;
        bool ok = k < n && b[k] == '(';
        for (k++; k < n && is_space_ch((unsigned char)b[k]); k++) {}
        if (k < n && b[k] == 'L') k++;
        ok = ok && k < n && b[k] == '"';
        uint32_t t = k + 1u, o = s;
        while (ok && t < n && is_space_ch((unsigned char)b[t])) t++;
        const bool pack = ok && t + 4u < n && dev_streq_cstr(b + t, 4u, "pack") && !is_ident_cont_ch((unsigned char)b[t + 4u]);
        if (ok && t + 4u < n && dev_streq_cstr(b + t, 4u, "weak") && !is_ident_cont_ch((unsigned char)b[t + 4u])) ctx.fail(PPE_PRAGMA, line, 0u);
        if (pack) for (const char* p = "\n#pragma "; *p; p++) b[o++] = *p;
        for (; ok && t < n && b[t] != '"'; t++) {
            if (b[t] == '\\' && t + 1u < n) t++;
            if (pack) b[o++] = b[t];
        }
        for (t++; t < n && is_space_ch((unsigned char)b[t]); t++) {}
        if (!ok || t >= n || b[t] != ')') { ctx.fail(PPE_PRAGMA, line, 0u); return; }
        if (pack) b[o++] = '\n';
        while (o <= t) b[o++] = ' ';
        i = t + 1u;
    }
}

__host__ __device__ __noinline__ void pp_skip_block_comment_ni(
    const char* in, uint32_t in_len, uint32_t& i, uint32_t& cur_line, PpOutBuf& out)
{
    i += 2;
    out.putc(' ');
    uint32_t nl_cnt = 0;
    while (i + 1 < in_len) {
        if (i + 9 < in_len && (((uintptr_t)(in + i) & 7u) == 0u)) {
            while (i + 9 < in_len) {
                uint64_t w = *(const uint64_t*)(in + i);
                uint64_t x1 = w ^ 0x2A2A2A2A2A2A2A2AULL;
                uint64_t m1 = ~(((x1 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x1 | 0x7F7F7F7F7F7F7F7FULL);
                if (m1 != 0ULL) {
                    uint64_t x3 = w ^ 0x2F2F2F2F2F2F2F2FULL;
                    uint64_t m3 = ~(((x3 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x3 | 0x7F7F7F7F7F7F7F7FULL);
                    if (m3 != 0ULL || in[i + 8] == '/') break;
                }
                uint64_t x2 = w ^ 0x0A0A0A0A0A0A0A0AULL;
                uint64_t m2 = ~(((x2 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x2 | 0x7F7F7F7F7F7F7F7FULL);
                if (m2 != 0ULL) nl_cnt += (uint32_t)__popcll(m2);
                i += 8;
            }
        }
        char ch = in[i];
        if (ch == '*' && in[i + 1] == '/') { i += 2; break; }
        if (ch == '\n') nl_cnt++;
        i++;
    }
    if (nl_cnt > 0) {
        cur_line += nl_cnt;
        uint32_t can = (out.len < out.cap) ? (out.cap - out.len) : 0u;
        uint32_t wr = (nl_cnt < can) ? nl_cnt : can;
        for (uint32_t q = 0; q < wr; q++) out.buf[out.len + q] = '\n';
        if (nl_cnt > can) out.overflow = true;
        out.len += nl_cnt;
    }
}

__host__ __device__ __noinline__ void pp_resolve_call_wrapper_ni(
    PpExpCtx& ctx, int32_t mid, const VfsMacroDef& m,
    const int32_t* eff_hs, int eff_hs_len,
    const VfsMacroDef*& out_const_m, int8_t& out_paren_mode, uint32_t& out_inner_def)
{
    const PpTuState& st = *ctx.st;
    const PpVfsShared& sh = *ctx.sh;
    const uint32_t* bloom = ctx.bloom;
    uint32_t epoch = ctx.epoch;
    int32_t cmid = mid;
    for (int hop = 0; hop < 6; hop++) {
        const VfsMacroDef& cm = sh.defs[st.macros[cmid].def_id];
        const char* cn = sh.text + cm.body_off + cm.paste_sfx_off;
        uint32_t cl = cm.paste_sfx_len;
        uint64_t ch = fnv1a_hash(cn, cl);
        int32_t nmid = (bloom_test(bloom, PP_BLOOM_MASK, ch) &&
                        st.hash_head[(uint32_t)(ch & (st.hash_cap - 1))] != PP_HASH_EMPTY)
                       ? pp_find_macro_epoch(st, sh, cn, cl, ch, epoch) : -1;
        if (nmid < 0 || nmid == cmid || hideset_contains(eff_hs, eff_hs_len, nmid)) break;
        const VfsMacroDef& nm = sh.defs[st.macros[nmid].def_id];
        if (nm.num_params < 0) break;
        if (nm.flags & VMD_FUNC_CONST) {
            if (ctx.deps) {
                int32_t rmid = mid;
                for (int rh = 0; rh <= hop; rh++) {
                    const VfsMacroDef& rm = sh.defs[st.macros[rmid].def_id];
                    const char* rn = sh.text + rm.body_off + rm.paste_sfx_off;
                    uint32_t rl = rm.paste_sfx_len;
                    uint64_t rh_h = fnv1a_hash(rn, rl);
                    int32_t rnmid = pp_find_macro_epoch(st, sh, rn, rl, rh_h, epoch);
                    if (rnmid < 0) break;
                    ctx.deps->record(rh_h, st.macros[rnmid].def_id);
                    rmid = rnmid;
                }
            }
            out_const_m = &nm;
            return;
        }
        if (hop == 0 && (nm.extra_flags & VMDX_PAREN_ARG) && m._pad_vmd > 0 &&
            nm.paste_sfx_off == (uint8_t)(m._pad_vmd - 1u)) {
            if (ctx.deps) ctx.deps->record(ch, st.macros[nmid].def_id);
            out_paren_mode = (int8_t)nm.paste_sfx_len;
            out_inner_def = st.macros[nmid].def_id;
            return;
        }
        if (!(nm.flags & VMD_CALL_WRAPPER)) break;
        cmid = nmid;
    }
}

__host__ __device__ __noinline__ bool pp_try_paste_suffix_ni(
    const VfsMacroDef& m, const PpVfsShared& sh,
    const char* arg_buf, uint32_t aoff, uint32_t alen, PpOutBuf& out)
{
    const char* a = arg_buf + aoff;
    uint32_t al = alen;
    while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
    while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
    if (al > 0 && is_digit_ch((unsigned char)a[0])) {
        for (uint32_t q = 1; q < al; q++) {
            if (!is_ident_cont_ch((unsigned char)a[q])) return false;
        }
        out.puts(a, al);
        out.puts(sh.text + m.body_off + m.paste_sfx_off, m.paste_sfx_len);
        return true;
    }
    return false;
}

__host__ __device__ __noinline__ uint32_t pp_check_pre_exp_mask_ni(
    const char* in, const PpSpanSkip* skips, int sk_idx, int num_skips,
    const uint32_t* arg_off, const uint32_t* arg_len, int nargs)
{
    uint32_t mask = 0u;
    int lim_a = (nargs < 32) ? nargs : 32;
    for (int ai = 0; ai < lim_a; ai++) {
        uint32_t ts = arg_off[ai];
        uint32_t te = ts + arg_len[ai];
        while (ts < te && is_space_ch((unsigned char)in[ts])) ts++;
        while (te > ts && is_space_ch((unsigned char)in[te - 1])) te--;
        if (te >= ts + 32u) {
            for (int si = sk_idx; si < num_skips; si++) {
                if (skips[si].s <= ts && te <= skips[si].e) { mask |= (1u << ai); break; }
                if (skips[si].s > ts) break;
            }
        }
    }
    return mask;
}

__host__ __device__ __noinline__ uint64_t pp_build_param_fchar_mask_ni(const VfsMacroDef& m, const PpVfsShared& sh) {
    uint64_t mask = 0ULL;
    if (m.num_params >= 0) {
        int tot = m.num_params + (m.has_named_va ? 1 : 0);
        for (int k = 0; k < tot; k++) {
            unsigned char fc = (unsigned char)sh.text[sh.params[m.param_start + k].off];
            mask |= (1ULL << (fc & 63u));
        }
        if (m.is_variadic && !m.has_named_va) mask |= (1ULL << ('_' & 63u));
    }
    return mask;
}

// __LINE__ is the line of the token in the source, or of the macro's name for one from a macro's
// body. So only frames that read source text count lines: the root and the arguments of its calls.
static constexpr uint8_t PPF_SOURCE = 64;

enum PpIterKind : uint8_t {
    ITF_SCAN  = 0,
    ITF_SUBST = 1,
    ITF_NRSEG = 2,
};

enum PpPopAction : uint8_t {
    POP_ROOT       = 0,
    POP_OBJ_DONE   = 1,
    POP_FUNC_DONE  = 2,
    POP_PAREN_DONE = 3,
    POP_SUBST_ARG  = 4,
    POP_NRSEG_ARG  = 5,
    POP_TRAIL_DONE = 6,
    POP_NRSEG_DONE = 7,
    POP_VAOPT      = 8,
};

enum PpCallFlags : uint8_t {
    CF_NO_TRAIL   = 1 << 0,
    CF_USE_CC     = 1 << 1,
    CF_TINY_CC    = 1 << 2,
    CF_PREV_DYN   = 1 << 3,
    CF_PAREN_WRAP = 1 << 4,
};

static constexpr int PP_ITER_MAX_STK = 20;   // in shared memory
static constexpr int PP_DEEP_STK     = 8192; // for the CPU

// Compact <=200B explicit stack frame (20 * 200 = 4,000B -> 16 blocks = 64,000B <= 64KB SMEM, keeping 64KB L1/SM!)
struct PpIterFrame {
    const char* in;
    const int32_t* hs;
    PpOutBuf out;
    uint32_t cur_line;
    uint32_t scr_mark;
    uint32_t i;
    uint32_t in_len;
    int16_t  hs_len;
    uint8_t  kind;
    uint8_t  pop_act;
    uint8_t  depth;
    uint8_t  sub_flags; // bit0=has_hash, bit1=prev_was_paste, bit2=has_scr_mark, bit4=the variable arguments have tokens, bit5=they have none, bit6=ITF_SCAN reads, or the call was in, source text (PPF_SOURCE)
    uint16_t vaopt_end; // ITF_SUBST: the ")" of the __VA_OPT__ it is in, or 0

    union {
        struct {
            const PpSpanSkip* skips;
            const int32_t* call_eff_hs;
            uint64_t call_cc_h1, call_cc_h2;
            uint64_t call_prev_eb[4];
            uint32_t next_sk_s;
            int32_t  last_fmid;
            uint32_t last_farg_s, last_farg_l, last_fout_s, last_fout_l, last_fline;
            int32_t  call_mid;
            uint32_t call_def_id;
            uint32_t call_out_mark, call_body_s;
            uint32_t call_arg_mark, call_alias_mark;
            uint32_t call_raw_as, call_raw_al;
            uint16_t call_arg_lines;
            int16_t  call_eff_hs_len;
            int16_t  call_prev_mhs;
            uint8_t  num_skips;
            uint8_t  sk_idx;
            uint8_t  call_cc_slot;
            uint8_t  call_flags;
        } scan;

        struct {
            const char*     arg_buf;
            const uint32_t* arg_off;
            const uint32_t* arg_len;
            PpSpanSkip*     skips;
            uint64_t        p_fchar_mask;
            uint32_t*       memo_ext; // offset and length of parameters 6 and up in the output, once expanded
            int32_t  mid;
            uint32_t def_id;
            uint32_t pre_exp_mask;
            uint32_t arg_memo_off[6];
            uint32_t arg_memo_len[6];
            uint32_t arg_s0;
            uint32_t post_j;
            uint32_t s_aoff0, s_alen0; // inline storage for fast 1-param arg so no scratch needed!
            int16_t  nargs;
            int16_t  cur_pidx;
            uint8_t  n_skips;
            uint8_t  arg_memo_st[6];
        } subst;

        struct {
            const char*     arg_buf;
            const uint32_t* arg_off;
            const uint32_t* arg_len;
            uint32_t nr_seg_off;
            uint32_t def_id;
            uint32_t p_off[8]; // if p_st==1 -> offset in arg_buf; if p_st==2 -> offset in out.buf
            uint32_t p_len[8];
            uint32_t arg_s0;
            uint32_t s_aoff0, s_alen0;
            int16_t  nargs;
            uint8_t  cur_pidx;
            uint8_t  p_st[8];
        } nrseg;
    } u;
};
static_assert(sizeof(PpIterFrame) <= 200u, "PpIterFrame must be <= 200B for 16 blocks/SM in 64KB SMEM");

// Outlined helper: push macro body frame (ITF_NRSEG or ITF_SUBST) onto stk[parent_sp + 1]
// Eliminates 3x lambda inlining inside pp_expand_iter!
__host__ __device__ __noinline__ bool pp_iter_start_macro_body_ni(
    PpExpCtx& ctx, PpIterFrame* stk, int parent_sp, uint8_t pop_act, uint32_t cur_line, int32_t mid,
    const char* arg_buf, const uint32_t* arg_off, const uint32_t* arg_len, int nargs,
    uint32_t s_aoff0, uint32_t s_alen0, bool use_inline_1p,
    PpOutBuf& dst_out, const int32_t* eff_hs, int eff_hs_len,
    uint8_t depth, uint32_t pre_exp_mask)
{
    const PpTuState&   st  = *ctx.st;
    const PpVfsShared& sh  = *ctx.sh;
    PpScratch&         scr = *ctx.scr;

    uint32_t def_id = st.macros[mid].def_id;
    const VfsMacroDef& m = sh.defs[def_id];
    if (m.body_len == 0) return false;

    if ((m.flags & VMD_PASTE_SUFFIX) && nargs >= 1) {
        uint32_t a0o = use_inline_1p ? s_aoff0 : arg_off[0];
        uint32_t a0l = use_inline_1p ? s_alen0 : arg_len[0];
        if (pp_try_paste_suffix_ni(m, sh, arg_buf, a0o, a0l, dst_out)) return false;
    }

    if ((m.flags & VMD_FUNC_NO_RESCAN) && ctx.shortcuts && sh.nr_segs && m.nr_seg_cnt > 0) {
        if (parent_sp + 1 >= ctx.stk_max) { ctx.too_big = true; return false; }
        PpIterFrame& nf = stk[parent_sp + 1];
        nf.kind = ITF_NRSEG; nf.pop_act = pop_act; nf.depth = depth; nf.sub_flags = stk[parent_sp].sub_flags & PPF_SOURCE;
        nf.cur_line = cur_line; nf.scr_mark = 0; nf.i = 0; nf.in_len = m.nr_seg_cnt;
        nf.in = sh.text + m.body_off; nf.out = dst_out; nf.hs = eff_hs; nf.hs_len = (int16_t)eff_hs_len;
        nf.u.nrseg.nr_seg_off = m.nr_seg_off;
        nf.u.nrseg.def_id     = def_id;
        nf.u.nrseg.arg_buf    = arg_buf;
        nf.u.nrseg.s_aoff0    = s_aoff0;
        nf.u.nrseg.s_alen0    = s_alen0;
        nf.u.nrseg.arg_off    = use_inline_1p ? &nf.u.nrseg.s_aoff0 : arg_off;
        nf.u.nrseg.arg_len    = use_inline_1p ? &nf.u.nrseg.s_alen0 : arg_len;
        nf.u.nrseg.nargs      = (int16_t)nargs;
        for (int k = 0; k < 8; k++) nf.u.nrseg.p_st[k] = 0;
        return true;
    }

    if (m.num_params < 0 && !(m.flags & VMD_HAS_HASH)) {
        if (parent_sp + 1 >= ctx.stk_max) { ctx.too_big = true; return false; }
        uint32_t smark = scr.mark();
        int32_t* rescan_hs = pp_copy_hideset(ctx, eff_hs, eff_hs_len, 1);
        if (!rescan_hs) return false;
        int rescan_hs_len = eff_hs_len;
        rescan_hs[rescan_hs_len++] = mid;
        PpIterFrame& sf = stk[parent_sp + 1];
        sf.kind      = ITF_SCAN;
        sf.pop_act   = pop_act;
        sf.depth     = depth + 1u;
        sf.sub_flags = 4u;
        sf.cur_line  = cur_line;
        sf.scr_mark  = smark;
        sf.i         = 0u;
        sf.in_len    = m.body_len;
        sf.in        = sh.text + m.body_off;
        sf.out       = dst_out;
        sf.hs        = rescan_hs;
        sf.hs_len    = (int16_t)rescan_hs_len;
        sf.u.scan.skips     = nullptr;
        sf.u.scan.num_skips = 0;
        sf.u.scan.sk_idx    = 0;
        sf.u.scan.next_sk_s = UINT32_MAX;
        sf.u.scan.last_fmid = -1;
        sf.u.scan.last_fout_l = 0;
        return true;
    }

    if (parent_sp + 1 >= ctx.stk_max) { ctx.too_big = true; return false; }
    uint32_t smark = scr.mark();
    uint32_t arg_bytes = 0;
    if (use_inline_1p) arg_bytes = s_alen0;
    else { for (int k = 0; k < nargs; k++) arg_bytes += arg_len[k]; }
    uint32_t avail = (scr.pos < scr.cap) ? (scr.cap - scr.pos) : 0u;
    uint32_t want  = m.body_len * 2u + arg_bytes * 4u + ctx.sub_base;
    if (want > ctx.sub_max) want = ctx.sub_max;
    if (avail > 8192u && want > (avail * 3u) / 4u) want = (avail * 3u) / 4u;
    uint32_t sub_cap = 0;
    char* sub_buf = scr.alloc(want, sub_cap);
    if (sub_cap < 16u) { ctx.too_big = true; scr.restore(smark); return false; }

    PpIterFrame& sf = stk[parent_sp + 1];
    sf.kind      = ITF_SUBST;
    sf.pop_act   = pop_act;
    sf.depth     = depth;
    sf.sub_flags = ((m.flags & VMD_HAS_HASH) ? 1u : 0u) | 4u | (stk[parent_sp].sub_flags & PPF_SOURCE);
    sf.cur_line  = cur_line;
    sf.scr_mark  = smark;
    sf.i         = 0u;
    sf.in_len    = m.body_len;
    sf.in        = sh.text + m.body_off;
    sf.out       = PpOutBuf{sub_buf, sub_cap - 1u, 0u, false};
    sf.hs        = eff_hs;
    sf.hs_len    = (int16_t)eff_hs_len;
    sf.u.subst.mid          = mid;
    sf.u.subst.def_id       = def_id;
    sf.u.subst.arg_buf      = arg_buf;
    sf.u.subst.s_aoff0      = s_aoff0;
    sf.u.subst.s_alen0      = s_alen0;
    sf.u.subst.arg_off      = use_inline_1p ? &sf.u.subst.s_aoff0 : arg_off;
    sf.u.subst.arg_len      = use_inline_1p ? &sf.u.subst.s_alen0 : arg_len;
    sf.u.subst.nargs        = (int16_t)nargs;
    sf.u.subst.n_skips      = 0u;
    sf.u.subst.pre_exp_mask = pre_exp_mask;
    sf.u.subst.p_fchar_mask = pp_build_param_fchar_mask_ni(m, sh);
    sf.u.subst.skips        = nullptr;
    sf.u.subst.memo_ext     = nullptr;
    sf.vaopt_end            = 0;
    for (int k = 0; k < 6; k++) sf.u.subst.arg_memo_st[k] = 0;
    return true;
}

// Outlined cold helper: attempt 1 hop of C99 trailing `(` chain
__host__ __device__ __noinline__ bool pp_iter_try_trail_hop_ni(PpExpCtx& ctx, PpIterFrame* stk, int parent_sp) {
    const PpTuState&   st    = *ctx.st;
    const PpVfsShared& sh    = *ctx.sh;
    const uint32_t*    bloom = ctx.bloom;
    PpScratch&         scr   = *ctx.scr;
    uint32_t           epoch = ctx.epoch;
    uint32_t           hmask = st.hash_cap - 1u;

    PpIterFrame& pf = stk[parent_sp];
    if (pf.i >= pf.in_len || pf.out.len <= pf.u.scan.call_out_mark || pf.out.overflow) return false;
    uint32_t pk = pp_skip_gap(pf.in, pf.in_len, pf.i);
    if (pk >= pf.in_len || pf.in[pk] != '(') return false;
    uint32_t te = pf.out.len;
    while (te > pf.u.scan.call_out_mark && is_space_ch((unsigned char)pf.out.buf[te - 1])) te--;
    uint32_t ts = te;
    while (ts > pf.u.scan.call_out_mark && is_ident_cont_ch((unsigned char)pf.out.buf[ts - 1])) ts--;
    if (ts >= te || !is_ident_start_ch((unsigned char)pf.out.buf[ts])) return false;
    if (const uint8_t id = pp_builtin_id(pf.out.buf + ts, te - ts); id >= PPB_HAS_INCLUDE) { // `#define HAS __has_attribute` and HAS(x)
        const uint64_t h = fnv1a_hash(pf.out.buf + ts, te - ts);
        const int32_t mid = pp_find_macro_epoch(st, sh, pf.out.buf + ts, te - ts, h, epoch);
        if (mid < 0 || sh.defs[st.macros[mid].def_id].num_params >= 0 || (ts > pf.u.scan.call_out_mark && pf.out.buf[ts - 1] == PP_PAINT)) return false;
        if (!ctx.for_if_expr && (id == PPB_HAS_INCLUDE || id == PPB_HAS_INCLUDE_NEXT)) { ctx.fail(PPE_HAS, pf.cur_line, 0u); return false; }
        pf.out.len = ts;
        pp_emit_has_ni(ctx, id, pf.in, pf.in_len, pf.i, pf.cur_line, pf.out);
        return false; // there is no body to expand
    }
    if (ts > pf.u.scan.call_out_mark && pf.out.buf[ts - 1] == PP_PAINT) return false;
    uint32_t tlen = te - ts;
    uint64_t th = fnv1a_hash(pf.out.buf + ts, tlen);
    int32_t tmid = (bloom_test(bloom, PP_BLOOM_MASK, th) &&
                    st.hash_head[(uint32_t)(th & hmask)] != PP_HASH_EMPTY)
                   ? pp_find_macro_epoch(st, sh, pf.out.buf + ts, tlen, th, epoch) : -1;
    if (tmid < 0 && ctx.counter_marks && ctx.counter_used && pp_mark_matters(pf.out.buf + ts, tlen, sh.digit_names)) ctx.number_matters = true;
    if (tmid < 0 || hideset_contains(pf.u.scan.call_eff_hs, pf.u.scan.call_eff_hs_len, tmid)) return false;
    const VfsMacroDef& tm = sh.defs[st.macros[tmid].def_id];
    if (tm.num_params < 0) return false;
    if (ctx.deps) ctx.deps->record(th, st.macros[tmid].def_id);
    pf.out.len = ts;
    uint32_t ck = pk + 1u;
    uint32_t cam = scr.mark();
    PpArgs a;
    uint32_t gap_lines = 0;
    for (uint32_t q = pf.i; q < pk; q++) gap_lines += pf.in[q] == '\n';
    pp_collect_args_ni(ctx, pf.in, pf.in_len, ck, tm, gap_lines, a);
    if (ctx.too_big) return false;
    a.lines += gap_lines;
    if (const int32_t e = pp_check_args(tm, a.n, a.closed)) { ctx.fail(e, pf.cur_line, st.macros[tmid].def_id); return false; }
    pf.u.scan.call_arg_mark = cam;
    pf.u.scan.call_arg_lines += a.lines;
    pf.i = ck;
    if (pp_iter_start_macro_body_ni(ctx, stk, parent_sp, POP_TRAIL_DONE, pf.cur_line, tmid,
                                    a.buf, a.off, a.len, a.n, 0u, 0u, false,
                                    pf.out, pf.u.scan.call_eff_hs, pf.u.scan.call_eff_hs_len,
                                    pf.depth + 1u, 0u)) {
        return true;
    }
    scr.restore(cam);
    return false;
}

// The prefix of a character constant after a name: 'L', 'u', 'U', '8' for u8, or 0.
__host__ __device__ __forceinline__ char pp_char_prefix(const char* s, uint32_t n) {
    if (n == 1u && (s[0] == 'L' || s[0] == 'u' || s[0] == 'U')) return s[0];
    return n == 2u && s[0] == 'u' && s[1] == '8' ? '8' : 0;
}

// Is there one token across position j, where ## has joined two?
__host__ __device__ __noinline__ bool pp_paste_ok_ni(const char* b, uint32_t j, uint32_t n) {
    const char l = b[j - 1], r = b[j];
    if (is_ident_cont_ch((unsigned char)l) || (l == '.' && is_digit_ch((unsigned char)r))) {
        uint32_t s = j - 1u;
        while (s > 0 && (is_ident_cont_ch((unsigned char)b[s - 1]) || b[s - 1] == '.' ||
                         ((b[s - 1] == '+' || b[s - 1] == '-') && s > 1u && ((b[s - 2] | 32) == 'e' || (b[s - 2] | 32) == 'p')))) s--;
        while (s < j && b[s] != '.' && !is_ident_cont_ch((unsigned char)b[s])) s++;
        const bool number = is_digit_ch((unsigned char)b[s]) || (b[s] == '.' && s + 1u < n && is_digit_ch((unsigned char)b[s + 1u]));
        if (number) return is_ident_cont_ch((unsigned char)r) || r == '.' || ((r == '+' || r == '-') && ((l | 32) == 'e' || (l | 32) == 'p'));
        if (l == '.') { uint32_t dots = 1; while (dots < j - s && b[j - 1u - dots] == '.') dots++; return dots % 3u != 0u; } // not after `...`
        while (s < j && !is_ident_start_ch((unsigned char)b[s])) s++;
        if (r == '"' || r == '\'') return pp_char_prefix(b + s, j - s) != 0;
        if (!is_ident_cont_ch((unsigned char)r)) return false;
        if (!is_digit_ch((unsigned char)r)) return true;
        uint32_t e = j; // a name takes a number only if that has no point or sign
        while (e < n && is_ident_cont_ch((unsigned char)b[e])) e++;
        return !(e < n && (b[e] == '.' || ((b[e] == '+' || b[e] == '-') && e > j && ((b[e - 1] | 32) == 'e' || (b[e - 1] | 32) == 'p'))));
    }
    for (const char* op = "->\0++\0--\0<<\0>>\0<=\0>=\0==\0!=\0&&\0||\0*=\0/=\0%=\0+=\0-=\0<<=\0>>=\0&=\0^=\0|=\0##\0<:\0:>\0<%\0%>\0"; *op;) {
        const uint32_t len = dev_strlen(op);
        for (uint32_t k = 1; k < len; k++) if (j >= k && j + (len - k) <= n && dev_streq(b + j - k, len, op, len)) return true;
        op += len + 1u;
    }
    return false;
}

// Outlined cold helper: handle `#` and `##` inside ITF_SUBST
__host__ __device__ __noinline__ void pp_iter_subst_hash_ni(
    PpExpCtx& ctx, const VfsMacroDef& m, const PpVfsShared& sh,
    const char* body, uint32_t blen, uint32_t& i,
    PpIterFrame& f, bool& prev_was_paste, bool lhs_empty, uint32_t& paste_at)
{
    if (i + 1 < blen && body[i + 1] == '#') {
        i += 2;
        while (i < blen && (body[i] == ' ' || body[i] == '\t')) i++;
        if (lhs_empty) { prev_was_paste = true; return; } // there is nothing to join the next token to
        while (f.out.len > 0 && f.out.len <= f.out.cap &&
               is_space_ch((unsigned char)f.out.buf[f.out.len - 1])) f.out.len--;
        pp_unpaint_tail(f.out);
        if (m.is_variadic && f.out.len > 0 && f.out.len <= f.out.cap && f.out.buf[f.out.len - 1] == ',' &&
            i < blen && is_ident_start_ch((unsigned char)body[i])) {
            uint32_t j = i;
            while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
            int pidx = pp_find_param_idx(m, sh, body + i, j - i, fnv1a_hash(body + i, j - i));
            if (pidx == m.num_params) {
                bool va_empty = (pidx >= f.u.subst.nargs);
                if (!va_empty) {
                    uint32_t k = 0;
                    while (k < f.u.subst.arg_len[pidx] && is_space_ch((unsigned char)f.u.subst.arg_buf[f.u.subst.arg_off[pidx] + k])) k++;
                    if (k == f.u.subst.arg_len[pidx]) va_empty = true;
                }
                if (va_empty) f.out.len--;
                else pp_out_puts_ni(f.out, f.u.subst.arg_buf + f.u.subst.arg_off[pidx], f.u.subst.arg_len[pidx]);
                i = j;
                prev_was_paste = false;
                return;
            }
        }
        prev_was_paste = true;
        paste_at = f.out.len;
        return;
    }
    prev_was_paste = false;
    if (m.num_params >= 0) {
        i++;
        while (i < blen && (body[i] == ' ' || body[i] == '\t')) i++;
        if (i < blen && is_ident_start_ch((unsigned char)body[i])) {
            uint32_t j = i;
            while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
            int pidx = pp_find_param_idx(m, sh, body + i, j - i, fnv1a_hash(body + i, j - i));
            if (pidx >= 0) {
                bool v = (pidx < f.u.subst.nargs);
                pp_emit_arg_stringified(f.u.subst.arg_buf, v ? f.u.subst.arg_off[pidx] : 0u, v ? f.u.subst.arg_len[pidx] : 0u, v, f.out);
                i = j; return;
            }
        }
        ctx.fail(PPE_DEFINE, f.cur_line, f.u.subst.def_id); // # has to be followed by a parameter
        return;
    }
    f.out.putc('#');
    i++;
}

// Inline fast copy: ALWAYS 4-byte aligned destination stores + __funnelshift_r for ALL relative alignments (0,1,2,3)!
// Uses __restrict__ + __ldg so ptxas pipelines multiple LDGs in flight -> 3x-5x faster on ITF_NRSEG / PpSpanSkip / PpCallCache!
// Whether two characters that come from different tokens would be read as one token when they touch.
__host__ __device__ __forceinline__ bool pp_chars_join(char a, char b) {
    const bool name = is_ident_cont_ch((unsigned char)a);
    if (is_ident_cont_ch((unsigned char)b)) return name || (a == '.' && is_digit_ch((unsigned char)b));
    switch (b) {
        case '=': return a == '+' || a == '-' || a == '*' || a == '/' || a == '%' || a == '&' || a == '|' || a == '^' || a == '<' || a == '>' || a == '=' || a == '!';
        case '+': case '-': return a == b || a == 'e' || a == 'E' || a == 'p' || a == 'P'; // 0xE+1 is one (bad) number
        case '&': case '|': case '<': case '#': return a == b;
        case '>': return a == '>' || a == '-' || a == ':' || a == '%';
        case ':': return a == '<' || a == '%';
        case '%': return a == '<';
        case '/': case '*': return a == '/';
        case '.': return a == '.' || (name && a <= '9') || a == 'x' || a == 'X';
        case '"': case '\'': return name;
        default: return false;
    }
}
template <class Out> __host__ __device__ __forceinline__ void pp_keep_apart(Out& out, char next) {
    if (out.len > 0u && out.len <= out.cap && pp_chars_join(out.buf[out.len - 1u], next)) out.putc(PP_SEP);
}
// In front of an argument that is still to be expanded
template <class Out> __host__ __device__ __forceinline__ void pp_keep_apart_unknown(Out& out) {
    if (out.len == 0u || out.len > out.cap) return;
    const unsigned char a = (unsigned char)out.buf[out.len - 1u];
    if (a > ' ' && a != '(' && a != ')' && a != ',' && a != ';' && a != '[' && a != ']' && a != '{' && a != '}') out.putc(PP_SEP);
}

__host__ __device__ __forceinline__ void pp_out_puts_fast(PpOutBuf& out, const char* __restrict__ s, uint32_t len) {
    char* __restrict__ ob = out.buf;
    uint32_t oc = out.cap;
    uint32_t ol = out.len;
    if (ol + len <= oc) {
        char* __restrict__ dp = ob + ol;
        if (len >= 8u) {
            uint32_t k = 0;
            while (((uintptr_t)(dp + k) & 3u) != 0u) { dp[k] = __ldg(s + k); k++; }
            uint32_t rem = len - k;
            uint32_t n4  = rem >> 2;
            uint32_t* __restrict__ d4 = (uint32_t*)(dp + k);
            const char* __restrict__ sp = s + k;
            uint32_t smis = (uint32_t)((uintptr_t)sp & 3u);
            if (smis == 0u) {
                const uint32_t* __restrict__ s4 = (const uint32_t*)sp;
                uint32_t j = 0;
                for (; j + 1u < n4; j += 2u) {
                    uint32_t w0 = __ldg(s4 + j);
                    uint32_t w1 = __ldg(s4 + j + 1u);
                    d4[j]      = w0;
                    d4[j + 1u] = w1;
                }
                if (j < n4) d4[j] = __ldg(s4 + j);
            } else {
                const uint32_t* __restrict__ s4 = (const uint32_t*)((uintptr_t)sp & ~uintptr_t(3u));
                uint32_t sh_bits = smis << 3;
                uint32_t prev = __ldg(s4);
                for (uint32_t j = 0; j < n4; j++) {
                    uint32_t cur = __ldg(s4 + j + 1u);
                    d4[j] = __funnelshift_r(prev, cur, sh_bits);
                    prev = cur;
                }
            }
            for (uint32_t j = k + (n4 << 2); j < len; j++) dp[j] = __ldg(s + j);
        } else {
            for (uint32_t k = 0; k < len; k++) dp[k] = __ldg(s + k);
        }
        out.len = ol + len;
    } else {
        uint32_t avail = (ol < oc) ? (oc - ol) : 0u;
        for (uint32_t k = 0; k < avail; k++) ob[ol + k] = __ldg(s + k);
        out.len = ol + len;
        out.overflow = true;
    }
}

// Inline 1-token fast-path for pp_slice_needs_expand: handles ~80% of macro args (single non-macro ident or number) with ZERO ABI call!
__host__ __device__ __forceinline__ bool pp_slice_needs_expand_fast(
    const char* s, uint32_t len, const PpTuState& st, const uint32_t* bloom,
    const uint32_t* gbloom, PpDepLog* deps, uint32_t hmask)
{
    if (len == 0u) return false;
    if (!deps && len <= 32u) {
        unsigned char c0 = (unsigned char)s[0];
        if (is_digit_ch(c0)) {
            uint32_t q = 1u;
            while (q < len && (is_ident_cont_ch((unsigned char)s[q]) || s[q] == '.')) q++;
            if (q == len) return false;
        } else if (is_ident_start_ch(c0) && !(c0 == '_' && len >= 8u && s[1] == '_')) {
            uint64_t h = 14695981039346656037ULL;
            h ^= c0; h *= 1099511628211ULL;
            uint32_t q = 1u;
            while (q < len) {
                unsigned char ch = (unsigned char)s[q];
                if (!is_ident_cont_ch(ch)) break;
                if (ch == PP_CTR_MARK) return true;
                h ^= ch; h *= 1099511628211ULL;
                q++;
            }
            if (q == len) {
                if ((gbloom && !bloom_test_ldg(gbloom, PP_GBLOOM_MASK, h)) ||
                    !bloom_test(bloom, PP_BLOOM_MASK, h) ||
                    st.hash_head[(uint32_t)(h & hmask)] == PP_HASH_EMPTY) {
                    return false;
                }
                return true;
            }
        }
    }
    return pp_slice_needs_expand_ni(s, len, bloom, gbloom, deps);
}

// Outlined cold helper: dispatch function-like macro call from ITF_SCAN!
// Split from object-like dispatch so neither path pays the other's register/spill footprint!
__host__ __device__ __noinline__ bool pp_iter_dispatch_func_ni(
    PpExpCtx& ctx, PpIterFrame* stk, int& sp, PpOutBuf& out,
    uint32_t& cur_line, uint32_t& i, uint32_t j, uint32_t next_sk_s,
    int32_t mid, const int32_t* eff_hs, int eff_hs_len, uint32_t alias_hs_mark, bool& pushed)
{
    const PpTuState&   st    = *ctx.st;
    const PpVfsShared& sh    = *ctx.sh;
    const uint32_t*    bloom = ctx.bloom;
    PpScratch&         scr   = *ctx.scr;
    PpIterFrame&       f     = stk[sp];
    const char*        in    = f.in;
    uint32_t           in_len = f.in_len;

    uint32_t k = pp_skip_gap(in, in_len, j);
    if (k >= in_len || in[k] != '(') {
        ctx.bare_func = true;
        scr.restore(alias_hs_mark);
        return false;
    }
    uint32_t gap_lines = 0;
    for (uint32_t q = j; q < k; q++) gap_lines += in[q] == '\n';

    uint32_t m_def_id = st.macros[mid].def_id;
    const VfsMacroDef& m = sh.defs[m_def_id];

    const VfsMacroDef* const_m = nullptr;
    int8_t paren_wrap_mode = -1;
    uint32_t inner_def_id = m_def_id;
    if (m.flags & VMD_FUNC_CONST) {
        const_m = &m;
    } else if (!ctx.shortcuts) {
        // see pp_has_call_ni()
    } else if ((m.extra_flags & VMDX_PAREN_ARG) && m.num_params == 1 && !m.is_variadic && m.paste_sfx_off == 0u) {
        paren_wrap_mode = (int8_t)m.paste_sfx_len;
    } else if ((m.flags & VMD_CALL_WRAPPER) && !ctx.mut_bloom) {
        pp_resolve_call_wrapper_ni(ctx, mid, m, eff_hs, eff_hs_len, const_m, paren_wrap_mode, inner_def_id);
    }
    if (const_m) {
        k++;
        const uint32_t am = scr.mark();
        PpArgs a;
        pp_collect_args_ni(ctx, in, in_len, k, m, gap_lines, a);
        scr.restore(am);
        if (const int32_t e = pp_check_args(m, a.n, a.closed)) ctx.fail(e, cur_line, m_def_id);
        scr.restore(alias_hs_mark);
        out.putc(PP_SEP);
        if (const_m->body_len > 0) pp_out_puts_fast(out, sh.text + const_m->body_off, const_m->body_len);
        out.putc(PP_SEP);
        a.lines += gap_lines;
        if (f.pop_act == POP_ROOT) for (uint32_t nl = 0; nl < a.lines; nl++) out.putc('\n');
        if (f.sub_flags & PPF_SOURCE) cur_line += a.lines;
        i = k; return true;
    }
    k++;
    uint32_t raw_a_s = k;
    uint32_t arg_mark = scr.mark();
    uint32_t s_aoff0 = 0u, s_alen0 = 0u;
    const char* args_in = in; // the text the offsets below refer to
    uint32_t* arg_off = nullptr;
    uint32_t* arg_len = nullptr;
    uint32_t arg_lines = gap_lines;
    int nargs = 0;
    bool fast_1p_done = false;
    if (m.num_params == 1 && !m.is_variadic && gap_lines == 0) {
        uint32_t fk = k;
        int pd = 1;
        bool simple = true;
        while (fk < in_len && pd > 0) {
            char ac = in[fk];
            if (ac == '(') { pd++; fk++; }
            else if (ac == ')') { pd--; fk++; }
            else if (ac == '"' || ac == '\'' || ac == '/' || ac == '\\' || ac == '\n' || (ac == ',' && pd == 1)) {
                simple = false; break;
            } else fk++;
        }
        if (simple && pd == 0) {
            s_aoff0 = k;
            s_alen0 = (fk > k + 1u) ? (fk - 1u - k) : 0u;
            nargs = 1;
            k = fk;
            fast_1p_done = true;
        }
    }
    if (!fast_1p_done) {
        PpArgs a;
        pp_collect_args_ni(ctx, in, in_len, k, m, gap_lines, a);
        const int32_t e = ctx.too_big ? PPE_NONE : pp_check_args(m, a.n, a.closed);
        if (e || ctx.too_big) {
            if (e) ctx.fail(e, cur_line, m_def_id);
            i = in_len;
            return true;
        }
        args_in = a.buf; arg_off = a.off; arg_len = a.len; nargs = a.n; arg_lines += a.lines;
    }
    uint32_t raw_a_l = (k > raw_a_s) ? (k - 1u - raw_a_s) : 0u;
    uint32_t pk_chk = pp_skip_gap(in, in_len, k);
    bool no_trail_paren = (pk_chk >= in_len || in[pk_chk] != '(');

    if ((m.extra_flags & VMDX_SIMPLE_PASTE) && nargs >= 1 && no_trail_paren && arg_lines == 0 && !ctx.deps && !ctx.mut_bloom &&
        !(ctx.counter_marks && ctx.counter_used)) {
        uint32_t a0o = fast_1p_done ? s_aoff0 : arg_off[0];
        uint32_t a0l = fast_1p_done ? s_alen0 : arg_len[0];
        const char* a = args_in + a0o;
        uint32_t al = a0l;
        while (al > 0 && is_space_ch((unsigned char)__ldg(a))) { a++; al--; }
        while (al > 0 && is_space_ch((unsigned char)__ldg(a + al - 1))) al--;
        if (al > 0) {
            uint32_t pk = m.nr_seg_off;
            uint32_t pre_len  = pk & 0xFFu;
            uint32_t post_off = (pk >> 8) & 0xFFu;
            uint32_t tok_off  = (pk >> 16) & 0xFFu;
            bool is_pfx       = (pk >> 24) != 0u;
            const char* body  = sh.text + m.body_off;
            uint64_t ph = 14695981039346656037ULL;
            uint32_t plen = 0u;
            bool ok_tok = true;
            unsigned char fc = is_pfx ? (unsigned char)__ldg(body + tok_off) : (unsigned char)__ldg(a);
            if (is_pfx) {
                for (uint32_t q = tok_off; q < pre_len; q++) {
                    ph ^= (unsigned char)__ldg(body + q); ph *= 1099511628211ULL; plen++;
                }
                for (uint32_t q = 0; q < al; q++) {
                    unsigned char ac = (unsigned char)__ldg(a + q);
                    if ((uint32_t)(PP_CC[ac] - 1u) >= 2u) { ok_tok = false; break; }
                    ph ^= ac; ph *= 1099511628211ULL; plen++;
                }
            } else {
                for (uint32_t q = 0; q < al; q++) {
                    unsigned char ac = (unsigned char)__ldg(a + q);
                    if ((uint32_t)(PP_CC[ac] - 1u) >= 2u) { ok_tok = false; break; }
                    ph ^= ac; ph *= 1099511628211ULL; plen++;
                }
                for (uint32_t q = post_off; q < tok_off; q++) {
                    ph ^= (unsigned char)__ldg(body + q); ph *= 1099511628211ULL; plen++;
                }
            }
            if (ok_tok && !(fc == '_' && plen >= 8u) &&
                (!ctx.gbloom || !bloom_test_ldg(ctx.gbloom, PP_GBLOOM_MASK, ph))) {
                out.putc(PP_SEP);
                if (pre_len) pp_out_puts_fast(out, body, pre_len);
                pp_out_puts_fast(out, a, al);
                if (post_off < m.body_len) pp_out_puts_fast(out, body + post_off, m.body_len - post_off);
                out.putc(PP_SEP);
                scr.restore(arg_mark); scr.restore(alias_hs_mark);
                i = k; return true;
            }
        }
    }

    if ((m.flags & VMD_PASTE_SUFFIX) && nargs >= 1 && no_trail_paren && arg_lines == 0) {
        uint32_t a0o = fast_1p_done ? s_aoff0 : arg_off[0];
        uint32_t a0l = fast_1p_done ? s_alen0 : arg_len[0];
        uint32_t out_save = out.len;
        out.putc(PP_SEP);
        if (pp_try_paste_suffix_ni(m, sh, args_in, a0o, a0l, out)) {
            out.putc(PP_SEP);
            scr.restore(arg_mark); scr.restore(alias_hs_mark);
            i = k; return true;
        }
        out.len = out_save;
    }

    if (paren_wrap_mode >= 0 && nargs >= 1 && no_trail_paren && arg_lines == 0) {
        uint32_t a0o = fast_1p_done ? s_aoff0 : arg_off[0];
        uint32_t a0l = fast_1p_done ? s_alen0 : arg_len[0];
        const char* a = args_in + a0o;
        uint32_t al = a0l;
        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
        out.putc(PP_SEP);
        if (paren_wrap_mode) out.putc('(');
        if (al == 0 || (!ctx.mut_bloom && !pp_slice_needs_expand_fast(a, al, st, bloom, ctx.gbloom, ctx.deps, st.hash_cap - 1u))) {
            if (al > 0) pp_out_puts_fast(out, a, al);
            if (paren_wrap_mode) out.putc(')');
            out.putc(PP_SEP);
            scr.restore(arg_mark); scr.restore(alias_hs_mark);
            i = k; return true;
        }
        if (sp + 1 < ctx.stk_max) {
            f.u.scan.call_arg_mark   = arg_mark;
            f.u.scan.call_alias_mark = alias_hs_mark;
            f.u.scan.call_flags      = paren_wrap_mode ? CF_PAREN_WRAP : 0u;
            f.u.scan.call_mid        = mid;
            f.u.scan.call_def_id     = inner_def_id;
            f.u.scan.call_body_s     = out.len;
            f.i = k; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
            PpIterFrame& cf = stk[sp + 1];
            cf.kind = ITF_SCAN; cf.pop_act = POP_PAREN_DONE; cf.depth = f.depth + 1u; cf.sub_flags = f.sub_flags & PPF_SOURCE;
            cf.cur_line = cur_line; cf.scr_mark = 0; cf.i = 0; cf.in_len = al;
            cf.in = a; cf.out = out; cf.hs = eff_hs; cf.hs_len = (int16_t)eff_hs_len;
            cf.u.scan.skips = nullptr; cf.u.scan.num_skips = 0; cf.u.scan.sk_idx = 0; cf.u.scan.next_sk_s = UINT32_MAX;
            cf.u.scan.last_fmid = -1; cf.u.scan.last_fout_l = 0;
            sp++; pushed = true; return true;
        }
    }

    if ((m.flags & VMD_FUNC_NO_RESCAN) && ctx.shortcuts && sh.nr_segs && m.nr_seg_cnt > 0 &&
        no_trail_paren && arg_lines == 0 && sp + 1 < ctx.stk_max) {
        out.putc(PP_SEP);
        f.u.scan.call_body_s     = out.len;
        f.u.scan.call_arg_mark   = arg_mark;
        f.u.scan.call_alias_mark = alias_hs_mark;
        f.i = k; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
        PpIterFrame& nf = stk[sp + 1];
        nf.kind = ITF_NRSEG; nf.pop_act = POP_NRSEG_DONE; nf.depth = f.depth; nf.sub_flags = f.sub_flags & PPF_SOURCE;
        nf.cur_line = cur_line; nf.scr_mark = 0; nf.i = 0; nf.in_len = m.nr_seg_cnt;
        nf.in = sh.text + m.body_off; nf.out = out; nf.hs = eff_hs; nf.hs_len = (int16_t)eff_hs_len;
        nf.u.nrseg.nr_seg_off = m.nr_seg_off;
        nf.u.nrseg.def_id     = m_def_id;
        nf.u.nrseg.arg_buf    = args_in;
        nf.u.nrseg.s_aoff0    = s_aoff0;
        nf.u.nrseg.s_alen0    = s_alen0;
        nf.u.nrseg.arg_off    = fast_1p_done ? &nf.u.nrseg.s_aoff0 : arg_off;
        nf.u.nrseg.arg_len    = fast_1p_done ? &nf.u.nrseg.s_alen0 : arg_len;
        nf.u.nrseg.nargs      = (int16_t)nargs;
        for (int q = 0; q < 8; q++) nf.u.nrseg.p_st[q] = 0;
        sp++; pushed = true; return true;
    }

    if (!out.overflow && no_trail_paren && arg_lines == 0 &&
        mid == f.u.scan.last_fmid && cur_line == f.u.scan.last_fline &&
        raw_a_l == f.u.scan.last_farg_l && f.u.scan.last_fout_l > 0 &&
        dev_streq(in + raw_a_s, raw_a_l, in + f.u.scan.last_farg_s, raw_a_l)) {
        scr.restore(arg_mark); scr.restore(alias_hs_mark);
        out.putc(PP_SEP); pp_out_puts_fast(out, out.buf + f.u.scan.last_fout_s, f.u.scan.last_fout_l); out.putc(PP_SEP);
        i = k; return true;
    }

    bool tiny_cc = ((m.num_params == 1 && !m.is_variadic && raw_a_l <= 16u) ||
                    (m.num_params <= 4 && !m.is_variadic && raw_a_l <= 32u && m.body_len >= 12u));
    bool use_cc = (!out.overflow && no_trail_paren && arg_lines == 0 &&
                   raw_a_l <= 256u && m.num_params <= 6 && ctx.ccache != nullptr &&
                   !(m.flags & (VMD_FUNC_NO_RESCAN | VMD_PASTE_SUFFIX)) &&
                   (m.body_len >= 48u || tiny_cc));
    uint64_t cc_h1 = 0, cc_h2 = 0;
    uint32_t cc_slot = 0, cc_len = 0;
    const char* cc_ptr = nullptr;
    if (use_cc && pp_ccache_lookup(ctx.ccache, ctx.cc_text, ctx.root_out_buf, m_def_id, in + raw_a_s, raw_a_l, eff_hs, eff_hs_len, cc_h1, cc_h2, cc_slot, cc_ptr, cc_len)) {
        scr.restore(arg_mark); scr.restore(alias_hs_mark);
        out.putc(PP_SEP); pp_out_puts_fast(out, cc_ptr, cc_len); out.putc(PP_SEP);
        i = k; return true;
    }

    uint32_t c_pre_mask = 0u;
    if (f.u.scan.skips && args_in == in && f.u.scan.sk_idx < f.u.scan.num_skips && !(m.flags & VMD_FUNC_NO_RESCAN)) {
        uint32_t tmp_o = s_aoff0, tmp_l = s_alen0;
        c_pre_mask = pp_check_pre_exp_mask_ni(in, f.u.scan.skips, f.u.scan.sk_idx, f.u.scan.num_skips,
                                              fast_1p_done ? &tmp_o : arg_off,
                                              fast_1p_done ? &tmp_l : arg_len, nargs);
    }

    f.u.scan.call_mid        = mid;
    f.u.scan.call_def_id     = m_def_id;
    f.u.scan.call_out_mark   = out.len;
    out.putc(PP_SEP);
    f.u.scan.call_body_s     = out.len;
    f.u.scan.call_arg_mark   = arg_mark;
    f.u.scan.call_alias_mark = alias_hs_mark;
    f.u.scan.call_raw_as     = raw_a_s;
    f.u.scan.call_raw_al     = raw_a_l;
    f.u.scan.call_arg_lines  = (uint16_t)arg_lines;
    f.u.scan.call_eff_hs     = eff_hs;
    f.u.scan.call_eff_hs_len = (int16_t)eff_hs_len;
    f.u.scan.call_prev_mhs   = (int16_t)ctx.min_hs_hit;
    f.u.scan.call_cc_h1      = cc_h1;
    f.u.scan.call_cc_h2      = cc_h2;
    f.u.scan.call_cc_slot    = (uint8_t)cc_slot;
    f.u.scan.call_flags      = (no_trail_paren ? CF_NO_TRAIL : 0u) |
                               (use_cc ? CF_USE_CC : 0u) |
                               (tiny_cc ? CF_TINY_CC : 0u) |
                               (ctx.used_dynamic_builtin ? CF_PREV_DYN : 0u);
    if (use_cc) {
        for (int q = 0; q < 4; q++) { f.u.scan.call_prev_eb[q] = ctx.call_exp_bloom[q]; ctx.call_exp_bloom[q] = 0ULL; }
        pp_exp_bloom_set(ctx.call_exp_bloom, mid);
    }
    ctx.used_dynamic_builtin = false;
    ctx.min_hs_hit = 9999;
    f.i = k; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
    if (m.body_len > 0 &&
        pp_iter_start_macro_body_ni(ctx, stk, sp, POP_FUNC_DONE, cur_line, mid,
                                    args_in, arg_off, arg_len, nargs, s_aoff0, s_alen0, fast_1p_done,
                                    f.out, eff_hs, eff_hs_len, f.depth, c_pre_mask)) {
        sp++;
        pushed = true;
        return true;
    }
    out = f.out;
    bool call_dyn = ctx.used_dynamic_builtin;
    int  call_mhs = ctx.min_hs_hit;
    ctx.used_dynamic_builtin = ((f.u.scan.call_flags & CF_PREV_DYN) != 0) || call_dyn;
    ctx.min_hs_hit = (f.u.scan.call_prev_mhs < call_mhs) ? f.u.scan.call_prev_mhs : call_mhs;
    if (use_cc) { for (int q = 0; q < 4; q++) ctx.call_exp_bloom[q] |= f.u.scan.call_prev_eb[q]; }
    scr.restore(arg_mark);
    if (!no_trail_paren && out.len > f.u.scan.call_out_mark) {
        f.out = out;
        if (pp_iter_try_trail_hop_ni(ctx, stk, sp)) { sp++; pushed = true; return true; }
        out = f.out;
    }
    scr.restore(alias_hs_mark);
    out.putc(PP_SEP);
    if (f.pop_act == POP_ROOT) for (uint32_t nl = 0; nl < f.u.scan.call_arg_lines; nl++) out.putc('\n');
    if (f.sub_flags & PPF_SOURCE) cur_line += f.u.scan.call_arg_lines;
    i = f.i; return true;
}

// Outlined lean helper: dispatch non-trivial object-like macro call from ITF_SCAN!
__host__ __device__ __noinline__ bool pp_iter_dispatch_obj_ni(
    PpExpCtx& ctx, PpIterFrame* stk, int& sp, PpOutBuf& out,
    uint32_t& cur_line, uint32_t& i, uint32_t j, uint32_t next_sk_s,
    int32_t mid, bool& pushed)
{
    const PpTuState&   st    = *ctx.st;
    const PpVfsShared& sh    = *ctx.sh;
    PpScratch&         scr   = *ctx.scr;
    PpIterFrame&       f     = stk[sp];
    const char*        in    = f.in;
    uint32_t           in_len = f.in_len;

    const VfsMacroDef& m0 = sh.defs[st.macros[mid].def_id];
    const int32_t* eff_hs = f.hs;
    int eff_hs_len = f.hs_len;
    uint32_t alias_hs_mark = scr.mark();
    if (m0.extra_flags & VMDX_SINGLE_IDENT) {
        int32_t* hop_hs = pp_copy_hideset(ctx, f.hs, f.hs_len, 8);
        if (!hop_hs) return true;
        eff_hs = hop_hs;
        pp_follow_obj_alias(ctx, in, in_len, j, mid, hop_hs, eff_hs_len);
    }
    uint32_t m_def_id = st.macros[mid].def_id;
    const VfsMacroDef& m = sh.defs[m_def_id];
    if (m.num_params >= 0) {
        // The `(` stands behind the alias, so the expansion of the alias is over: its name can be used again
        // in the arguments, as in `#define ROUND ROUND_` and ROUND(ROUND(x)).
        return pp_iter_dispatch_func_ni(ctx, stk, sp, out, cur_line, i, j, next_sk_s, mid, f.hs, f.hs_len, alias_hs_mark, pushed);
    }

    if (m.flags & VMD_EMPTY) { scr.restore(alias_hs_mark); out.putc(PP_SEP); i = j; return true; }
    if (m.flags & VMD_SIMPLE_LIT) {
        scr.restore(alias_hs_mark);
        out.putc(PP_SEP); pp_out_puts_fast(out, sh.text + m.body_off, m.body_len); out.putc(PP_SEP);
        i = j; return true;
    }
    uint32_t pk_chk = pp_skip_gap(in, in_len, j);
    bool no_trail_paren = (pk_chk >= in_len || in[pk_chk] != '(');
    // Not for a macro that was reached through others: their names stay as they are in it.
    if (!out.overflow && no_trail_paren && eff_hs_len == f.hs_len &&
        mid == f.u.scan.last_fmid && cur_line == f.u.scan.last_fline &&
        f.u.scan.last_farg_l == UINT32_MAX && f.u.scan.last_fout_l > 0) {
        scr.restore(alias_hs_mark);
        out.putc(PP_SEP); pp_out_puts_fast(out, out.buf + f.u.scan.last_fout_s, f.u.scan.last_fout_l); out.putc(PP_SEP);
        i = j; return true;
    }
    bool use_cc = (!out.overflow && no_trail_paren && ctx.ccache != nullptr && m.body_len >= 12u);
    uint64_t cc_h1 = 0, cc_h2 = 0;
    uint32_t cc_slot = 0, cc_len = 0;
    const char* cc_ptr = nullptr;
    if (use_cc && pp_ccache_lookup(ctx.ccache, ctx.cc_text, ctx.root_out_buf, m_def_id, nullptr, UINT32_MAX, eff_hs, eff_hs_len, cc_h1, cc_h2, cc_slot, cc_ptr, cc_len)) {
        scr.restore(alias_hs_mark);
        out.putc(PP_SEP); pp_out_puts_fast(out, cc_ptr, cc_len); out.putc(PP_SEP);
        i = j; return true;
    }

    f.u.scan.call_mid        = mid;
    f.u.scan.call_def_id     = m_def_id;
    f.u.scan.call_out_mark   = out.len;
    out.putc(PP_SEP);
    f.u.scan.call_body_s     = out.len;
    f.u.scan.call_alias_mark = alias_hs_mark;
    f.u.scan.call_arg_mark   = alias_hs_mark;
    f.u.scan.call_arg_lines  = 0u;
    f.u.scan.call_eff_hs     = eff_hs;
    f.u.scan.call_eff_hs_len = (int16_t)eff_hs_len;
    f.u.scan.call_prev_mhs   = (int16_t)ctx.min_hs_hit;
    f.u.scan.call_cc_h1      = cc_h1;
    f.u.scan.call_cc_h2      = cc_h2;
    f.u.scan.call_cc_slot    = (uint8_t)cc_slot;
    f.u.scan.call_flags      = (no_trail_paren ? CF_NO_TRAIL : 0u) |
                               (use_cc ? CF_USE_CC : 0u) |
                               (ctx.used_dynamic_builtin ? CF_PREV_DYN : 0u);
    if (use_cc) {
        for (int q = 0; q < 4; q++) { f.u.scan.call_prev_eb[q] = ctx.call_exp_bloom[q]; ctx.call_exp_bloom[q] = 0ULL; }
        pp_exp_bloom_set(ctx.call_exp_bloom, mid);
    }
    ctx.used_dynamic_builtin = false;
    ctx.min_hs_hit = 9999;
    f.i = j; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
    if (pp_iter_start_macro_body_ni(ctx, stk, sp, POP_OBJ_DONE, cur_line, mid,
                                    nullptr, nullptr, nullptr, 0, 0u, 0u, false,
                                    f.out, eff_hs, eff_hs_len, f.depth, 0u)) {
        sp++;
        pushed = true;
        return true;
    }
    out = f.out;
    bool call_dyn = ctx.used_dynamic_builtin;
    int  call_mhs = ctx.min_hs_hit;
    ctx.used_dynamic_builtin = ((f.u.scan.call_flags & CF_PREV_DYN) != 0) || call_dyn;
    ctx.min_hs_hit = (f.u.scan.call_prev_mhs < call_mhs) ? f.u.scan.call_prev_mhs : call_mhs;
    if (use_cc) { for (int q = 0; q < 4; q++) ctx.call_exp_bloom[q] |= f.u.scan.call_prev_eb[q]; }
    scr.restore(alias_hs_mark);
    out.putc(PP_SEP);
    i = j; return true;
}

// The text of a call goes on one line, and the line ends it had follow. A call inside an argument has
// them written by the outer one, because # would show them as a space.
__host__ __device__ __forceinline__ void pp_end_call_lines(PpIterFrame& p) {
    if (p.u.scan.call_arg_lines == 0) return;
    for (uint32_t q = p.u.scan.call_out_mark; q < p.out.len && q < p.out.cap; q++) if (p.out.buf[q] == '\n') p.out.buf[q] = ' ';
    if (p.pop_act == POP_ROOT) for (uint32_t nl = 0; nl < p.u.scan.call_arg_lines; nl++) p.out.putc('\n');
    if (p.sub_flags & PPF_SOURCE) p.cur_line += p.u.scan.call_arg_lines;
}

// Outlined cold helper: handle POP_OBJ_DONE / POP_FUNC_DONE / POP_TRAIL_DONE
__host__ __device__ __noinline__ void pp_iter_pop_call_ni(PpExpCtx& ctx, PpIterFrame* stk, int& sp, uint8_t pact) {
    PpScratch& scr = *ctx.scr;
    PpIterFrame& p = stk[sp];
    if (pact == POP_OBJ_DONE || pact == POP_FUNC_DONE) {
        bool is_func = (pact == POP_FUNC_DONE);
        bool call_dyn = ctx.used_dynamic_builtin;
        int  call_mhs = ctx.min_hs_hit;
        uint8_t cf = p.u.scan.call_flags;
        bool no_trail = (cf & CF_NO_TRAIL) != 0;
        bool use_cc   = (cf & CF_USE_CC) != 0;
        ctx.used_dynamic_builtin = ((cf & CF_PREV_DYN) != 0) || call_dyn;
        ctx.min_hs_hit = (p.u.scan.call_prev_mhs < call_mhs) ? p.u.scan.call_prev_mhs : call_mhs;
        if (!call_dyn && !p.out.overflow && p.out.len <= p.out.cap && no_trail && p.u.scan.call_arg_lines == 0) {
            uint32_t out_l = p.out.len - p.u.scan.call_body_s;
            uint32_t min_l = is_func ? 8u : 32u;
            if (out_l >= min_l && p.u.scan.call_eff_hs_len == p.hs_len) {
                p.u.scan.last_fmid   = p.u.scan.call_mid;
                p.u.scan.last_farg_s = is_func ? p.u.scan.call_raw_as : 0u;
                p.u.scan.last_farg_l = is_func ? p.u.scan.call_raw_al : UINT32_MAX;
                p.u.scan.last_fout_s = p.u.scan.call_body_s;
                p.u.scan.last_fout_l = out_l;
                p.u.scan.last_fline  = p.cur_line;
            }
            uint32_t cc_min = is_func ? ((cf & CF_TINY_CC) ? 5u : 32u) : 16u;
            if (use_cc && !ctx.bare_func && call_mhs >= p.u.scan.call_eff_hs_len && out_l >= cc_min) {
                pp_ccache_store(ctx.ccache, ctx.cc_text, ctx.root_out_buf,
                                p.u.scan.call_cc_slot, p.u.scan.call_cc_h1, p.u.scan.call_cc_h2,
                                ctx.call_exp_bloom, p.u.scan.call_def_id,
                                is_func ? p.u.scan.call_raw_al : UINT32_MAX,
                                p.out.buf, p.u.scan.call_body_s, out_l);
            }
        }
        if (use_cc) {
            for (int q = 0; q < 4; q++) ctx.call_exp_bloom[q] |= p.u.scan.call_prev_eb[q];
        }
        if (is_func) scr.restore(p.u.scan.call_arg_mark);
        if (!no_trail && p.out.len > p.u.scan.call_out_mark) {
            if (pp_iter_try_trail_hop_ni(ctx, stk, sp)) { sp++; return; }
        }
        scr.restore(p.u.scan.call_alias_mark);
        p.out.putc(PP_SEP);
        pp_end_call_lines(p);
    } else if (pact == POP_TRAIL_DONE) {
        scr.restore(p.u.scan.call_arg_mark);
        if (pp_iter_try_trail_hop_ni(ctx, stk, sp)) { sp++; return; }
        scr.restore(p.u.scan.call_alias_mark);
        p.out.putc(PP_SEP);
        pp_end_call_lines(p);
    }
}

// The line where the argument at `a` starts; `first` is the start of the call's first argument.
__host__ __device__ __forceinline__ uint32_t pp_line_of_arg(const PpIterFrame& f, const char* first, const char* a) {
    uint32_t line = f.cur_line;
    if (f.sub_flags & PPF_SOURCE) for (; first < a; first++) line += *first == '\n';
    return line;
}

// Is there the name of a function-like macro with a "(" behind it in a text that has been expanded? In EVAL(ADD ARGS)
// with ARGS (1, 2), the "(" only comes when ARGS is expanded, and ADD (1, 2) is a call when EVAL's result is scanned.
__host__ __device__ __noinline__ bool pp_has_call_ni(const PpExpCtx& ctx, const char* s, uint32_t len) {
    for (uint32_t i = 0; i < len;) {
        const unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\'') {
            for (i++; i < len && (unsigned char)s[i] != c; i++) if (s[i] == '\\') i++;
            i++;
            continue;
        }
        const bool name = is_ident_start_ch(c), painted = i > 0u && s[i - 1u] == PP_PAINT;
        if (!name && !is_digit_ch(c)) { i++; continue; }
        const uint32_t from = i;
        while (i < len && is_ident_cont_ch((unsigned char)s[i])) i++;
        if (!name || painted) continue;
        uint32_t k = i;
        while (k < len && is_space_ch((unsigned char)s[k])) k++;
        if (k >= len || s[k] != '(') continue;
        const uint64_t h = fnv1a_hash(s + from, i - from);
        if (!bloom_test(ctx.bloom, PP_BLOOM_MASK, h)) continue;
        const int32_t mid = pp_find_macro_epoch(*ctx.st, *ctx.sh, s + from, i - from, h, ctx.epoch);
        if (mid >= 0 && ctx.sh->defs[ctx.st->macros[mid].def_id].num_params >= 0) return true;
    }
    return false;
}
// Can the scan of a macro's result leave out this expanded argument?
__host__ __device__ __forceinline__ bool pp_is_done_span(const PpExpCtx& ctx, const char* s, uint32_t len) {
    return pp_is_clean_span(s, len) && !(ctx.bare_func && pp_has_call_ni(ctx, s, len));
}

// 100% Non-Recursive Explicit-Stack Iterative Macro Expander (L1-resident stack, ~0 hot spills!)
// IF_EXPR: for the line of a directive; ctx.for_if_expr tells #if from the others.
template <bool IF_EXPR = false>
__host__ __device__ __forceinline__ void pp_expand_iter(
    PpExpCtx& ctx, uint32_t line_no,
    const char* root_in, uint32_t root_in_len,
    PpOutBuf& root_out, PpIterFrame* stk)
{
    const PpTuState&   st    = *ctx.st;
    const PpVfsShared& sh    = *ctx.sh;
    const uint32_t*    bloom = ctx.bloom;
    PpScratch&         scr   = *ctx.scr;
    uint32_t           epoch = ctx.epoch;
    uint32_t           hmask = st.hash_cap - 1u;

    int sp = 0;
    const uint32_t scr_start = scr.pos, counter_start = ctx.counter_used;
    auto start = [&]() {
        sp = 0;
        PpIterFrame& f0 = stk[0];
        f0.kind = ITF_SCAN; f0.pop_act = POP_ROOT; f0.depth = 0; f0.sub_flags = PPF_SOURCE;
        f0.cur_line = line_no; f0.scr_mark = 0; f0.i = 0; f0.in_len = root_in_len;
        f0.in = root_in; f0.out = root_out; f0.hs = nullptr; f0.hs_len = 0;
        f0.u.scan.skips = nullptr; f0.u.scan.num_skips = 0; f0.u.scan.sk_idx = 0; f0.u.scan.next_sk_s = UINT32_MAX;
        f0.u.scan.last_fmid = -1; f0.u.scan.last_fout_l = 0;
    };
    start();

    while (sp >= 0) {
        if (ctx.redo) {
            ctx.redo = ctx.shortcuts = false;
            ctx.counter_used = counter_start;
            ctx.min_hs_hit = 9999;
            for (int q = 0; q < 4; q++) ctx.call_exp_bloom[q] = 0ULL;
            if (ctx.ccache) { ctx.ccache->seq++; ctx.ccache->text_pos = 0u; } // it can refer to the output
            scr.pos = scr_start;
            start();
        }
        if (ctx.too_big || ctx.err || (IF_EXPR && ctx.hit_mut)) return; // the result is of no use
        PpIterFrame& f = stk[sp];
        // Going on would take forever: an argument that didn't fit is not remembered, but expanded again wherever it is used.
        if (f.out.overflow) { ctx.too_big = true; return; }

        if (f.kind == ITF_SCAN) {
            PpOutBuf out = f.out;
            uint32_t cur_line = f.cur_line;
            const uint32_t in_src = f.sub_flags & PPF_SOURCE ? 1u : 0u;
            const char* __restrict__ in = f.in;
            uint32_t in_len = f.in_len;
            uint32_t i = f.i;
            uint32_t next_sk_s = f.u.scan.next_sk_s;
            bool pushed = false;

            while (i < in_len) {
                if (i >= next_sk_s) {
                    if (i == next_sk_s) {
                        uint32_t se = f.u.scan.skips[f.u.scan.sk_idx].e;
                        if (se > in_len) se = in_len;
                        pp_out_puts_fast(out, in + i, se - i);
                        i = se;
                        f.u.scan.sk_idx++;
                        next_sk_s = (f.u.scan.sk_idx < f.u.scan.num_skips) ? f.u.scan.skips[f.u.scan.sk_idx].s : UINT32_MAX;
                        continue;
                    }
                    while (f.u.scan.sk_idx < f.u.scan.num_skips && f.u.scan.skips[f.u.scan.sk_idx].s < i) f.u.scan.sk_idx++;
                    next_sk_s = (f.u.scan.sk_idx < f.u.scan.num_skips) ? f.u.scan.skips[f.u.scan.sk_idx].s : UINT32_MAX;
                }

                unsigned char c = (unsigned char)__ldg(in + i);
                uint8_t cc = PP_CC[c];
                if (cc == 0) {
                    uint32_t lim0 = (next_sk_s < in_len) ? next_sk_s : in_len;
                    char* __restrict__ ob = out.buf;
                    uint32_t oc = out.cap;
                    uint32_t ol = out.len;
                    if (ol + (lim0 - i) <= oc) {
                        ob[ol++] = (char)c;
                        i++;
                        while (i + 1u < lim0) {
                            unsigned char ch0 = (unsigned char)__ldg(in + i);
                            unsigned char ch1 = (unsigned char)__ldg(in + i + 1u);
                            if (PP_CC[ch0] != 0) break;
                            ob[ol++] = (char)ch0; i++;
                            if (PP_CC[ch1] != 0) break;
                            ob[ol++] = (char)ch1; i++;
                        }
                        if (i < lim0) {
                            unsigned char ch = (unsigned char)__ldg(in + i);
                            if (PP_CC[ch] == 0) { ob[ol++] = (char)ch; i++; }
                        }
                    } else {
                        if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                        ol++; i++;
                        while (i < lim0) {
                            unsigned char ch = (unsigned char)__ldg(in + i);
                            if (PP_CC[ch] != 0) break;
                            if (ol < oc) ob[ol] = (char)ch; else out.overflow = true;
                            ol++; i++;
                        }
                    }
                    out.len = ol;
                    continue;
                }
                if (cc == 1) {
                    uint64_t ih = 14695981039346656037ULL;
                    ih ^= c; ih *= 1099511628211ULL;
                    char* __restrict__ ob = out.buf;
                    uint32_t oc = out.cap;
                    uint32_t ol = out.len;
                    uint32_t j = i + 1;
                    if (ol + 64u <= oc) {
                        ob[ol++] = (char)c;
                        while (j < in_len) {
                            unsigned char ch = (unsigned char)__ldg(in + j);
                            if ((uint32_t)(PP_CC[ch] - 1u) >= 2u) break;
                            ih ^= ch; ih *= 1099511628211ULL;
                            if (ol < oc) ob[ol] = (char)ch;
                            ol++; j++;
                        }
                    } else {
                        if (ol < oc) ob[ol] = (char)c;
                        ol++;
                        while (j < in_len) {
                            unsigned char ch = (unsigned char)__ldg(in + j);
                            if ((uint32_t)(PP_CC[ch] - 1u) >= 2u) break;
                            ih ^= ch; ih *= 1099511628211ULL;
                            if (ol < oc) ob[ol] = (char)ch;
                            ol++; j++;
                        }
                    }
                    uint32_t ilen = j - i;
                    const char* id = in + i;

                    if constexpr (IF_EXPR) {
                        if (ctx.mut_bloom && bloom_test_ldg(ctx.mut_bloom, PP_GBLOOM_MASK, ih)) { ctx.hit_mut = true; return; }
                        if (ctx.for_if_expr && c == 'd' && ilen == 7u && dev_streq_cstr(id, 7u, "defined")) {
                            pp_emit_defined_ni(ctx, in, in_len, j, cur_line, out);
                            i = j; continue;
                        }
                    }
                    if (c == '_') {
                        const uint8_t bi = pp_builtin_id(id, ilen);
                        if (bi != PPB_NONE && pp_emit_builtin_ni(ctx, bi, cur_line, in, in_len, i, j, ih, out)) { i = j; continue; }
                    }

                    bool in_gb = (!ctx.gbloom || bloom_test_ldg(ctx.gbloom, PP_GBLOOM_MASK, ih));
                    int32_t mid = -1;
                    if (in_gb && bloom_test_ldg(bloom, PP_BLOOM_MASK, ih)) {
                        // Inline 1-hop head check (eliminates ABI call + register spills on 95%+ of macro hits & Bloom FPs!)
                        uint16_t cur = __ldg(st.hash_head + (uint32_t)(ih & hmask));
                        if (cur != PP_HASH_EMPTY) {
                            uint4 raw = __ldg((const uint4*)(st.macros + cur));
                            uint16_t tag = (uint16_t)(ih >> 32);
                            if ((uint16_t)(raw.w >> 16) == tag && raw.y <= epoch && epoch < raw.z) {
                                const VfsMacroDef& hd = sh.defs[raw.x];
                                if (hd.name_hash == ih && hd.name_len == ilen && pp_streq_fast(sh.text + hd.name_off, id, ilen)) {
                                    mid = (int32_t)cur;
                                } else if ((uint16_t)(raw.w & 0xFFFFu) != PP_HASH_EMPTY) {
                                    mid = pp_find_macro_epoch(st, sh, id, ilen, ih, epoch);
                                }
                            } else if ((uint16_t)(raw.w & 0xFFFFu) != PP_HASH_EMPTY) {
                                mid = pp_find_macro_epoch(st, sh, id, ilen, ih, epoch);
                            }
                        }
                    }
                    if (mid < 0 && ctx.counter_marks && ctx.counter_used && pp_mark_matters(id, ilen, sh.digit_names)) ctx.number_matters = true;
                    if (ctx.deps) {
                        if (mid >= 0) ctx.deps->record(ih, st.macros[mid].def_id);
                        else if (ctx.gbloom && in_gb) ctx.deps->record(ih, UINT32_MAX);
                    }
                    if (mid >= 0) {
                        int hidx = hideset_index(f.hs, f.hs_len, mid);
                        if (hidx >= 0) {
                            if (hidx < ctx.min_hs_hit) ctx.min_hs_hit = hidx;
                            // The name is already in place; move it up to make room.
                            for (uint32_t q = ol; q > out.len; q--) if (q < oc) ob[q] = ob[q - 1];
                            if (out.len < oc) ob[out.len] = PP_PAINT;
                            ol++;
                        } else {
                            if (ctx.ccache) pp_exp_bloom_set(ctx.call_exp_bloom, mid);
                            const VfsMacroDef& m0 = sh.defs[st.macros[mid].def_id];
                            if (m0.num_params < 0 && (m0.flags & (VMD_EMPTY | VMD_SIMPLE_LIT))) {
                                out.putc(PP_SEP);
                                if (m0.flags & VMD_SIMPLE_LIT) {
                                    pp_out_puts_fast(out, sh.text + m0.body_off, m0.body_len);
                                    out.putc(PP_SEP);
                                }
                                i = j; continue;
                            }
                            if (m0.num_params < 0) {
                                if (pp_iter_dispatch_obj_ni(ctx, stk, sp, out, cur_line, i, j, next_sk_s, mid, pushed)) {
                                    if (pushed) break;
                                    if (ctx.too_big) return; // i is still in front of the call
                                    continue;
                                }
                            } else {
                                if (pp_iter_dispatch_func_ni(ctx, stk, sp, out, cur_line, i, j, next_sk_s, mid, f.hs, f.hs_len, scr.mark(), pushed)) {
                                    if (pushed) break;
                                    if (ctx.too_big) return; // i is still in front of the call
                                    continue;
                                }
                            }
                        }
                    }
                    if (ol > oc) out.overflow = true;
                    out.len = ol;
                    i = j; continue;
                }
                if (cc == 2) {
                    char* ob = out.buf;
                    uint32_t oc = out.cap;
                    uint32_t ol = out.len;
                    if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                    ol++;
                    uint32_t j = i + 1;
                    bool hex = (c == '0' && j < in_len && (in[j] == 'x' || in[j] == 'X'));
                    while (j < in_len) {
                        unsigned char nc = (unsigned char)in[j];
                        if (is_ident_cont_ch(nc) || nc == '.') {
                            if (ol < oc) ob[ol] = (char)nc; else out.overflow = true;
                            ol++; j++;
                            if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                                if (j < in_len && (in[j] == '+' || in[j] == '-')) {
                                    if (ol < oc) ob[ol] = in[j]; else out.overflow = true;
                                    ol++; j++;
                                }
                            }
                        } else break;
                    }
                    out.len = ol;
                    i = j; continue;
                }
                if (c == '\n') { cur_line += in_src; out.putc('\n'); i++; continue; }
                if (c == PP_PAINT) {
                    const uint32_t s = i++;
                    while (i < in_len && is_ident_cont_ch((unsigned char)in[i])) i++;
                    pp_out_puts_fast(out, in + s, i - s);
                    continue;
                }
                if (c == '\0') { i++; continue; }
                if (c == '\\' && i + 1 < in_len && in[i + 1] == '\n') { cur_line += in_src; i += 2; continue; }
                if (c == '/' && i + 1 < in_len && in[i + 1] == '/') {
                    i += 2; while (i < in_len && in[i] != '\n') i++;
                    out.putc(' '); continue;
                }
                if (c == '/' && i + 1 < in_len && in[i + 1] == '*') {
                    pp_skip_block_comment_ni(in, in_len, i, cur_line, out);
                    continue;
                }
                if (c == '"' || c == '\'') {
                    char q = (char)c;
                    out.putc(q); i++;
                    while (i < in_len && in[i] != q && in[i] != '\n') { // the lexer reports one that is not closed
                        if (in[i] == '\\' && i + 1 < in_len) {
                            if (in[i + 1] == '\n') { cur_line += in_src; i += 2; continue; }
                            out.putc(in[i++]); out.putc(in[i++]);
                        } else out.putc(in[i++]);
                    }
                    if (i < in_len && in[i] == q) out.putc(in[i++]);
                    continue;
                }
                out.putc((char)c);
                i++;
            }
            if (pushed) continue;
            ctx.work += in_len;
            f.i = i; f.out = out; f.cur_line = cur_line; f.u.scan.next_sk_s = next_sk_s;
            if (f.sub_flags & 4u) scr.restore(f.scr_mark);

        } else if (f.kind == ITF_NRSEG) {
            PpOutBuf out = f.out;
            const char* __restrict__ body = f.in;
            const VfsNrSeg* segs = sh.nr_segs + f.u.nrseg.nr_seg_off;
            uint32_t nseg = f.in_len;
            uint32_t s = f.i;
            bool pushed = false;
            while (s < nseg) {
                VfsNrSeg sg = segs[s++];
                if (sg.lit_len) { if (s > 1u) pp_keep_apart(out, body[sg.lit_off]); pp_out_puts_fast(out, body + sg.lit_off, sg.lit_len); }
                int pidx = sg.param_idx;
                if (pidx >= 0 && pidx < f.u.nrseg.nargs) {
                    if (f.u.nrseg.p_st[pidx] == 1) {
                        if (f.u.nrseg.p_len[pidx]) { pp_keep_apart(out, f.u.nrseg.arg_buf[f.u.nrseg.p_off[pidx]]); pp_out_puts_fast(out, f.u.nrseg.arg_buf + f.u.nrseg.p_off[pidx], f.u.nrseg.p_len[pidx]); }
                    } else if (f.u.nrseg.p_st[pidx] == 2) {
                        pp_keep_apart_unknown(out);
                        pp_out_puts_fast(out, out.buf + f.u.nrseg.p_off[pidx], f.u.nrseg.p_len[pidx]);
                    } else {
                        uint32_t aoff = f.u.nrseg.arg_off[pidx];
                        uint32_t al   = f.u.nrseg.arg_len[pidx];
                        const char* a = f.u.nrseg.arg_buf + aoff;
                        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; aoff++; al--; }
                        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                        if (al == 0) {
                            f.u.nrseg.p_off[pidx] = aoff; f.u.nrseg.p_len[pidx] = 0; f.u.nrseg.p_st[pidx] = 1;
                        } else if (!(IF_EXPR && ctx.mut_bloom) && !pp_slice_needs_expand_fast(a, al, st, bloom, ctx.gbloom, ctx.deps, hmask)) {
                            pp_keep_apart(out, *a);
                            pp_out_puts_fast(out, a, al);
                            f.u.nrseg.p_off[pidx] = aoff; f.u.nrseg.p_len[pidx] = al; f.u.nrseg.p_st[pidx] = 1;
                        } else if (sp + 1 >= ctx.stk_max) {
                            ctx.too_big = true;
                        } else {
                            pp_keep_apart_unknown(out);
                            f.i = s; f.out = out;
                            f.u.nrseg.cur_pidx = (uint8_t)pidx;
                            f.u.nrseg.arg_s0   = out.len;
                            PpIterFrame& cf = stk[sp + 1];
                            cf.kind = ITF_SCAN; cf.pop_act = POP_NRSEG_ARG; cf.depth = f.depth + 1u; cf.sub_flags = f.sub_flags & PPF_SOURCE;
                            cf.cur_line = pp_line_of_arg(f, f.u.nrseg.arg_buf + f.u.nrseg.arg_off[0], a); cf.scr_mark = 0; cf.i = 0; cf.in_len = al;
                            cf.in = a; cf.out = out; cf.hs = f.hs; cf.hs_len = f.hs_len;
                            cf.u.scan.skips = nullptr; cf.u.scan.num_skips = 0; cf.u.scan.sk_idx = 0; cf.u.scan.next_sk_s = UINT32_MAX;
                            cf.u.scan.last_fmid = -1; cf.u.scan.last_fout_l = 0;
                            sp++; pushed = true; break;
                        }
                    }
                }
            }
            if (pushed) continue;
            f.i = s; f.out = out;
            if (const uint32_t from = stk[sp - 1].u.scan.call_body_s; ctx.bare_func && !out.overflow && from < out.len && pp_has_call_ni(ctx, out.buf + from, out.len - from)) { ctx.redo = true; continue; }

        } else {
            PpOutBuf out = f.out;
            const VfsMacroDef& m = sh.defs[f.u.subst.def_id];
            const char* __restrict__ body = f.in;
            uint32_t blen = f.vaopt_end ? f.vaopt_end : f.in_len; // the end of __VA_OPT__(...) if it is in one
            uint32_t i = f.i;
            bool has_hash = (f.sub_flags & 1u) != 0u;
            bool prev_was_paste = (f.sub_flags & 2u) != 0u;
            uint64_t p_fchar_mask = f.u.subst.p_fchar_mask;
            bool pushed = false;
            bool lhs_empty = false;           // the operand in front of a ## has no tokens
            uint32_t paste_at = 0u;           // where ## has joined two tokens, to check them
            if (i > 0u && i < blen && !prev_was_paste && body[i] != '#') pp_keep_apart(out, body[i]); // behind an argument that was expanded

            while (true) {
                if (paste_at && out.len > paste_at) {
                    if (out.len <= out.cap && !ctx.sh->assembler && !pp_paste_ok_ni(out.buf, paste_at, out.len)) { ctx.fail(PPE_PASTE, f.cur_line, f.u.subst.def_id); return; }
                    paste_at = 0u;
                }
                if (i >= blen) {
                    if (!f.vaopt_end) break;
                    i = f.vaopt_end + 1u;
                    f.vaopt_end = 0;
                    blen = f.in_len;
                    continue;
                }
                unsigned char c = (unsigned char)__ldg(body + i);
                if (!has_hash) {
                    if (PP_CC[c] == 0) {
                        char* __restrict__ ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                        if (ol + (blen - i) <= oc) {
                            ob[ol++] = (char)c; i++;
                            while (i + 1u < blen) {
                                unsigned char ch0 = (unsigned char)__ldg(body + i);
                                unsigned char ch1 = (unsigned char)__ldg(body + i + 1u);
                                if (PP_CC[ch0] != 0) break;
                                ob[ol++] = (char)ch0; i++;
                                if (PP_CC[ch1] != 0) break;
                                ob[ol++] = (char)ch1; i++;
                            }
                            if (i < blen) {
                                unsigned char ch = (unsigned char)__ldg(body + i);
                                if (PP_CC[ch] == 0) { ob[ol++] = (char)ch; i++; }
                            }
                        } else {
                            if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                            ol++; i++;
                            while (i < blen) {
                                unsigned char ch = (unsigned char)__ldg(body + i);
                                if (PP_CC[ch] != 0) break;
                                if (ol < oc) ob[ol] = (char)ch; else out.overflow = true;
                                ol++; i++;
                            }
                        }
                        out.len = ol;
                        continue;
                    }
                } else {
                    if (PP_CC_SUB[c] == 0) {
                        prev_was_paste = false;
                        lhs_empty = false;
                        char* __restrict__ ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                        if (ol + (blen - i) <= oc) {
                            ob[ol++] = (char)c; i++;
                            while (i + 1u < blen) {
                                unsigned char ch0 = (unsigned char)__ldg(body + i);
                                unsigned char ch1 = (unsigned char)__ldg(body + i + 1u);
                                if (PP_CC_SUB[ch0] != 0) break;
                                ob[ol++] = (char)ch0; i++;
                                if (PP_CC_SUB[ch1] != 0) break;
                                ob[ol++] = (char)ch1; i++;
                            }
                            if (i < blen) {
                                unsigned char ch = (unsigned char)__ldg(body + i);
                                if (PP_CC_SUB[ch] == 0) { ob[ol++] = (char)ch; i++; }
                            }
                        } else {
                            if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                            ol++; i++;
                            while (i < blen) {
                                unsigned char ch = (unsigned char)__ldg(body + i);
                                if (PP_CC_SUB[ch] != 0) break;
                                if (ol < oc) ob[ol] = (char)ch; else out.overflow = true;
                                ol++; i++;
                            }
                        }
                        out.len = ol;
                        continue;
                    }
                }
                if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                    uint32_t q = i + 1;
                    while (q < blen && is_space_ch((unsigned char)body[q])) q++;
                    bool np = has_hash && (q + 1 < blen && body[q] == '#' && body[q + 1] == '#');
                    if (!prev_was_paste && !np) out.putc(' ');
                    i = q;
                    continue;
                }
                if (c == '"' || c == '\'') {
                    prev_was_paste = false;
                    lhs_empty = false;
                    char q = (char)c;
                    char* ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                    if (ol < oc) ob[ol] = q; else out.overflow = true;
                    ol++; i++;
                    while (i < blen && body[i] != q) {
                        if (body[i] == '\\' && i + 1 < blen) {
                            if (ol < oc) ob[ol] = body[i]; else out.overflow = true;
                            ol++; i++;
                            if (ol < oc) ob[ol] = body[i]; else out.overflow = true;
                            ol++; i++;
                        } else {
                            if (ol < oc) ob[ol] = body[i]; else out.overflow = true;
                            ol++; i++;
                        }
                    }
                    if (i < blen) {
                        if (ol < oc) ob[ol] = body[i]; else out.overflow = true;
                        ol++; i++;
                    }
                    out.len = ol;
                    continue;
                }
                if (c == '#') {
                    f.out = out;
                    pp_iter_subst_hash_ni(ctx, m, sh, body, blen, i, f, prev_was_paste, lhs_empty, paste_at);
                    out = f.out;
                    continue;
                }
                if (c == '_' && has_hash && m.is_variadic && !f.vaopt_end && i + 10u < blen && dev_streq_cstr(body + i, 10u, "__VA_OPT__") &&
                    !is_ident_cont_ch((unsigned char)body[i + 10u])) {
                    // __VA_OPT__(text): the text if the variable arguments have a token once expanded, else nothing.
                    uint32_t open = i + 10u;
                    while (open < blen && is_space_ch((unsigned char)body[open])) open++;
                    int pd = 0;
                    uint32_t end = open;
                    for (; end < blen; end++) {
                        const char ch = body[end];
                        if (ch == '"' || ch == '\'') { for (end++; end < blen && body[end] != ch; end++) if (body[end] == '\\') end++; continue; }
                        if (ch == '(') pd++;
                        else if (ch == ')' && --pd == 0) break;
                    }
                    if (open >= blen || body[open] != '(' || end >= blen || end > 0xFFFFu) { ctx.fail(PPE_DEFINE, f.cur_line, f.u.subst.def_id); return; }
                    if (!(f.sub_flags & 48u)) {
                        const int va = m.num_params;
                        const char* a = va < f.u.subst.nargs ? f.u.subst.arg_buf + f.u.subst.arg_off[va] : nullptr;
                        uint32_t al = a ? f.u.subst.arg_len[va] : 0u;
                        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                        if (al == 0) f.sub_flags |= 32u;
                        else if (!(IF_EXPR && ctx.mut_bloom) && !pp_slice_needs_expand_fast(a, al, st, bloom, ctx.gbloom, ctx.deps, hmask)) f.sub_flags |= 16u;
                        else {
                            if (sp + 1 >= ctx.stk_max) { ctx.too_big = true; return; }
                            f.sub_flags = (f.sub_flags & ~2u) | (prev_was_paste ? 2u : 0u);
                            f.u.subst.arg_s0 = out.len;
                            f.u.subst.post_j = ctx.counter_used;
                            f.i = i; f.out = out;
                            PpIterFrame& cf = stk[sp + 1];
                            cf.kind = ITF_SCAN; cf.pop_act = POP_VAOPT; cf.depth = f.depth + 1u; cf.sub_flags = 0;
                            cf.cur_line = f.cur_line; cf.scr_mark = 0; cf.i = 0; cf.in_len = al;
                            cf.in = a; cf.out = out; cf.hs = f.hs; cf.hs_len = f.hs_len;
                            cf.u.scan.skips = nullptr; cf.u.scan.num_skips = 0; cf.u.scan.sk_idx = 0; cf.u.scan.next_sk_s = UINT32_MAX;
                            cf.u.scan.last_fmid = -1; cf.u.scan.last_fout_l = 0;
                            sp++; pushed = true; break;
                        }
                    }
                    if (f.sub_flags & 32u) { i = end + 1u; lhs_empty = !prev_was_paste || lhs_empty; prev_was_paste = false; paste_at = 0u; }
                    else { i = open + 1u; f.vaopt_end = (uint16_t)end; blen = end; }
                    continue;
                }
                if (PP_CC[c] == 1) {
                    int pidx = -1;
                    char* __restrict__ ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                    if (ol < oc) ob[ol] = (char)c;
                    ol++;
                    uint32_t j = i + 1;
                    if (p_fchar_mask & (1ULL << (c & 63u))) {
                        uint64_t ih = 14695981039346656037ULL;
                        ih ^= c; ih *= 1099511628211ULL;
                        while (j < blen) {
                            unsigned char ch = (unsigned char)__ldg(body + j);
                            if ((uint32_t)(PP_CC[ch] - 1u) >= 2u) break;
                            ih ^= ch; ih *= 1099511628211ULL;
                            if (ol < oc) ob[ol] = (char)ch;
                            ol++; j++;
                        }
                        pidx = pp_find_param_idx(m, sh, body + i, j - i, ih);
                    } else {
                        while (j < blen) {
                            unsigned char ch = (unsigned char)__ldg(body + j);
                            if ((uint32_t)(PP_CC[ch] - 1u) >= 2u) break;
                            if (ol < oc) ob[ol] = (char)ch;
                            ol++; j++;
                        }
                    }
                    bool np = false;
                    if (has_hash) {
                        uint32_t q = j;
                        while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                        np = (q + 1 < blen && body[q] == '#' && body[q + 1] == '#');
                    }
                    const bool after_paste = prev_was_paste;
                    const bool paste_adj = after_paste || np;
                    prev_was_paste = false;
                    if (pidx >= 0) {
                        if (pidx >= f.u.subst.nargs) {
                            if (!after_paste) lhs_empty = true;
                            paste_at = 0u;
                        } else {
                            if (!after_paste) pp_keep_apart_unknown(out);
                            if (paste_adj) {
                                const char* a = f.u.subst.arg_buf + f.u.subst.arg_off[pidx];
                                uint32_t al = f.u.subst.arg_len[pidx];
                                while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                                while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                                if (after_paste && al > 0 && *a == PP_PAINT) { a++; al--; }
                                pp_out_puts_fast(out, a, al);
                                if (al > 0) lhs_empty = false;
                                else { if (!after_paste) lhs_empty = true; paste_at = 0u; }
                            } else if (pidx >= 6 && f.u.subst.memo_ext && f.u.subst.memo_ext[(pidx - 6) * 2] != UINT32_MAX) {
                                pp_out_puts_fast(out, out.buf + f.u.subst.memo_ext[(pidx - 6) * 2], f.u.subst.memo_ext[(pidx - 6) * 2 + 1]);
                            } else if (pidx < 6 && f.u.subst.arg_memo_st[pidx]) {
                                uint32_t ms = out.len;
                                pp_out_puts_fast(out, out.buf + f.u.subst.arg_memo_off[pidx], f.u.subst.arg_memo_len[pidx]);
                                if (f.u.subst.arg_memo_st[pidx] == 2 && !out.overflow && out.len <= out.cap && f.u.subst.n_skips < 16) {
                                    uint32_t q = j;
                                    while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                                    if (q >= blen || body[q] != '(') {
                                        if (!f.u.subst.skips) {
                                            uint32_t scap = 0;
                                            f.u.subst.skips = (PpSpanSkip*)scr.alloc(16u * sizeof(PpSpanSkip), scap);
                                            if (scap < 16u * sizeof(PpSpanSkip)) f.u.subst.skips = nullptr;
                                        }
                                        if (f.u.subst.skips) f.u.subst.skips[f.u.subst.n_skips++] = {ms, out.len};
                                    }
                                }
                            } else {
                                const char* a = f.u.subst.arg_buf + f.u.subst.arg_off[pidx];
                                uint32_t al = f.u.subst.arg_len[pidx];
                                while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                                while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                                uint32_t s0 = out.len;
                                bool was_pre = (pidx < 32 && (f.u.subst.pre_exp_mask & (1u << pidx)) != 0u);
                                if (al == 0 || was_pre || (!(IF_EXPR && ctx.mut_bloom) && !pp_slice_needs_expand_fast(a, al, st, bloom, ctx.gbloom, ctx.deps, hmask))) {
                                    if (al > 0) pp_out_puts_fast(out, a, al);
                                    if (pidx < 6 && !out.overflow && out.len <= out.cap) {
                                        uint32_t alen = out.len - s0;
                                        uint8_t mst = 1;
                                        if (alen >= 32u && (was_pre || pp_is_done_span(ctx, out.buf + s0, alen))) {
                                            mst = 2;
                                            uint32_t q = j;
                                            while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                                            if ((q >= blen || body[q] != '(') && f.u.subst.n_skips < 16) {
                                                if (!f.u.subst.skips) {
                                                    uint32_t scap = 0;
                                                    f.u.subst.skips = (PpSpanSkip*)scr.alloc(16u * sizeof(PpSpanSkip), scap);
                                                    if (scap < 16u * sizeof(PpSpanSkip)) f.u.subst.skips = nullptr;
                                                }
                                                if (f.u.subst.skips) f.u.subst.skips[f.u.subst.n_skips++] = {s0, out.len};
                                            }
                                        }
                                        f.u.subst.arg_memo_off[pidx] = s0;
                                        f.u.subst.arg_memo_len[pidx] = alen;
                                        f.u.subst.arg_memo_st[pidx]  = mst;
                                    }
                                } else if (sp + 1 >= ctx.stk_max) {
                                    ctx.too_big = true;
                                    return;
                                } else {
                                    f.sub_flags = (f.sub_flags & ~2u);
                                    f.u.subst.cur_pidx = (int16_t)pidx;
                                    f.u.subst.arg_s0   = s0;
                                    f.u.subst.post_j   = j;
                                    f.i = j; f.out = out;
                                    PpIterFrame& cf = stk[sp + 1];
                                    cf.kind = ITF_SCAN; cf.pop_act = POP_SUBST_ARG; cf.depth = f.depth + 1u; cf.sub_flags = f.sub_flags & PPF_SOURCE;
                                    cf.cur_line = pp_line_of_arg(f, f.u.subst.arg_buf + f.u.subst.arg_off[0], a); cf.scr_mark = 0; cf.i = 0; cf.in_len = al;
                                    cf.in = a; cf.out = out; cf.hs = f.hs; cf.hs_len = f.hs_len;
                                    cf.u.scan.skips = nullptr; cf.u.scan.num_skips = 0; cf.u.scan.sk_idx = 0; cf.u.scan.next_sk_s = UINT32_MAX;
                                    cf.u.scan.last_fmid = -1; cf.u.scan.last_fout_l = 0;
                                    sp++; pushed = true; break;
                                }
                            }
                        }
                        if (!np && j < blen) pp_keep_apart(out, body[j]);
                    } else {
                        if (ol > oc) out.overflow = true;
                        out.len = ol;
                        lhs_empty = false;
                    }
                    i = j; continue;
                }
                if (is_digit_ch(c)) {
                    prev_was_paste = false;
                    lhs_empty = false;
                    char* ob = out.buf; uint32_t oc = out.cap; uint32_t ol = out.len;
                    if (ol < oc) ob[ol] = (char)c; else out.overflow = true;
                    ol++;
                    uint32_t j = i + 1;
                    while (j < blen && (is_ident_cont_ch((unsigned char)body[j]) || body[j] == '.')) {
                        if (ol < oc) ob[ol] = body[j]; else out.overflow = true;
                        ol++; j++;
                    }
                    out.len = ol;
                    i = j; continue;
                }
                prev_was_paste = false;
                out.putc((char)c);
                i++;
            }
            if (pushed) continue;
            f.out = out;
            ctx.work += out.len;
            if (out.overflow || out.len > out.cap || ctx.work > ctx.max_work) { ctx.too_big = true; return; }

            char* sub_buf = out.buf;
            uint32_t sub_actual = out.len;
            PpSpanSkip* skips = f.u.subst.skips;
            int n_skips = (int)f.u.subst.n_skips;
            int32_t smid = f.u.subst.mid;
            uint32_t smark = f.scr_mark;
            if (!skips) scr.pos = smark + ((sub_actual + 7u) & ~7u);

            if (sub_actual <= 64u && !(IF_EXPR && ctx.mut_bloom) && !pp_slice_needs_expand_fast(sub_buf, sub_actual, st, bloom, ctx.gbloom, ctx.deps, hmask)) {
                PpOutBuf& pout = stk[sp - 1].out;
                pp_out_puts_fast(pout, sub_buf, sub_actual);
                f.out = pout;
                scr.restore(smark);
            } else {
                int rescan_hs_len = f.hs_len;
                int32_t* rescan_hs = pp_copy_hideset(ctx, f.hs, f.hs_len, 1);
                if (!rescan_hs) return;
                rescan_hs[rescan_hs_len++] = smid;
                f.kind      = ITF_SCAN;
                f.depth     = f.depth + 1u;
                f.sub_flags = 4u;
                f.scr_mark  = smark;
                f.i         = 0u;
                f.in_len    = sub_actual;
                f.in        = sub_buf;
                f.out       = stk[sp - 1].out;
                f.hs        = rescan_hs;
                f.hs_len    = (int16_t)rescan_hs_len;
                f.u.scan.skips     = skips;
                f.u.scan.num_skips = (uint8_t)n_skips;
                f.u.scan.sk_idx    = 0;
                f.u.scan.next_sk_s = (skips && n_skips > 0) ? skips[0].s : UINT32_MAX;
                f.u.scan.last_fmid = -1;
                f.u.scan.last_fout_l = 0;
                continue;
            }
        }

        // ===== POP HANDLER =====
        uint8_t pact = f.pop_act;
        if (pact == POP_ROOT) {
            root_out = f.out;
            break;
        }
        PpOutBuf child_out = f.out;
        sp--;
        PpIterFrame& p = stk[sp];
        p.out = child_out;

        if (pact == POP_SUBST_ARG) {
            int pidx = (int)p.u.subst.cur_pidx;
            if (pidx >= 6 && !p.out.overflow && p.out.len <= p.out.cap) {
                // Used again, it must not be expanded again: __COUNTER__ would go on.
                if (!p.u.subst.memo_ext) {
                    uint32_t mcap = 0;
                    const uint32_t bytes = (uint32_t)(p.u.subst.nargs - 6) * 8u;
                    uint32_t* memo = (uint32_t*)scr.alloc(bytes, mcap);
                    if (mcap >= bytes) { for (uint32_t q = 0; q < bytes / 4u; q++) memo[q] = UINT32_MAX; p.u.subst.memo_ext = memo; }
                }
                if (uint32_t* memo = p.u.subst.memo_ext) { memo[(pidx - 6) * 2] = p.u.subst.arg_s0; memo[(pidx - 6) * 2 + 1] = p.out.len - p.u.subst.arg_s0; }
            }
            if (pidx < 6 && !p.out.overflow && p.out.len <= p.out.cap) {
                uint32_t s0   = p.u.subst.arg_s0;
                uint32_t alen = p.out.len - s0;
                uint8_t  mst  = 1;
                if (alen >= 32u && pp_is_done_span(ctx, p.out.buf + s0, alen)) {
                    mst = 2;
                    uint32_t q = p.u.subst.post_j;
                    while (q < p.in_len && (p.in[q] == ' ' || p.in[q] == '\t')) q++;
                    if ((q >= p.in_len || p.in[q] != '(') && p.u.subst.n_skips < 16) {
                        if (!p.u.subst.skips) {
                            uint32_t scap = 0;
                            p.u.subst.skips = (PpSpanSkip*)scr.alloc(16u * sizeof(PpSpanSkip), scap);
                            if (scap < 16u * sizeof(PpSpanSkip)) p.u.subst.skips = nullptr;
                        }
                        if (p.u.subst.skips) p.u.subst.skips[p.u.subst.n_skips++] = {s0, p.out.len};
                    }
                }
                p.u.subst.arg_memo_off[pidx] = s0;
                p.u.subst.arg_memo_len[pidx] = alen;
                p.u.subst.arg_memo_st[pidx]  = mst;
            }
        } else if (pact == POP_VAOPT) {
            bool any = false;
            for (uint32_t q = p.u.subst.arg_s0; q < p.out.len && !any; q++) any = q >= p.out.cap || !is_space_ch((unsigned char)p.out.buf[q]);
            p.sub_flags |= any ? 16u : 32u;
            p.out.len = p.u.subst.arg_s0;
            p.out.overflow = false;
            ctx.counter_used = p.u.subst.post_j; // the argument is expanded again where it is used
        } else if (pact == POP_NRSEG_ARG) {
            if (ctx.bare_func) {
                const VfsMacroDef& nm = sh.defs[p.u.nrseg.def_id];
                pp_paint_name(p.out, p.u.nrseg.arg_s0, sh.text + nm.name_off, nm.name_len);
            }
            int pidx = (int)p.u.nrseg.cur_pidx;
            if (!p.out.overflow && p.out.len <= p.out.cap) {
                p.u.nrseg.p_off[pidx] = p.u.nrseg.arg_s0;
                p.u.nrseg.p_len[pidx] = p.out.len - p.u.nrseg.arg_s0;
                p.u.nrseg.p_st[pidx]  = 2;
            }
        } else if (pact == POP_PAREN_DONE) {
            if (ctx.bare_func) {
                const uint32_t outer = st.macros[p.u.scan.call_mid].def_id, inner = p.u.scan.call_def_id;
                pp_paint_name(p.out, p.u.scan.call_body_s, sh.text + sh.defs[outer].name_off, sh.defs[outer].name_len);
                if (inner != outer) pp_paint_name(p.out, p.u.scan.call_body_s, sh.text + sh.defs[inner].name_off, sh.defs[inner].name_len);
            }
            if (ctx.bare_func && !p.out.overflow && pp_has_call_ni(ctx, p.out.buf + p.u.scan.call_body_s, p.out.len - p.u.scan.call_body_s)) { ctx.redo = true; continue; }
            if (p.u.scan.call_flags & CF_PAREN_WRAP) p.out.putc(')');
            p.out.putc(PP_SEP);
            scr.restore(p.u.scan.call_arg_mark);
            scr.restore(p.u.scan.call_alias_mark);
        } else if (pact == POP_NRSEG_DONE) {
            p.out.putc(PP_SEP);
            scr.restore(p.u.scan.call_arg_mark);
            scr.restore(p.u.scan.call_alias_mark);
        } else {
            pp_iter_pop_call_ni(ctx, stk, sp, pact);
        }
    }
}

// Expands the line of a directive, with a stack in the scratch memory. Returns false if the result is
// not usable: ctx says whether it was too big, wrong, or depends on a macro of ctx.mut_bloom.
__host__ __device__ __noinline__ bool pp_expand_line(PpExpCtx& ctx, uint32_t line_no, const char* in, uint32_t in_len, PpOutBuf& out) {
    PpScratch& scr = *ctx.scr;
    const uint32_t left = scr.pos < scr.cap ? scr.cap - scr.pos : 0u;
    uint32_t frames = left / 3u / (uint32_t)sizeof(PpIterFrame), cap = 0;
    if (frames > (uint32_t)PP_DEEP_STK) frames = PP_DEEP_STK;
    PpIterFrame* stk = (PpIterFrame*)scr.alloc(frames * (uint32_t)sizeof(PpIterFrame), cap);
    if (frames < 4u || cap < frames * (uint32_t)sizeof(PpIterFrame)) { ctx.too_big = true; return false; }
    ctx.stk_max  = (int)frames;
    ctx.sub_base = left / 64u;
    ctx.sub_max  = left;
    pp_expand_iter<true>(ctx, line_no, in, in_len, out, stk);
    if (out.overflow) ctx.too_big = true;
    return !ctx.too_big && !ctx.err && !ctx.hit_mut;
}

// ============================================================
// C99 #if / #elif Constant Integer Expression Evaluator
// ============================================================
struct PpIfVal {
    int64_t val;
    bool    is_u;
};

// Shifts of any count: a negative one goes the other way, and one past the width leaves no bits.
__device__ __noinline__ int64_t pp_if_shift(int64_t l, int64_t n, bool n_unsigned, bool l_unsigned, bool left) {
    if (!n_unsigned && n < 0) { left = !left; n = n == INT64_MIN ? 64 : -n; }
    const bool all = (uint64_t)n >= 64u;
    if (left) return all ? 0 : (int64_t)((uint64_t)l << n);
    if (l_unsigned) return all ? 0 : (int64_t)((uint64_t)l >> n);
    return l >> (all ? 63 : n);
}

// The next character of a UTF-8 sequence; an invalid byte stands for itself.
__device__ __forceinline__ uint32_t pp_next_utf8(const char* s, uint32_t& i, uint32_t end) {
    const uint32_t c = (unsigned char)s[i++];
    const uint32_t n = c >= 0xF0u ? 3u : c >= 0xE0u ? 2u : c >= 0xC0u ? 1u : 0u;
    if (n == 0u || i + n > end) return c;
    uint32_t v = c & (0x3Fu >> n);
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t d = (unsigned char)s[i + k];
        if ((d & 0xC0u) != 0x80u) return c;
        v = (v << 6) | (d & 0x3Fu);
    }
    i += n;
    return v;
}

// Whether a plain `char` is signed in the files that share something. CHARS_MIXED: in some it is, in others not. Then a constant in an #if
// for which that matters is an error, which makes the daemon compile the file alone.
enum CharSign : uint8_t { CHARS_SIGNED, CHARS_UNSIGNED, CHARS_MIXED };

// The value of a character constant. `i` is after the opening quote and moves behind the closing one.
// Returns false if the constant is empty or not closed.
__device__ __noinline__ bool pp_char_value(const char* s, uint32_t& i, uint32_t end, char prefix, uint8_t chars, int64_t& out) {
    uint32_t n = 0;
    uint32_t v = 0;
    while (i < end && s[i] != '\'' && s[i] != '\n') {
        uint32_t c;
        if (s[i] == '\\') { i++; c = (uint32_t)decode_escape_char(s, i, end); }
        else c = prefix ? pp_next_utf8(s, i, end) : (unsigned char)s[i++];
        if (prefix) v = c; else v = (v << 8) | (c & 0xFFu);
        n++;
    }
    if (i >= end || s[i] != '\'' || n == 0u) return false;
    i++;
    if (prefix == 'L') out = (int32_t)v;
    else if (prefix == 'u') out = v & 0xFFFFu;
    else if (prefix == 'U') out = v;
    else if (prefix == '8') out = v & 0xFFu; // u8
    else if (n == 1u && v > 127u && chars == CHARS_MIXED) return false;
    else if (n == 1u) out = chars == CHARS_UNSIGNED ? (int64_t)v : (int64_t)(int8_t)v;
    else out = (int32_t)v;
    return true;
}
__device__ __noinline__ bool pp_parse_simple_int_lit(const char* s, uint32_t n, PpIfVal& out) {
    uint32_t p = 0, e = n;
    while (p < e && is_space_ch((unsigned char)s[p])) p++;
    while (e > p && is_space_ch((unsigned char)s[e - 1])) e--;
    while (p < e && s[p] == '(' && s[e - 1] == ')') {
        p++; e--;
        while (p < e && is_space_ch((unsigned char)s[p])) p++;
        while (e > p && is_space_ch((unsigned char)s[e - 1])) e--;
    }
    char uop = 0;
    if (p < e && (s[p] == '+' || s[p] == '-' || s[p] == '~')) {
        uop = s[p++];
        while (p < e && is_space_ch((unsigned char)s[p])) p++;
    }
    if (p >= e || !is_digit_ch((unsigned char)s[p])) return false;
    uint64_t v = 0; bool is_u = false;
    if (s[p] == '0' && p + 1 < e && (s[p+1] == 'x' || s[p+1] == 'X')) {
        p += 2;
        while (p < e && is_xdigit_ch((unsigned char)s[p])) {
            char c = s[p++];
            uint64_t d = (c >= '0' && c <= '9') ? (c - '0') : (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10);
            v = (v << 4) | d;
        }
    } else if (s[p] == '0' && p + 1 < e && (s[p+1] == 'b' || s[p+1] == 'B')) {
        p += 2;
        while (p < e && (s[p] == '0' || s[p] == '1')) v = (v << 1) | (s[p++] - '0');
    } else if (s[p] == '0') {
        p++;
        while (p < e && s[p] >= '0' && s[p] <= '7') v = (v << 3) | (s[p++] - '0');
    } else {
        while (p < e && is_digit_ch((unsigned char)s[p])) v = v * 10ULL + (s[p++] - '0');
    }
    while (p < e && (s[p] == 'u' || s[p] == 'U' || s[p] == 'l' || s[p] == 'L')) {
        if (s[p] == 'u' || s[p] == 'U') is_u = true;
        p++;
    }
    if (p != e) return false;
    if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
    int64_t iv = (int64_t)v;
    if (uop == '-') iv = -iv;
    else if (uop == '~') iv = ~iv;
    out = {iv, is_u};
    return true;
}

enum PpIfOp : uint8_t {
    IOP_LPAREN = 0,
    IOP_TERN_Q = 1, IOP_TERN_C = 2,
    IOP_LOR    = 3, IOP_LAND   = 4,
    IOP_BOR    = 5, IOP_BXOR   = 6, IOP_BAND = 7,
    IOP_EQ     = 8, IOP_NE     = 9,
    IOP_LT     = 10, IOP_LE    = 11, IOP_GT  = 12, IOP_GE = 13,
    IOP_SHL    = 14, IOP_SHR   = 15,
    IOP_ADD    = 16, IOP_SUB   = 17,
    IOP_MUL    = 18, IOP_DIV   = 19, IOP_MOD = 20,
    IOP_UPLUS  = 21, IOP_UMINUS = 22, IOP_UBNOT = 23, IOP_ULNOT = 24
};

__device__ __forceinline__ uint8_t pp_if_op_prec(uint8_t op) {
    static constexpr uint8_t PREC[25] = {
        0, 1, 1, 2, 3, 4, 5, 6, 7, 7, 8, 8, 8, 8, 9, 9, 10, 10, 11, 11, 11, 12, 12, 12, 12
    };
    return (op < 25u) ? PREC[op] : 12u;
}

__device__ __noinline__ int32_t pp_if_lookup_active(
    const PpTuState* st, const PpVfsShared* sh, const char* name, uint32_t len, uint64_t h)
{
    if (!bloom_test(st->bloom, PP_BLOOM_MASK, h)) return -1;
    uint16_t cur = st->hash_head[(uint32_t)(h & (st->hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    uint16_t tag = (uint16_t)(h >> 32);
    uint32_t ep = st->epoch;
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st->macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= ep && ep < mv.undef_epoch) {
            const VfsMacroDef& hd = sh->defs[mv.def_id];
            if (hd.name_hash == h && hd.name_len == len && dev_streq(sh->text + hd.name_off, hd.name_len, name, len)) {
                return (int32_t)cur;
            }
        }
        cur = mv.next;
    }
    return -1;
}

__device__ __noinline__ int64_t pp_if_divmod(int64_t l, int64_t r, bool u, bool is_mod) {
    if (r == 0) return 0; // where it matters the callers have checked
    if (r == -1 && !u) return is_mod ? 0 : (int64_t)(0ULL - (uint64_t)l);
    if (is_mod) return u ? (int64_t)((uint64_t)l % (uint64_t)r) : (l % r);
    return u ? (int64_t)((uint64_t)l / (uint64_t)r) : (l / r);
}

__device__ __noinline__ bool pp_if_reduce_top(
    int64_t* vals, uint32_t& is_u_mask, uint8_t* ops,
    int& vsp, int& osp, int& dead_depth)
{
    uint8_t raw = ops[--osp];
    if (raw & 0x80u) dead_depth--;
    uint8_t op = raw & 0x7Fu;
    if (op == IOP_TERN_Q) return false;
    if (op == IOP_TERN_C) {
        if (vsp < 3) return false;
        int fi = --vsp, ti = --vsp, ci = vsp - 1;
        int64_t f = vals[fi], t = vals[ti], c = vals[ci];
        bool u = (((is_u_mask >> ti) | (is_u_mask >> fi)) & 1u) != 0u;
        vals[ci] = c ? t : f;
        if (u) is_u_mask |= (1u << ci); else is_u_mask &= ~(1u << ci);
        return true;
    }
    if (op >= IOP_UPLUS) {
        if (vsp < 1) return false;
        int idx = vsp - 1;
        if (op == IOP_UMINUS) vals[idx] = -vals[idx];
        else if (op == IOP_UBNOT) vals[idx] = ~vals[idx];
        else if (op == IOP_ULNOT) { vals[idx] = (vals[idx] == 0) ? 1 : 0; is_u_mask &= ~(1u << idx); }
        return true;
    }
    if (vsp < 2) return false;
    int ri = --vsp, li = vsp - 1;
    int64_t r = vals[ri], l = vals[li];
    bool lu = ((is_u_mask >> li) & 1u) != 0u;
    bool ru = ((is_u_mask >> ri) & 1u) != 0u;
    bool u = lu || ru;
    int64_t rv = 0;
    bool res_u = false;
    switch (op) {
        case IOP_LOR:  rv = (l != 0 || r != 0) ? 1 : 0; break;
        case IOP_LAND: rv = (l != 0 && r != 0) ? 1 : 0; break;
        case IOP_BOR:  rv = l | r; res_u = u; break;
        case IOP_BXOR: rv = l ^ r; res_u = u; break;
        case IOP_BAND: rv = l & r; res_u = u; break;
        case IOP_EQ:   rv = (l == r) ? 1 : 0; break;
        case IOP_NE:   rv = (l != r) ? 1 : 0; break;
        case IOP_LT:   rv = u ? ((uint64_t)l < (uint64_t)r) : (l < r); break;
        case IOP_LE:   rv = u ? ((uint64_t)l <= (uint64_t)r) : (l <= r); break;
        case IOP_GT:   rv = u ? ((uint64_t)l > (uint64_t)r) : (l > r); break;
        case IOP_GE:   rv = u ? ((uint64_t)l >= (uint64_t)r) : (l >= r); break;
        case IOP_SHL:  rv = pp_if_shift(l, r, ru, lu, true); res_u = lu; break;
        case IOP_SHR:  rv = pp_if_shift(l, r, ru, lu, false); res_u = lu; break;
        case IOP_ADD:  rv = l + r; res_u = u; break;
        case IOP_SUB:  rv = l - r; res_u = u; break;
        case IOP_MUL:  rv = u ? (int64_t)((uint64_t)l * (uint64_t)r) : (l * r); res_u = u; break;
        case IOP_DIV:
        case IOP_MOD:
            if (r == 0 && dead_depth == 0) return false;
            rv = pp_if_divmod(l, r, u, op == IOP_MOD); res_u = u; break;
        default: return false;
    }
    vals[li] = rv;
    if (res_u) is_u_mask |= (1u << li); else is_u_mask &= ~(1u << li);
    return true;
}

// Cold helper for special function-like #if macros (IS_ENABLED/IS_BUILTIN/IS_MODULE/IS_REACHABLE/__GNUC_PREREQ/__GLIBC_USE/VMD_FUNC_CONST)
// Returns: 1 = produced integer value in out_val, 2 = push macro body (out_push_mid), 0 = fallback
__device__ __noinline__ int pp_if_eval_special_func(
    const PpTuState* st, const PpVfsShared* sh, const VfsMacroDef& m,
    const char* cs, uint32_t arg_s, uint32_t arg_e,
    PpIfVal& out_val, int32_t& out_push_mid)
{
    if (m.flags & VMD_FUNC_CONST) {
        if (m.body_len > 0 && pp_parse_simple_int_lit(sh->text + m.body_off, m.body_len, out_val)) {
            return 1;
        }
        return 0;
    }
    uint8_t ifk = m.if_kind;
    if (ifk >= IFK_IS_ENABLED && ifk <= IFK_IS_REACHABLE) {
        uint32_t as = arg_s, ae = arg_e;
        while (as < ae && is_space_ch((unsigned char)cs[as])) as++;
        while (ae > as && is_space_ch((unsigned char)cs[ae - 1])) ae--;
        uint32_t al = ae - as;
        if (al == 0 || al > 112u || !is_ident_start_ch((unsigned char)cs[as])) return 0;
        for (uint32_t q = as + 1; q < ae; q++) if (!is_ident_cont_ch((unsigned char)cs[q])) return 0;
        auto kcfg_def1 = [&](const char* nm, uint32_t nlen, int& ov) -> bool {
            int32_t kmid = pp_if_lookup_active(st, sh, nm, nlen, fnv1a_hash(nm, nlen));
            if (kmid < 0) { ov = 0; return true; }
            const VfsMacroDef& dm = sh->defs[st->macros[kmid].def_id];
            if (dm.num_params >= 0 || (dm.flags & VMD_EMPTY)) { ov = 0; return true; }
            if (dm.flags & VMD_SIMPLE_LIT) {
                const char* db = sh->text + dm.body_off;
                uint32_t bs = 0, be = dm.body_len;
                while (bs < be && is_space_ch((unsigned char)db[bs])) bs++;
                while (be > bs && is_space_ch((unsigned char)db[be - 1])) be--;
                ov = (be - bs == 1u && db[bs] == '1') ? 1 : 0;
                return true;
            }
            return false;
        };
        int res = 0;
        if (ifk == IFK_IS_BUILTIN) {
            if (!kcfg_def1(cs + as, al, res)) return 0;
        } else {
            int bval = 0, mval = 0;
            if (ifk != IFK_IS_MODULE && !kcfg_def1(cs + as, al, bval)) return 0;
            if (bval) {
                res = 1;
            } else {
                char mbuf[128];
                for (uint32_t q = 0; q < al; q++) mbuf[q] = cs[as + q];
                const char sfx[7] = {'_','M','O','D','U','L','E'};
                for (int q = 0; q < 7; q++) mbuf[al + q] = sfx[q];
                if (!kcfg_def1(mbuf, al + 7u, mval)) return 0;
                if (ifk == IFK_IS_REACHABLE && mval) {
                    int modv = 0;
                    if (!kcfg_def1("MODULE", 6u, modv)) return 0;
                    res = modv ? 1 : 0;
                } else {
                    res = mval;
                }
            }
        }
        out_val = {res, false};
        return 1;
    }
    if (ifk == IFK_GNUC_PREREQ) {
        uint32_t comma = arg_e;
        for (uint32_t q = arg_s; q < arg_e; q++) if (cs[q] == ',') { comma = q; break; }
        if (comma >= arg_e) return 0;
        PpIfVal majv, minv;
        if (!pp_parse_simple_int_lit(cs + arg_s, comma - arg_s, majv) ||
            !pp_parse_simple_int_lit(cs + comma + 1u, arg_e - (comma + 1u), minv)) return 0;
        auto get_int_macro = [&](const char* nm, uint32_t nlen, int64_t& ov) -> bool {
            int32_t kmid = pp_if_lookup_active(st, sh, nm, nlen, fnv1a_hash(nm, nlen));
            if (kmid < 0) { ov = 0; return true; }
            const VfsMacroDef& dm = sh->defs[st->macros[kmid].def_id];
            PpIfVal tv;
            if (dm.num_params < 0 && (dm.flags & VMD_SIMPLE_INT) &&
                pp_parse_simple_int_lit(sh->text + dm.body_off, dm.body_len, tv)) {
                ov = tv.val; return true;
            }
            return false;
        };
        int64_t gnuc = 0, gnuc_min = 0;
        if (!get_int_macro("__GNUC__", 8u, gnuc) || !get_int_macro("__GNUC_MINOR__", 14u, gnuc_min)) return 0;
        out_val = {(((gnuc << 16) + gnuc_min) >= ((majv.val << 16) + minv.val)) ? 1 : 0, false};
        return 1;
    }
    if (ifk == IFK_PREFIX_PASTE) {
        uint32_t as = arg_s, ae = arg_e;
        while (as < ae && is_space_ch((unsigned char)cs[as])) as++;
        while (ae > as && is_space_ch((unsigned char)cs[ae - 1])) ae--;
        uint32_t al = ae - as;
        uint32_t pl = m.paste_sfx_len;
        if (al == 0 || pl + al > 120u || !is_ident_start_ch((unsigned char)cs[as])) return 0;
        for (uint32_t q = as + 1; q < ae; q++) if (!is_ident_cont_ch((unsigned char)cs[q])) return 0;
        char pbuf[128];
        const char* pfx = sh->text + m.body_off + m.paste_sfx_off;
        for (uint32_t q = 0; q < pl; q++) pbuf[q] = pfx[q];
        for (uint32_t q = 0; q < al; q++) pbuf[pl + q] = cs[as + q];
        int32_t pmid = pp_if_lookup_active(st, sh, pbuf, pl + al, fnv1a_hash(pbuf, pl + al));
        if (pmid < 0) { out_val = {0, false}; return 1; }
        const VfsMacroDef& dm = sh->defs[st->macros[pmid].def_id];
        if (dm.num_params < 0 && (dm.flags & VMD_SIMPLE_INT) &&
            pp_parse_simple_int_lit(sh->text + dm.body_off, dm.body_len, out_val)) {
            return 1;
        }
        if (dm.num_params < 0 && !(dm.flags & VMD_HAS_HASH)) {
            out_push_mid = pmid;
            return 2;
        }
        return 0;
    }
    return 0;
}

// Compact, L0 I-cache-resident (under 4 KB of code), register-cursor shunting-yard C99 #if evaluator!
// Returns false for an expression that is too complex, or wrong. With st == nullptr the macros are
// expanded already and only wrong ones are left.
__device__ __noinline__ bool pp_eval_if_iterative(
    const PpTuState* st, const PpVfsShared* sh,
    const char* expr, uint32_t expr_len, int64_t& out_val, uint8_t chars)
{
    int64_t  vals[24];
    uint32_t is_u_mask = 0u;
    uint8_t  ops[32]; // bit 7 = dead flag, bits 0..6 = PpIfOp
    int vsp = 0, osp = 0, dead_depth = 0;

    struct IfCur { const char* s; uint32_t n; uint32_t p; int32_t mid; };
    IfCur cstk[3];
    int csp = 0;
    const char* s = expr;
    uint32_t    n = expr_len;
    uint32_t    p = 0;
    int32_t     cur_mid = -1;

    auto push_val = [&](int64_t v, bool u) -> bool {
        if (vsp >= 24) return false;
        vals[vsp] = v;
        if (u) is_u_mask |= (1u << vsp); else is_u_mask &= ~(1u << vsp);
        vsp++;
        return true;
    };

    bool expect_val = true;
    while (true) {
        while (true) {
            while (p < n && is_space_ch((unsigned char)s[p])) p++;
            if (p < n || csp == 0) break;
            csp--;
            s = cstk[csp].s; n = cstk[csp].n; p = cstk[csp].p; cur_mid = cstk[csp].mid;
        }
        if (p >= n) break;

        unsigned char c = (unsigned char)s[p];
        if ((c == '+' || c == '-') && p + 1 < n && (unsigned char)s[p + 1] == c) return false; // `++` and `--` are no operators here
        if (expect_val) {
            if (c == '(') {
                if (osp >= 32) return false;
                ops[osp++] = IOP_LPAREN;
                p++; continue;
            }
            if (c == '+' || c == '-' || c == '~' || (c == '!' && (p + 1 >= n || s[p + 1] != '='))) {
                if (osp >= 32) return false;
                ops[osp++] = (c == '+') ? IOP_UPLUS : (c == '-') ? IOP_UMINUS : (c == '~') ? IOP_UBNOT : IOP_ULNOT;
                p++; continue;
            }
            if (is_digit_ch(c)) {
                uint64_t v = 0; bool is_u = false;
                if (c == '0' && p + 1 < n && (s[p+1] == 'x' || s[p+1] == 'X')) {
                    p += 2;
                    while (p < n && is_xdigit_ch((unsigned char)s[p])) {
                        char ch = s[p++];
                        uint64_t d = (ch >= '0' && ch <= '9') ? (ch - '0') : (ch >= 'a' && ch <= 'f') ? (ch - 'a' + 10) : (ch - 'A' + 10);
                        v = (v << 4) | d;
                    }
                } else if (c == '0' && p + 1 < n && (s[p+1] == 'b' || s[p+1] == 'B')) {
                    p += 2;
                    while (p < n && (s[p] == '0' || s[p] == '1')) v = (v << 1) | (s[p++] - '0');
                } else if (c == '0') {
                    p++;
                    while (p < n && s[p] >= '0' && s[p] <= '7') v = (v << 3) | (s[p++] - '0');
                } else {
                    while (p < n && is_digit_ch((unsigned char)s[p])) v = v * 10ULL + (s[p++] - '0');
                }
                while (p < n && (s[p] == 'u' || s[p] == 'U' || s[p] == 'l' || s[p] == 'L')) {
                    if (s[p] == 'u' || s[p] == 'U') is_u = true;
                    p++;
                }
                if (p < n && (is_ident_cont_ch((unsigned char)s[p]) || s[p] == '.')) return false;
                if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
                if (!push_val((int64_t)v, is_u)) return false;
                expect_val = false;
                continue;
            }
            if (c == '\'') {
                p++; int64_t cv = 0;
                if (!pp_char_value(s, p, n, 0, chars, cv) || !push_val(cv, false)) return false;
                expect_val = false;
                continue;
            }
            if (is_ident_start_ch(c)) {
                uint32_t ns = p;
                uint64_t h = 14695981039346656037ULL;
                while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                    h ^= (unsigned char)s[p++]; h *= 1099511628211ULL;
                }
                uint32_t nl = p - ns;
                if (p < n && s[p] == '\'') {
                    const char prefix = pp_char_prefix(s + ns, nl);
                    int64_t cv = 0;
                    p++;
                    if (!prefix || !pp_char_value(s, p, n, prefix, chars, cv) || !push_val(cv, false)) return false;
                    expect_val = false;
                    continue;
                }
                if (st && nl == 7 && c == 'd' && dev_streq_cstr(s + ns, 7, "defined")) {
                    while (p < n && is_space_ch((unsigned char)s[p])) p++;
                    bool par = false;
                    if (p < n && s[p] == '(') { par = true; p++; while (p < n && is_space_ch((unsigned char)s[p])) p++; }
                    uint32_t ms = p;
                    uint64_t mh = 14695981039346656037ULL;
                    while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                        mh ^= (unsigned char)s[p++]; mh *= 1099511628211ULL;
                    }
                    uint32_t ml = p - ms;
                    if (par) { while (p < n && is_space_ch((unsigned char)s[p])) p++; if (p >= n || s[p] != ')') return false; p++; }
                    if (ml == 0 || is_digit_ch((unsigned char)s[ms])) return false;
                    const bool is_def = dead_depth == 0 && pp_if_lookup_active(st, sh, s + ms, ml, mh) >= 0;
                    if (!push_val(is_def ? 1 : 0, false)) return false;
                    expect_val = false;
                    continue;
                }
                if (c == '_' && pp_is_special_builtin(s + ns, nl)) return false;
                const int32_t mid = st ? pp_if_lookup_active(st, sh, s + ns, nl, h) : -1;
                // An operand that is not evaluated still has to be well-formed, but the calls in it are only skipped.
                if (!st || (dead_depth > 0 && (mid < 0 || sh->defs[st->macros[mid].def_id].num_params >= 0))) {
                    while (p < n && is_space_ch((unsigned char)s[p])) p++;
                    if (p < n && s[p] == '(') {
                        if (mid < 0) return false; // only a macro can be called
                        int d = 1; p++;
                        while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                        if (d > 0) return false;
                    }
                    if (!push_val(0, false)) return false;
                    expect_val = false;
                    continue;
                }
                if (mid >= 0) {
                    bool hidden = (cur_mid == mid);
                    for (int k = 1; !hidden && k < csp; k++) if (cstk[k].mid == mid) hidden = true;
                    if (!hidden) {
                        const VfsMacroDef& m = sh->defs[st->macros[mid].def_id];
                        if (m.num_params < 0) {
                            if (m.flags & VMD_EMPTY) continue;
                            if (m.flags & VMD_SIMPLE_INT) {
                                PpIfVal sv;
                                if (pp_parse_simple_int_lit(sh->text + m.body_off, m.body_len, sv)) {
                                    if (!push_val(sv.val, sv.is_u)) return false;
                                    expect_val = false;
                                    continue;
                                }
                            }
                            if (!(m.flags & VMD_HAS_HASH) && csp < 3) {
                                cstk[csp++] = {s, n, p, cur_mid};
                                s = sh->text + m.body_off; n = m.body_len; p = 0; cur_mid = mid;
                                continue;
                            }
                            return false;
                        } else {
                            while (true) {
                                while (p < n && is_space_ch((unsigned char)s[p])) p++;
                                if (p < n || csp == 0) break;
                                csp--;
                                s = cstk[csp].s; n = cstk[csp].n; p = cstk[csp].p; cur_mid = cstk[csp].mid;
                            }
                            if (p < n && s[p] == '(') {
                                uint32_t arg_s = p + 1u;
                                uint32_t cp = arg_s;
                                int pd = 1;
                                while (cp < n && pd > 0) {
                                    if (s[cp] == '(') pd++;
                                    else if (s[cp] == ')') pd--;
                                    cp++;
                                }
                                if (pd != 0) return false;
                                PpIfVal sv{0, false};
                                int32_t pmid = -1;
                                int sp_rc = pp_if_eval_special_func(st, sh, m, s, arg_s, cp - 1u, sv, pmid);
                                if (sp_rc == 1) {
                                    p = cp;
                                    if (!push_val(sv.val, sv.is_u)) return false;
                                    expect_val = false;
                                    continue;
                                }
                                if (sp_rc == 2 && csp < 3) {
                                    p = cp;
                                    const VfsMacroDef& dm = sh->defs[st->macros[pmid].def_id];
                                    cstk[csp++] = {s, n, p, cur_mid};
                                    s = sh->text + dm.body_off; n = dm.body_len; p = 0; cur_mid = pmid;
                                    continue;
                                }
                                return false;
                            }
                            if (!push_val(0, false)) return false;
                            expect_val = false;
                            continue;
                        }
                    }
                }
                while (p < n && is_space_ch((unsigned char)s[p])) p++;
                if (p < n && s[p] == '(') return false;
                if (!push_val(0, false)) return false;
                expect_val = false;
                continue;
            }
            return false;
        } else {
            if (c == ')') {
                p++;
                while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_LPAREN) {
                    if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
                }
                if (osp == 0) return false;
                osp--;
                continue;
            }
            if (c == '?') {
                p++;
                while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_LPAREN && pp_if_op_prec(ops[osp - 1] & 0x7Fu) > 1u) {
                    if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
                }
                if (vsp < 1 || osp >= 32) return false;
                uint8_t dflag = (vals[vsp - 1] == 0) ? 0x80u : 0u;
                if (dflag) dead_depth++;
                ops[osp++] = IOP_TERN_Q | dflag;
                expect_val = true;
                continue;
            }
            if (c == ':') {
                p++;
                while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_TERN_Q) {
                    if ((ops[osp - 1] & 0x7Fu) == IOP_LPAREN) return false;
                    if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
                }
                if (osp == 0 || vsp < 2) return false;
                if (ops[--osp] & 0x80u) dead_depth--;
                uint8_t dflag = (vals[vsp - 2] != 0) ? 0x80u : 0u;
                if (dflag) dead_depth++;
                ops[osp++] = IOP_TERN_C | dflag;
                expect_val = true;
                continue;
            }
            uint8_t bop = 0;
            uint32_t adv = 1;
            char nx = (p + 1 < n) ? s[p + 1] : 0;
            if (c == '|' && nx == '|')      { bop = IOP_LOR;  adv = 2; }
            else if (c == '&' && nx == '&') { bop = IOP_LAND; adv = 2; }
            else if (c == '|')              { bop = IOP_BOR;  adv = 1; }
            else if (c == '^')              { bop = IOP_BXOR; adv = 1; }
            else if (c == '&')              { bop = IOP_BAND; adv = 1; }
            else if (c == '=' && nx == '=') { bop = IOP_EQ;   adv = 2; }
            else if (c == '!' && nx == '=') { bop = IOP_NE;   adv = 2; }
            else if (c == '<' && nx == '<') { bop = IOP_SHL;  adv = 2; }
            else if (c == '>' && nx == '>') { bop = IOP_SHR;  adv = 2; }
            else if (c == '<' && nx == '=') { bop = IOP_LE;   adv = 2; }
            else if (c == '>' && nx == '=') { bop = IOP_GE;   adv = 2; }
            else if (c == '<')              { bop = IOP_LT;   adv = 1; }
            else if (c == '>')              { bop = IOP_GT;   adv = 1; }
            else if (c == '+')              { bop = IOP_ADD;  adv = 1; }
            else if (c == '-')              { bop = IOP_SUB;  adv = 1; }
            else if (c == '*')              { bop = IOP_MUL;  adv = 1; }
            else if (c == '/')              { bop = IOP_DIV;  adv = 1; }
            else if (c == '%')              { bop = IOP_MOD;  adv = 1; }
            else return false;

            p += adv;
            uint8_t bp = pp_if_op_prec(bop);
            while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_LPAREN && pp_if_op_prec(ops[osp - 1] & 0x7Fu) >= bp) {
                if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
            }
            if (osp >= 32) return false;
            uint8_t dflag = 0u;
            if (vsp > 0 && ((bop == IOP_LAND && vals[vsp - 1] == 0) ||
                            (bop == IOP_LOR  && vals[vsp - 1] != 0))) {
                dflag = 0x80u; dead_depth++;
            }
            ops[osp++] = bop | dflag;
            expect_val = true;
        }
    }
    if (expect_val) return false;
    while (osp > 0) {
        if ((ops[osp - 1] & 0x7Fu) == IOP_LPAREN || (ops[osp - 1] & 0x7Fu) == IOP_TERN_Q) return false;
        if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
    }
    if (vsp != 1) return false;
    out_val = vals[0];
    return true;
}

// Per-TU O(1) active-macro version cache for __GNUC_PREREQ / __GLIBC_USE / IS_ENABLED..IS_REACHABLE!
// Verified in ONE 4-byte load (`st.macros[mid].undef_epoch == UINT32_MAX`) -> 100% sound even on #undef/#define!
struct PpIfFastCache {
    int32_t mid_gnuc;
    int32_t mid_gnuc_minor;
    int32_t mid_gnuc_prereq;
    int32_t mid_glibc_use;
    int32_t mid_kcfg[4]; // [0]=IS_ENABLED, [1]=IS_BUILTIN, [2]=IS_MODULE, [3]=IS_REACHABLE
    int64_t gnuc_ver;

    __device__ __forceinline__ void init() {
        mid_gnuc = -1; mid_gnuc_minor = -1; mid_gnuc_prereq = -1; mid_glibc_use = -1;
        mid_kcfg[0] = -1; mid_kcfg[1] = -1; mid_kcfg[2] = -1; mid_kcfg[3] = -1;
        gnuc_ver = 0;
    }
};

__device__ __noinline__ int32_t pp_bc_lookup_global_slow(
    const PpTuState& st, const PpVfsShared& sh, const char* name, uint32_t len, uint64_t h, uint16_t cur)
{
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        uint4 raw = *(const uint4*)(st.macros + cur);
        uint32_t def_id = raw.x;
        uint32_t undef_ep = raw.z;
        uint16_t next = (uint16_t)(raw.w & 0xFFFFu);
        uint16_t mv_tag = (uint16_t)(raw.w >> 16);
        if (mv_tag == tag && undef_ep == UINT32_MAX) {
            const VfsMacroDef& hd = sh.defs[def_id];
            if (hd.name_hash == h && hd.name_len == len && pp_streq_global(sh.text + hd.name_off, name, len)) {
                return (int32_t)cur;
            }
        }
        cur = next;
    }
    return -1;
}

__device__ __forceinline__ int32_t pp_bc_lookup_global(
    const PpTuState& st, const PpVfsShared& sh, const char* name, uint32_t len, uint64_t h)
{
    if (!bloom_test(st.bloom, PP_BLOOM_MASK, h)) return -1;
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    // Zero-ABI-call 1-hop fast check (hits 95%+ of active lookups without calling pp_bc_lookup_global_slow or reading sh.text/vfs.d_data!)
    uint4 raw = *(const uint4*)(st.macros + cur);
    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == (uint16_t)(h >> 32)) {
        const VfsMacroDef& hd = sh.defs[raw.x];
        if (hd.name_hash == h && hd.name_len == len) return (int32_t)cur;
    }
    uint16_t nxt = (uint16_t)(raw.w & 0xFFFFu);
    if (nxt == PP_HASH_EMPTY) return -1;
    return pp_bc_lookup_global_slow(st, sh, name, len, h, nxt);
}

// Lookup `OPT` + `"_MODULE"` (is_pfx=false) or `"__GLIBC_USE_"` + `F` (is_pfx=true) with ZERO stack copy & ZERO runtime hash!
__device__ __noinline__ int32_t pp_bc_lookup_joined(
    const PpTuState& st, const PpVfsShared& sh,
    const char* part, uint32_t part_len, uint64_t full_hash, bool is_glibc_pfx)
{
    if (!bloom_test(st.bloom, PP_BLOOM_MASK, full_hash)) return -1;
    uint16_t cur = st.hash_head[(uint32_t)(full_hash & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    uint16_t tag = (uint16_t)(full_hash >> 32);
    uint32_t full_len = part_len + (is_glibc_pfx ? 12u : 7u);
    uint32_t ep = st.epoch;
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st.macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= ep && ep < mv.undef_epoch) {
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == full_hash && hd.name_len == full_len) {
                const char* nm = sh.text + hd.name_off;
                bool eq = is_glibc_pfx
                    ? (dev_streq_cstr(nm, 12u, "__GLIBC_USE_") && pp_streq_global(nm + 12u, part, part_len))
                    : (pp_streq_global(nm, part, part_len) && dev_streq_cstr(nm + part_len, 7u, "_MODULE"));
                if (eq) return (int32_t)cur;
            }
        }
        cur = mv.next;
    }
    return -1;
}

__device__ __noinline__ bool pp_bc_check_gnuc_prereq(
    const PpTuState& st, const PpVfsShared& sh, PpIfFastCache& fc)
{
    if (fc.mid_gnuc_prereq >= 0 && st.macros[fc.mid_gnuc_prereq].undef_epoch == UINT32_MAX &&
        fc.mid_gnuc >= 0 && st.macros[fc.mid_gnuc].undef_epoch == UINT32_MAX &&
        fc.mid_gnuc_minor >= 0 && st.macros[fc.mid_gnuc_minor].undef_epoch == UINT32_MAX) {
        return true;
    }
    constexpr uint64_t H_PRQ  = 14695981039346656037ULL; // computed via fnv1a below
    (void)H_PRQ;
    uint64_t h_prq = fnv1a_hash("__GNUC_PREREQ", 13u);
    int32_t mp = pp_if_lookup_active(&st, &sh, "__GNUC_PREREQ", 13u, h_prq);
    if (mp < 0 || sh.defs[st.macros[mp].def_id].if_kind != IFK_GNUC_PREREQ) return false;
    int32_t mg = pp_if_lookup_active(&st, &sh, "__GNUC__", 8u, fnv1a_hash("__GNUC__", 8u));
    int32_t mm = pp_if_lookup_active(&st, &sh, "__GNUC_MINOR__", 14u, fnv1a_hash("__GNUC_MINOR__", 14u));
    int64_t gv = 0, mv = 0;
    if (mg >= 0) {
        const VfsMacroDef& dm = sh.defs[st.macros[mg].def_id];
        if (dm.num_params >= 0 || !(dm.flags & VMD_SIMPLE_INT)) return false;
        gv = dm.simple_int_val;
    }
    if (mm >= 0) {
        const VfsMacroDef& dm = sh.defs[st.macros[mm].def_id];
        if (dm.num_params >= 0 || !(dm.flags & VMD_SIMPLE_INT)) return false;
        mv = dm.simple_int_val;
    }
    fc.mid_gnuc_prereq = mp;
    fc.mid_gnuc = mg;
    fc.mid_gnuc_minor = mm;
    fc.gnuc_ver = (gv << 16) + mv;
    return true;
}

__device__ __noinline__ bool pp_bc_check_kcfg_callee(
    const PpTuState& st, const PpVfsShared& sh, PpIfFastCache& fc, uint8_t ifk)
{
    int idx = (int)ifk - 1;
    if (idx < 0 || idx >= 4) return false;
    int32_t cm = fc.mid_kcfg[idx];
    if (cm >= 0 && st.macros[cm].undef_epoch == UINT32_MAX) return true;
    const char* nm = (ifk == IFK_IS_ENABLED) ? "IS_ENABLED" :
                     (ifk == IFK_IS_BUILTIN) ? "IS_BUILTIN" :
                     (ifk == IFK_IS_MODULE)  ? "IS_MODULE"  : "IS_REACHABLE";
    uint32_t nl = (ifk == IFK_IS_MODULE) ? 9u : (ifk == IFK_IS_REACHABLE) ? 12u : 10u;
    int32_t mid = pp_if_lookup_active(&st, &sh, nm, nl, fnv1a_hash(nm, nl));
    if (mid < 0 || sh.defs[st.macros[mid].def_id].if_kind != ifk) return false;
    fc.mid_kcfg[idx] = mid;
    return true;
}

__device__ __noinline__ bool pp_bc_check_glibc_use(
    const PpTuState& st, const PpVfsShared& sh, PpIfFastCache& fc)
{
    if (fc.mid_glibc_use >= 0 && st.macros[fc.mid_glibc_use].undef_epoch == UINT32_MAX) return true;
    int32_t mid = pp_if_lookup_active(&st, &sh, "__GLIBC_USE", 11u, fnv1a_hash("__GLIBC_USE", 11u));
    if (mid < 0) return false;
    const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
    if (m.if_kind != IFK_PREFIX_PASTE || m.paste_sfx_len != 12u ||
        !dev_streq_cstr(sh.text + m.body_off + m.paste_sfx_off, 12u, "__GLIBC_USE_")) return false;
    fc.mid_glibc_use = mid;
    return true;
}

// The room pp_eval_if_bc works in, in fast memory. A frame is a macro whose value is being worked out.
struct PpIfStack {
    static constexpr int VALUES = 32, FRAMES = 12;
    struct Frame { uint32_t start, pc, def; uint32_t args; }; // start: of its code; args: where its arguments and then its values begin
    int64_t vals[VALUES];
    Frame   frames[FRAMES];
};

// Does `_AC(number, suffix)` have its usual meaning, `number ## suffix`?
__device__ __noinline__ bool pp_bc_plain_ac(const PpTuState& st, const PpVfsShared& sh) {
    const int32_t mid = pp_bc_lookup_global(st, sh, "_AC", 3u, fnv1a_hash("_AC", 3u));
    if (mid < 0) return false;
    const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
    return m.num_params == 2 && !m.is_variadic && m.body_len >= 6u && m.body_len <= 16u && dev_streq_cstr(sh.text + m.body_off, 4u, "__AC");
}

// Outlined cold helper for pp_eval_if_bc: IS_ENABLED/IS_BUILTIN/IS_MODULE/IS_REACHABLE (shrinks pp_eval_if_bc by ~15KB!)
__device__ __noinline__ bool pp_bc_eval_kcfg_ni(
    const PpTuState& st, const PpVfsShared& sh, const char* vfs_data,
    PpIfFastCache& fc, IfBcInst inst, uint64_t h_mod, int64_t& out_res)
{
    uint8_t ifk = inst.flags;
    if (!pp_bc_check_kcfg_callee(st, sh, fc, ifk)) return false;
    auto eval_lit1 = [&](int32_t mid, int& ov) -> bool {
        if (mid < 0) { ov = 0; return true; }
        const VfsMacroDef& dm = sh.defs[st.macros[mid].def_id];
        if (dm.num_params >= 0 || (dm.flags & VMD_EMPTY)) { ov = 0; return true; }
        if (dm.flags & VMD_SIMPLE_LIT) { ov = (dm.extra_flags & VMDX_IS_LIT_ONE) ? 1 : 0; return true; }
        return false;
    };
    int res = 0;
    if (ifk == IFK_IS_BUILTIN) {
        int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
        if (!eval_lit1(mid, res)) return false;
    } else {
        int bval = 0, mval = 0;
        if (ifk != IFK_IS_MODULE) {
            int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
            if (!eval_lit1(mid, bval)) return false;
        }
        if (bval) {
            res = 1;
        } else {
            int32_t mmid = pp_bc_lookup_joined(st, sh, vfs_data + inst.aux, inst.len, h_mod, false);
            if (!eval_lit1(mmid, mval)) return false;
            if (ifk == IFK_IS_REACHABLE && mval) {
                int32_t mflag = pp_if_lookup_active(&st, &sh, "MODULE", 6u, fnv1a_hash("MODULE", 6u));
                int mv = 0;
                if (!eval_lit1(mflag, mv)) return false;
                res = mv ? 1 : 0;
            } else {
                res = mval;
            }
        }
    }
    out_res = res;
    return true;
}

// Ultra-fast Pre-Compiled #if/#elif Bytecode VM (compact small enough for the instruction cache)
// Are the operands in bc[pc, end), which are skipped, there once macros are expanded?
__device__ __noinline__ bool pp_bc_skipped_ok_ni(const PpTuState& st, const PpVfsShared& sh, const char* vfs_data, const IfBcInst* bc, uint32_t pc, uint32_t end) {
    static constexpr uint32_t MOST = 16u;
    uint32_t macros[MOST], n = 0u; // the ones in there, whose code is looked at, too
    for (uint32_t c = 0u;; c++) {
        for (; pc < end; pc++) {
            const IfBcInst inst = bc[pc];
            if (inst.op == IBC_END) break;
            if (inst.op == IBC_CALL_KCFG) pc++; // its second word is a hash
            const bool call = inst.op == IBC_CALL_UNDEF_CHK || inst.op == IBC_CALL;
            if (inst.op != IBC_PUSH_IDENT && !call) continue;
            const int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
            if (mid < 0) { if (call) return false; continue; }
            const uint32_t def = st.macros[mid].def_id;
            const VfsMacroDef& m = sh.defs[def];
            if (call ? m.num_params < 0 : m.num_params >= 0 || (m.flags & VMD_SIMPLE_INT)) { if (call) return false; continue; }
            if (inst.op == IBC_CALL_UNDEF_CHK) continue;
            if (call && m.num_params != inst.flags >> 1) return false;
            if (m.extra_flags & VMDX_FUNC_CONST_INT) continue;
            if (!m.if_bc) return false;
            bool known = false;
            for (uint32_t k = 0u; k < n; k++) known |= macros[k] == def;
            if (known) continue;
            if (n == MOST) return false;
            macros[n++] = def;
        }
        if (c == n) return true;
        bc = sh.if_bc + (sh.defs[macros[c]].if_bc - 1u); pc = 0u; end = UINT32_MAX;
        vfs_data = sh.text;
    }
}

__device__ __noinline__ bool pp_eval_if_bc(
    const PpTuState& st, const PpVfsShared& sh, const char* file_text,
    PpIfFastCache& fc, uint32_t bc_off, int64_t& out_val,
    PpIfStack& room)
{
    static constexpr int VALUES = PpIfStack::VALUES;
    int64_t* const vals = room.vals;
    const char* vfs_data = file_text; // where the names in the code are: the files, or the text of the macros
    const IfBcInst* bc = sh.if_bc + bc_off;
    uint32_t is_u = 0u;
    int sp = 0, depth = 0; // depth: how many macros we are in
    uint32_t pc = 0, args = 0u;
    // Goes on with the value of a macro, whose nargs arguments are on the stack.
    auto enter = [&](uint32_t def, uint32_t nargs) {
        if (depth >= PpIfStack::FRAMES) return false;
        for (int k = 1; k <= depth; k++) if (room.frames[k - 1].def == def) return false; // its own name is no macro in there
        room.frames[depth++] = {(uint32_t)(bc - sh.if_bc), pc, def, args};
        bc = sh.if_bc + (sh.defs[def].if_bc - 1u); pc = 0u; args = (uint32_t)sp - nargs;
        vfs_data = sh.text;
        return true;
    };

    while (true) {
        IfBcInst inst = bc[pc++];
        uint8_t op = inst.op;
        if (op == IBC_END) {
            if (depth == 0) break;
            const PpIfStack::Frame f = room.frames[--depth];
            const uint32_t at = args; // its value takes the place of its arguments
            if (sp < 1) return false;
            sp--;
            vals[at] = vals[sp];
            is_u = (is_u & ~(1u << at)) | ((is_u >> sp & 1u) << at);
            sp = (int)at + 1;
            bc = sh.if_bc + f.start; pc = f.pc; args = f.args;
            vfs_data = depth ? sh.text : file_text;
            continue;
        }
        switch (op) {
            case IBC_PUSH_INT: {
                if (sp >= VALUES) return false;
                vals[sp] = (int64_t)inst.val;
                if (inst.flags & 1u) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_PUSH_DEFINED: {
                if (sp >= VALUES) return false;
                bool is_def = (pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val) >= 0);
                if (inst.flags & 1u) is_def = !is_def;
                vals[sp] = is_def ? 1 : 0;
                is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_PUSH_IDENT: {
                if (sp >= VALUES) return false;
                int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
                if (mid < 0) {
                    vals[sp] = 0; is_u &= ~(1u << sp); sp++;
                } else {
                    const VfsMacroDef& dm = sh.defs[st.macros[mid].def_id];
                    if (dm.num_params >= 0) {
                        vals[sp] = 0; is_u &= ~(1u << sp); sp++;
                    } else if (dm.flags & VMD_SIMPLE_INT) {
                        vals[sp] = dm.simple_int_val;
                        if (dm.extra_flags & VMDX_INT_UNSIGNED) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    } else {
                        if (!dm.if_bc || !enter(st.macros[mid].def_id, 0u)) return false;
                    }
                }
                break;
            }
            case IBC_CALL_GNUC_PRQ: {
                if (sp >= VALUES) return false;
                if (!(fc.mid_gnuc_prereq >= 0 && st.macros[fc.mid_gnuc_prereq].undef_epoch == UINT32_MAX &&
                      fc.mid_gnuc >= 0 && st.macros[fc.mid_gnuc].undef_epoch == UINT32_MAX &&
                      fc.mid_gnuc_minor >= 0 && st.macros[fc.mid_gnuc_minor].undef_epoch == UINT32_MAX)) {
                    if (!pp_bc_check_gnuc_prereq(st, sh, fc)) return false;
                }
                vals[sp] = (fc.gnuc_ver >= (int64_t)inst.val) ? 1 : 0;
                is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_CALL_KCFG: {
                if (sp >= VALUES) return false;
                uint64_t h_mod = bc[pc++].val;
                int64_t res = 0;
                if (!pp_bc_eval_kcfg_ni(st, sh, vfs_data, fc, inst, h_mod, res)) return false;
                vals[sp] = res;
                is_u &= ~(1u << sp);
                sp++;
                break;
            }
            case IBC_CALL_PFX_PASTE: {
                if (sp >= VALUES) return false;
                if (!(fc.mid_glibc_use >= 0 && st.macros[fc.mid_glibc_use].undef_epoch == UINT32_MAX)) {
                    if (!pp_bc_check_glibc_use(st, sh, fc)) return false;
                }
                int32_t pmid = pp_bc_lookup_joined(st, sh, vfs_data + inst.aux, inst.len, inst.val, true);
                if (pmid < 0) {
                    vals[sp] = 0; is_u &= ~(1u << sp); sp++;
                } else {
                    const VfsMacroDef& dm = sh.defs[st.macros[pmid].def_id];
                    if (dm.num_params < 0 && (dm.flags & VMD_SIMPLE_INT)) {
                        vals[sp] = dm.simple_int_val;
                        if (dm.extra_flags & VMDX_INT_UNSIGNED) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    } else {
                        return false;
                    }
                }
                break;
            }
            case IBC_HAS: { // the answer, unless the program has redefined the operator
                const int32_t mid = sp < VALUES ? pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val) : -1;
                if (mid < 0) return false;
                const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
                if (m.body_len != inst.len || !dev_streq(sh.text + m.body_off, m.body_len, vfs_data + inst.aux, inst.len)) return false;
                vals[sp] = inst.flags; is_u &= ~(1u << sp); sp++;
                break;
            }
            case IBC_CALL_UNDEF_CHK: {
                if (sp >= VALUES) return false;
                int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
                if (mid < 0) {
                    return false;
                } else {
                    const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
                    if ((m.flags & VMD_FUNC_CONST) && (m.extra_flags & VMDX_FUNC_CONST_INT)) {
                        vals[sp] = m.simple_int_val;
                        if (m.extra_flags & VMDX_INT_UNSIGNED) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                        sp++;
                    } else {
                        return false;
                    }
                }
                break;
            }
            case IBC_CALL: {
                const uint32_t n = inst.flags >> 1;
                const int32_t mid = pp_bc_lookup_global(st, sh, vfs_data + inst.aux, inst.len, inst.val);
                if (mid < 0 || sp < (int)n) return false;
                const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
                if ((m.flags & VMD_FUNC_CONST) && (m.extra_flags & VMDX_FUNC_CONST_INT)) {
                    sp -= (int)n;
                    if (sp >= VALUES) return false;
                    vals[sp] = m.simple_int_val;
                    if (m.extra_flags & VMDX_INT_UNSIGNED) is_u |= (1u << sp); else is_u &= ~(1u << sp);
                    sp++;
                } else if (!m.if_bc || m.num_params != (int)n || !((inst.flags & 1u) || m.if_args_apart) || !enter(st.macros[mid].def_id, n)) return false;
                break;
            }
            case IBC_PARAM: {
                if (sp >= VALUES) return false;
                vals[sp] = vals[args + inst.aux];
                is_u = (is_u & ~(1u << sp)) | ((is_u >> (args + inst.aux) & 1u) << sp);
                sp++;
                break;
            }
            case IBC_AC: { // the number is on the stack
                if (sp < 1 || !pp_bc_plain_ac(st, sh)) return false;
                if (inst.flags & 1u) is_u |= 1u << (sp - 1);
                break;
            }
            case IBC_UNARY: {
                if (sp < 1) return false;
                int idx = sp - 1;
                if (inst.flags == 1u) vals[idx] = -vals[idx];
                else if (inst.flags == 2u) vals[idx] = ~vals[idx];
                else if (inst.flags == 3u) { vals[idx] = (vals[idx] == 0) ? 1 : 0; is_u &= ~(1u << idx); }
                break;
            }
            case IBC_BINOP: {
                if (sp < 2) return false;
                int ri = --sp, li = sp - 1;
                int64_t r = vals[ri], l = vals[li];
                bool lu = ((is_u >> li) & 1u) != 0u;
                bool ru = ((is_u >> ri) & 1u) != 0u;
                bool u = lu || ru;
                int64_t rv = 0;
                bool res_u = false;
                switch (inst.flags) {
                    case IOP_BOR:  rv = l | r; res_u = u; break;
                    case IOP_BXOR: rv = l ^ r; res_u = u; break;
                    case IOP_BAND: rv = l & r; res_u = u; break;
                    case IOP_EQ:   rv = (l == r) ? 1 : 0; break;
                    case IOP_NE:   rv = (l != r) ? 1 : 0; break;
                    case IOP_LT:   rv = u ? ((uint64_t)l < (uint64_t)r) : (l < r); break;
                    case IOP_LE:   rv = u ? ((uint64_t)l <= (uint64_t)r) : (l <= r); break;
                    case IOP_GT:   rv = u ? ((uint64_t)l > (uint64_t)r) : (l > r); break;
                    case IOP_GE:   rv = u ? ((uint64_t)l >= (uint64_t)r) : (l >= r); break;
                    case IOP_SHL:  rv = pp_if_shift(l, r, ru, lu, true); res_u = lu; break;
                    case IOP_SHR:  rv = pp_if_shift(l, r, ru, lu, false); res_u = lu; break;
                    case IOP_ADD:  rv = l + r; res_u = u; break;
                    case IOP_SUB:  rv = l - r; res_u = u; break;
                    case IOP_MUL:  rv = u ? (int64_t)((uint64_t)l * (uint64_t)r) : (l * r); res_u = u; break;
                    case IOP_DIV:
                    case IOP_MOD:
                        if (r == 0) return false;
                        rv = pp_if_divmod(l, r, u, inst.flags == IOP_MOD); res_u = u; break;
                    default: return false;
                }
                vals[li] = rv;
                if (res_u) is_u |= (1u << li); else is_u &= ~(1u << li);
                break;
            }
            case IBC_JZ_KEEP: {
                if (sp < 1) return false;
                if (vals[sp - 1] == 0) {
                    if (!pp_bc_skipped_ok_ni(st, sh, vfs_data, bc, pc, inst.aux)) return false;
                    vals[sp - 1] = 0; is_u &= ~(1u << (sp - 1));
                    pc = inst.aux;
                } else {
                    sp--;
                }
                break;
            }
            case IBC_JNZ_KEEP: {
                if (sp < 1) return false;
                if (vals[sp - 1] != 0) {
                    if (!pp_bc_skipped_ok_ni(st, sh, vfs_data, bc, pc, inst.aux)) return false;
                    vals[sp - 1] = 1; is_u &= ~(1u << (sp - 1));
                    pc = inst.aux;
                } else {
                    sp--;
                }
                break;
            }
            case IBC_TO_BOOL: {
                if (sp < 1) return false;
                vals[sp - 1] = (vals[sp - 1] != 0) ? 1 : 0;
                is_u &= ~(1u << (sp - 1));
                break;
            }
            case IBC_TERN_JZ: {
                if (sp < 1) return false;
                int64_t cv = vals[--sp];
                if (cv == 0) {
                    if (!pp_bc_skipped_ok_ni(st, sh, vfs_data, bc, pc, inst.aux)) return false;
                    pc = inst.aux;
                }
                break;
            }
            case IBC_JMP: {
                if (!pp_bc_skipped_ok_ni(st, sh, vfs_data, bc, pc, inst.aux)) return false;
                pc = inst.aux;
                break;
            }
            default:
                return false;
        }
    }
    if (sp != 1) return false;
    out_val = vals[0];
    return true;
}

// Evaluates an #if expression without comments. Returns a PpErr, or PP_ERR_SCRATCH.
__device__ __noinline__ int32_t pp_eval_if_expr(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs,
    int32_t file_id, uint32_t line_no, uint32_t inc_level, uint32_t tu,
    const char* expr, uint32_t expr_len, PpScratch& scr, int64_t& val,
    uint32_t* p_dir_cnt = nullptr, uint32_t* p_fb_cnt = nullptr, uint64_t* p_fb_clk = nullptr)
{
    val = 0;
    // Zero-stack 0-alloc ultra-fast path for `#if IDENT` / `#if !IDENT` (~35% of #ifs in SQLite/FFmpeg/zlib!)
    {
        uint32_t p = 0, e = expr_len;
        while (p < e && is_space_ch((unsigned char)expr[p])) p++;
        while (e > p && is_space_ch((unsigned char)expr[e - 1])) e--;
        const bool neg = p < e && expr[p] == '!';
        if (neg) for (p++; p < e && is_space_ch((unsigned char)expr[p]); p++) {}
        if (p < e && is_ident_start_ch((unsigned char)expr[p])) {
            uint32_t ns = p;
            uint64_t h = 14695981039346656037ULL;
            while (p < e && is_ident_cont_ch((unsigned char)expr[p])) {
                h ^= (unsigned char)expr[p++]; h *= 1099511628211ULL;
            }
            if (p == e && !(e - ns == 7u && dev_streq_cstr(expr + ns, 7u, "defined"))) {
                int32_t mid = -1;
                if (bloom_test(st.bloom, PP_BLOOM_MASK, h) &&
                    st.hash_head[(uint32_t)(h & (st.hash_cap - 1))] != PP_HASH_EMPTY) {
                    mid = pp_find_macro_epoch(st, sh, expr + ns, e - ns, h, st.epoch);
                }
                const VfsMacroDef* m = mid >= 0 ? &sh.defs[st.macros[mid].def_id] : nullptr;
                if (!m || (m->num_params < 0 && (m->flags & VMD_SIMPLE_INT))) {
                    val = m ? m->simple_int_val : 0;
                    if (neg) val = val == 0;
                    if (p_dir_cnt) (*p_dir_cnt)++;
                    return PPE_NONE;
                }
            }
        }
    }
    // Direct non-recursive, zero-alloc macro-aware evaluation (handles 99%+ of #if/#elif with ZERO recursion!)
    if (pp_eval_if_iterative(&st, &sh, expr, expr_len, val, sh.chars)) {
        if (p_dir_cnt) (*p_dir_cnt)++;
        return PPE_NONE;
    }
    uint64_t tf0 = p_fb_clk ? clock64() : 0ULL;
    if (p_fb_cnt) (*p_fb_cnt)++;
    uint32_t smark = scr.mark();
    uint32_t cap = 0;
    char* exp_buf = scr.alloc((scr.cap - scr.pos) / 8u, cap);
    PpOutBuf out{exp_buf, (cap > 0) ? (cap - 1) : 0, 0, false};
    PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, nullptr, nullptr, file_id, st.epoch};
    ectx.for_if_expr = true;
    ectx.inc_level = inc_level;
    ectx.tu = tu;
    int32_t err = PPE_NONE;
    if (!pp_expand_line(ectx, line_no, expr, expr_len, out)) err = ectx.err ? ectx.err : PP_ERR_SCRATCH;
    else if (!pp_eval_if_iterative(nullptr, &sh, exp_buf, pp_remove_paint(exp_buf, out.len), val, sh.chars)) err = PPE_IF;
    scr.restore(smark);
    if (p_fb_clk) *p_fb_clk += clock64() - tf0;
    return err;
}

// Evaluates an #if with the macros of the template. hit_mut: the value may differ between files, or
// there is an error to report for each.
__device__ __noinline__ int64_t pp_eval_if_expr_track_mut(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs,
    int32_t file_id, uint32_t line_no,
    const char* expr, uint32_t expr_len, PpScratch& scr,
    const uint32_t* gbloom, const uint32_t* mut_bloom, bool& hit_mut)
{
    uint32_t smark = scr.mark();
    uint32_t cap = 0;
    char* exp_buf = scr.alloc(4096, cap);
    PpOutBuf out{exp_buf, (cap > 0) ? (cap - 1) : 0, 0, false};
    PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, nullptr, gbloom, file_id, st.epoch};
    ectx.for_if_expr = true;
    ectx.mut_bloom = mut_bloom;
    int64_t res = 0;
    hit_mut = !pp_expand_line(ectx, line_no, expr, expr_len, out) ||
              !pp_eval_if_iterative(nullptr, &sh, exp_buf, pp_remove_paint(exp_buf, out.len), res, sh.chars);
    scr.restore(smark);
    return res;
}

// How many parentheses are open after this text, when `bal` are open before it. Extra closing ones don't
// count. With `out_close_pos` it stops at the first line end where all are closed, and says where that is.
__device__ __noinline__ int pp_scan_paren_bal(const char* s, uint32_t len, int bal, uint32_t* out_close_pos) {
    if (out_close_pos) *out_close_pos = UINT32_MAX;
    bool in_lcom = false, in_bcom = false, closed = false;
    char quote = 0;
    for (uint32_t p = 0; p < len; p++) {
        const char ch = s[p];
        if (in_bcom) { if (ch == '*' && p + 1 < len && s[p + 1] == '/') { in_bcom = false; p++; } continue; }
        if (ch == '\n' && !quote) {
            in_lcom = false;
            if (closed && bal == 0 && out_close_pos) { *out_close_pos = p + 1; return 0; }
            continue;
        }
        if (in_lcom) continue;
        if (quote) {
            if (ch == '\\' && p + 1 < len) p++;
            else if (ch == quote) quote = 0;
            continue;
        }
        if (ch == '/' && p + 1 < len && s[p + 1] == '/') { in_lcom = true; p++; }
        else if (ch == '/' && p + 1 < len && s[p + 1] == '*') { in_bcom = true; p++; }
        else if (ch == '"' || ch == '\'') quote = ch;
        else if (ch == '(') bal++;
        else if (ch == ')' && bal > 0 && --bal == 0) closed = true;
    }
    if (closed && bal == 0 && out_close_pos) *out_close_pos = len;
    return bal;
}

__device__ __noinline__ void pp_strip_comments_and_splice(
    const char* src, uint32_t slen, char* dst, uint32_t dcap, uint32_t& out_len, bool collapse_ws = false)
{
    uint32_t o = 0, i = 0;
    bool prev_ws = false;
    while (i < slen && o + 1 < dcap) {
        if (src[i] == '\\' && i + 1 < slen && src[i + 1] == '\n') { i += 2; continue; }
        if (src[i] == '/' && i + 1 < slen && src[i + 1] == '/') break;
        if (src[i] == '/' && i + 1 < slen && src[i + 1] == '*') {
            i += 2;
            if (!collapse_ws || !prev_ws) { dst[o++] = ' '; prev_ws = true; }
            while (i + 1 < slen && !(src[i] == '*' && src[i + 1] == '/')) i++;
            if (i + 1 < slen) i += 2;
            continue;
        }
        if (src[i] == '"' || src[i] == '\'') {
            prev_ws = false;
            char q = src[i]; dst[o++] = src[i++];
            while (i < slen && src[i] != q && o + 2 < dcap) {
                if (src[i] == '\\' && i + 1 < slen) {
                    if (src[i + 1] == '\n') { i += 2; continue; }
                    dst[o++] = src[i++]; dst[o++] = src[i++];
                }
                else dst[o++] = src[i++];
            }
            if (i < slen && o + 1 < dcap) dst[o++] = src[i++];
            continue;
        }
        char ch = src[i++];
        if (collapse_ws && (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n')) {
            if (!prev_ws) { dst[o++] = ' '; prev_ws = true; }
            continue;
        }
        prev_ws = false;
        dst[o++] = ch;
    }
    while (o > 0 && (dst[o - 1] == ' ' || dst[o - 1] == '\t' || dst[o - 1] == '\n')) o--;
    out_len = o;
}

// ============================================================
// Pass 0 Kernels (Run ONCE per invocation across entire VFS!)
// ============================================================
// Coalesced 16KB SMEM DFA reduction (64 threads x 256B = 16KB/block, idempotent default skip!)
__global__ void k_vfs_dfa_reduce(
    const char* __restrict__ data, uint32_t n,
    uint64_t* __restrict__ chunk_trans,
    uint32_t* __restrict__ chunk_nl,
    uint32_t num_chunks)
{
    alignas(16) __shared__ uint32_t s_buf[4096]; // 16 KB = 64 * 256 bytes
    uint32_t block_byte0 = (blockIdx.x * 64u) * VFS_DFA_CHUNK;
    uint32_t rem = (block_byte0 < n) ? (n - block_byte0) : 0u;
    if (rem > 16384u) rem = 16384u;
    uint32_t full_words = rem >> 2;
    const uint32_t* src32 = (const uint32_t*)(data + block_byte0);
    for (uint32_t w = threadIdx.x; w < full_words; w += 64u) {
        s_buf[w] = src32[w];
    }
    if (threadIdx.x == 0 && (rem & 3u)) {
        uint32_t tail = 0;
        uint32_t base = full_words << 2;
        for (uint32_t k = 0; k < (rem & 3u); k++) {
            tail |= ((uint32_t)(unsigned char)data[block_byte0 + base + k]) << (k * 8u);
        }
        s_buf[full_words] = tail;
    }
    __syncthreads();

    uint32_t cid = blockIdx.x * 64u + threadIdx.x;
    if (cid >= num_chunks) return;
    uint32_t s = cid * VFS_DFA_CHUNK;
    uint32_t len = (s + VFS_DFA_CHUNK <= n) ? VFS_DFA_CHUNK : (n - s);
    const unsigned char* chunk = (const unsigned char*)s_buf + threadIdx.x * VFS_DFA_CHUNK;
    DfaComposeOp op;
    uint64_t acc = DFA_IDENTITY;
    uint32_t nl = 0;
    bool prev_def = false;
    for (uint32_t i = 0; i < len; i++) {
        unsigned char c = chunk[i];
        if (c > '\\' || (c != '/' && c != '*' && c != '"' && c != '\'' && c != '\\' && c != '\n' && c != '\0')) {
            if (!prev_def) {
                acc = op(acc, dfa_char_trans(c));
                prev_def = true;
            }
        } else {
            acc = op(acc, dfa_char_trans(c));
            prev_def = false;
            if (c == '\n') nl++;
        }
    }
    chunk_trans[cid] = acc;
    chunk_nl[cid] = nl;
}

__device__ __forceinline__ uint32_t vfs_scan_chunk_dirs(
    const char* __restrict__ data, uint32_t n,
    uint32_t cid, uint8_t entry_st, uint32_t entry_nl,
    bool emit, uint32_t out_base,
    VfsDirEntry* __restrict__ out_dirs,
    uint32_t* __restrict__ out_keys)
{
    uint32_t s = cid * VFS_DFA_CHUNK;
    uint32_t e = s + VFS_DFA_CHUNK;
    if (e > n) e = n;

    uint8_t st = entry_st;
    uint32_t nl = entry_nl;
    uint32_t cnt = 0;

    for (uint32_t i = s; i < e; i++) {
        unsigned char c = (unsigned char)data[i];
        if (c == '#' && st == S_CODE) {
            uint32_t ls = i;
            bool ok = true;
            while (ls > 0) {
                char prev = data[ls - 1];
                if (prev == '\n' || prev == '\0') break;
                if (prev != ' ' && prev != '\t') { ok = false; break; }
                ls--;
            }
            if (ok && ls >= 2 && data[ls - 1] == '\n' && data[ls - 2] == '\\') ok = false;
            if (ok) {
                if (emit) {
                    uint32_t end_p = i + 1;
                    uint32_t end_nl = nl;
                    bool in_bcom = false, in_str = false, in_chr = false;
                    while (end_p < n && data[end_p] != '\0') {
                        char ch = data[end_p];
                        if (in_bcom) {
                            if (ch == '\n') end_nl++;
                            if (ch == '*' && end_p + 1 < n && data[end_p + 1] == '/') { in_bcom = false; end_p += 2; continue; }
                            end_p++; continue;
                        }
                        if (ch == '\\' && end_p + 1 < n && data[end_p + 1] == '\n') { end_nl++; end_p += 2; continue; }
                        if (ch == '\n') { end_nl++; end_p++; break; }
                        if (!in_str && !in_chr) {
                            if (ch == '/' && end_p + 1 < n && data[end_p + 1] == '*') { in_bcom = true; end_p += 2; continue; }
                            if (ch == '/' && end_p + 1 < n && data[end_p + 1] == '/') {
                                end_p += 2;
                                while (end_p < n && data[end_p] != '\n' && data[end_p] != '\0') {
                                    if (data[end_p] == '\\' && end_p + 1 < n && data[end_p + 1] == '\n') { end_nl++; end_p += 2; }
                                    else end_p++;
                                }
                                if (end_p < n && data[end_p] == '\n') { end_nl++; end_p++; }
                                break;
                            }
                            if (ch == '"') in_str = true;
                            else if (ch == '\'') in_chr = true;
                        } else if (in_str) {
                            if (ch == '\\' && end_p + 1 < n) { end_p += 2; continue; }
                            if (ch == '"') in_str = false;
                        } else if (in_chr) {
                            if (ch == '\\' && end_p + 1 < n) { end_p += 2; continue; }
                            if (ch == '\'') in_chr = false;
                        }
                        end_p++;
                    }
                    uint32_t idx = out_base + cnt;
                    VfsDirEntry d{};
                    d.global_start = ls;
                    d.global_hash  = i;
                    d.global_end   = end_p;
                    d.global_nl    = nl;
                    d.end_global_nl = end_nl;
                    d.resolved_fid = -1;
                    d.macro_def_id = UINT32_MAX;
                    out_dirs[idx] = d;
                    out_keys[idx] = ls;
                }
                cnt++;
            }
        }
        st = dfa_apply(dfa_char_trans(c), st);
        if (c == '\n') nl++;
    }
    return cnt;
}

__global__ void k_vfs_dir_count(
    const char* __restrict__ data, uint32_t n,
    const uint64_t* __restrict__ chunk_dfa_pre,
    const uint32_t* __restrict__ chunk_nl_pre,
    uint32_t* __restrict__ chunk_dcnt,
    uint8_t* __restrict__ chunk_st_out,
    uint32_t num_chunks)
{
    alignas(16) __shared__ uint32_t s_buf[4096]; // 16 KB = 64 * 256 bytes
    uint32_t block_byte0 = (blockIdx.x * 64u) * VFS_DFA_CHUNK;
    uint32_t rem = (block_byte0 < n) ? (n - block_byte0) : 0u;
    if (rem > 16384u) rem = 16384u;
    uint32_t full_words = rem >> 2;
    const uint32_t* src32 = (const uint32_t*)(data + block_byte0);
    for (uint32_t w = threadIdx.x; w < full_words; w += 64u) {
        s_buf[w] = src32[w];
    }
    if (threadIdx.x == 0 && (rem & 3u)) {
        uint32_t tail = 0;
        uint32_t base = full_words << 2;
        for (uint32_t k = 0; k < (rem & 3u); k++) {
            tail |= ((uint32_t)(unsigned char)data[block_byte0 + base + k]) << (k * 8u);
        }
        s_buf[full_words] = tail;
    }
    __syncthreads();

    uint32_t cid = blockIdx.x * 64u + threadIdx.x;
    if (cid >= num_chunks) return;
    uint8_t st = dfa_apply(chunk_dfa_pre[cid], S_CODE);
    chunk_st_out[cid] = st;

    uint32_t s = cid * VFS_DFA_CHUNK;
    uint32_t len = (s + VFS_DFA_CHUNK <= n) ? VFS_DFA_CHUNK : (n - s);
    // 8-byte SWAR quick-reject: ~95% of 256-byte chunks contain ZERO '#' bytes -> 0 DFA work!
    if (len == VFS_DFA_CHUNK) {
        const uint64_t* w64 = (const uint64_t*)(s_buf + threadIdx.x * 64u);
        uint64_t has_h = 0ULL;
        for (uint32_t k = 0; k < 32u; k++) {
            uint64_t x = w64[k] ^ 0x2323232323232323ULL; // '#'
            has_h |= (x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL;
        }
        if (has_h == 0ULL) {
            chunk_dcnt[cid] = 0u;
            return;
        }
    }
    const unsigned char* chunk = (const unsigned char*)s_buf + threadIdx.x * VFS_DFA_CHUNK;
    uint32_t cnt = 0;
    for (uint32_t off = 0; off < len; off++) {
        unsigned char c = chunk[off];
        if (c == '#' && st == S_CODE) {
            uint32_t ls = s + off;
            bool ok = true;
            while (ls > 0) {
                char prev = (ls > s) ? (char)chunk[ls - 1u - s] : data[ls - 1u];
                if (prev == '\n' || prev == '\0') break;
                if (prev != ' ' && prev != '\t') { ok = false; break; }
                ls--;
            }
            if (ok && ls >= 2 && data[ls - 1] == '\n' && data[ls - 2] == '\\') ok = false;
            if (ok) cnt++;
        }
        st = dfa_apply(dfa_char_trans(c), st);
    }
    chunk_dcnt[cid] = cnt;
}

__global__ void k_vfs_dir_emit(
    const char* __restrict__ data, uint32_t n,
    const uint64_t* __restrict__ chunk_dfa_pre,
    const uint32_t* __restrict__ chunk_nl_pre,
    const uint32_t* __restrict__ chunk_dcnt,
    const uint32_t* __restrict__ chunk_doff,
    uint32_t num_chunks,
    VfsDirEntry* __restrict__ out_dirs,
    uint32_t* __restrict__ out_keys)
{
    uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= num_chunks || chunk_dcnt[cid] == 0u) return; // Skip ~95% of chunks in 1 instruction!
    uint8_t st = dfa_apply(chunk_dfa_pre[cid], S_CODE);
    vfs_scan_chunk_dirs(data, n, cid, st, chunk_nl_pre[cid], true, chunk_doff[cid], out_dirs, out_keys);
}

__global__ void k_vfs_map_file_dirs(
    const VfsFileEntry* __restrict__ files, uint32_t num_files,
    const uint32_t* __restrict__ dir_keys, uint32_t total_dirs,
    const uint32_t* __restrict__ chunk_nl_pre,
    const char* __restrict__ data,
    uint32_t* __restrict__ file_dir_start,
    uint32_t* __restrict__ file_dir_end,
    uint32_t* __restrict__ file_base_nl)
{
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_files) return;
    uint32_t lo_off = files[fid].data_off;
    uint32_t hi_off = lo_off + files[fid].data_len;

    uint32_t l = 0, r = total_dirs;
    while (l < r) { uint32_t m = (l + r) >> 1; if (dir_keys[m] < lo_off) l = m + 1; else r = m; }
    uint32_t ds = l;
    r = total_dirs;
    while (l < r) { uint32_t m = (l + r) >> 1; if (dir_keys[m] < hi_off) l = m + 1; else r = m; }
    file_dir_start[fid] = ds;
    file_dir_end[fid]   = l;

    uint32_t cid = lo_off / VFS_DFA_CHUNK;
    uint32_t nl = chunk_nl_pre[cid];
    for (uint32_t i = cid * VFS_DFA_CHUNK; i < lo_off; i++) if (data[i] == '\n') nl++;
    file_base_nl[fid] = nl;
}

__global__ void k_vfs_dir_owner(
    const VfsFileEntry* __restrict__ files, uint32_t num_files,
    const uint32_t* __restrict__ dir_keys, uint32_t total_dirs,
    int32_t* __restrict__ dir_owner_fid)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    uint32_t key = dir_keys[did];
    uint32_t l = 0, r = num_files;
    while (l < r) {
        uint32_t m = (l + r) >> 1;
        if (files[m].data_off + files[m].data_len <= key) l = m + 1;
        else r = m;
    }
    int32_t fid = -1;
    if (l < num_files && key >= files[l].data_off && key < files[l].data_off + files[l].data_len) {
        fid = (int32_t)l;
    }
    dir_owner_fid[did] = fid;
}

// Parse one #define line into the shared VfsMacroDef pool (stack-lean, thread-safe!)
__device__ __noinline__ uint32_t vfs_parse_define_shared(
    const char* raw, uint32_t rlen,
    VfsMacroDef* d_defs, uint32_t* d_num_defs, uint32_t max_defs,
    VfsMacroParam* d_params, uint32_t* d_num_params, uint32_t max_params,
    char* d_text, uint32_t* d_text_used, uint32_t max_text,
    uint32_t* d_global_macro_bloom)
{
    // Fast-path: 92% of #defines have no '/' or '\' -> parse directly out of `raw` (ZERO local stack copy!)
    bool need_strip = false;
    for (uint32_t i = 0; i < rlen; i++) {
        char ch = raw[i];
        if (ch == '/' || ch == '\\') { need_strip = true; break; }
    }
    const char* clean = raw;
    uint32_t clen = rlen;
    uint32_t tmp_dtext_off = UINT32_MAX;
    char small_clean[256];
    if (!need_strip) {
        while (clen > 0 && (clean[clen - 1] == ' ' || clean[clen - 1] == '\t' || clean[clen - 1] == '\n' || clean[clen - 1] == '\r')) clen--;
    } else {
        char* dst = small_clean;
        uint32_t dcap = sizeof(small_clean);
        if (rlen + 16 > dcap) {
            uint32_t tmp_off = atomicAdd(d_text_used, rlen + 16);
            if (tmp_off + rlen + 16 <= max_text) {
                dst = d_text + tmp_off;
                dcap = rlen + 16;
                tmp_dtext_off = tmp_off;
            }
        }
        pp_strip_comments_and_splice(raw, rlen, dst, dcap, clen, true);
        clean = dst;
    }

    uint32_t p = 0;
    while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
    if (p >= clen || !is_ident_start_ch((unsigned char)clean[p])) return UINT32_MAX;
    uint32_t ns = p;
    while (p < clen && is_ident_cont_ch((unsigned char)clean[p])) p++;
    uint32_t nlen = p - ns;
    if (nlen == 7u && dev_streq_cstr(clean + ns, 7u, "defined")) return UINT32_MAX;

    int16_t num_params = -1;
    uint8_t is_variadic = 0, has_named_va = 0;
    int pcnt = 0;
    uint32_t params_txt_bytes = 0;
    uint32_t plist_start = p;

    // Pass A over param list: count params & text bytes with ZERO local stack arrays!
    if (p < clen && clean[p] == '(') {
        num_params = 0;
        bool closed = false, comma = false;
        p++;
        while (p < clen) {
            while (p < clen && is_space_ch((unsigned char)clean[p])) p++;
            if (p < clen && clean[p] == ')' && !comma) { p++; closed = true; break; }
            uint32_t ps = p;
            while (p < clen && is_ident_cont_ch((unsigned char)clean[p])) p++;
            const uint32_t pl = p - ps;
            if (pl && is_digit_ch((unsigned char)clean[ps])) return UINT32_MAX;
            while (p < clen && is_space_ch((unsigned char)clean[p])) p++;
            const bool dots = p + 2 < clen && clean[p] == '.' && clean[p+1] == '.' && clean[p+2] == '.';
            if (!pl && !dots) return UINT32_MAX;
            if (pl) { params_txt_bytes += pl + 1u; pcnt++; }
            if (dots) { is_variadic = 1; has_named_va = pl != 0; p += 3; }
            else num_params++;
            while (p < clen && is_space_ch((unsigned char)clean[p])) p++;
            comma = p < clen && clean[p] == ',' && !dots;
            if (comma) { p++; continue; }
            if (p < clen && clean[p] == ')') { p++; closed = true; }
            break;
        }
        if (!closed || pcnt > (int)PP_MAX_PARAMS) return UINT32_MAX;
    }

    while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
    uint32_t blen = (p < clen) ? (clen - p) : 0;

    // ## must have a token on both sides.
    if (blen >= 2u && ((clean[p] == '#' && clean[p + 1] == '#') || (clean[clen - 1] == '#' && clean[clen - 2] == '#'))) return UINT32_MAX;

    uint32_t def_id = atomicAdd(d_num_defs, 1u);
    if (def_id >= max_defs) return UINT32_MAX; // the host sees the count and raises the limit

    bool reuse_body = (tmp_dtext_off != UINT32_MAX && blen > 0);
    uint32_t total_txt = (nlen + 1u) + ((blen > 0 && !reuse_body) ? (blen + 1u) : 0u) + params_txt_bytes;
    uint32_t tbase = atomicAdd(d_text_used, total_txt);
    uint32_t tcur = tbase;
    bool txt_ok = (tbase + total_txt <= max_text);

    auto copy_txt = [&](const char* src, uint32_t l) -> uint32_t {
        if (!txt_ok) return 0u;
        uint32_t off = tcur;
        for (uint32_t i = 0; i < l; i++) d_text[off + i] = src[i];
        d_text[off + l] = '\0';
        tcur += l + 1u;
        return off;
    };

    uint64_t nh = fnv1a_hash(clean + ns, nlen);
    VfsMacroDef d{};
    d.name_hash    = nh;
    d.name_off     = copy_txt(clean + ns, nlen);
    d.name_len     = nlen;
    if (reuse_body) {
        d_text[tmp_dtext_off + clen] = '\0';
        d.body_off = tmp_dtext_off + p;
    } else {
        d.body_off = (blen > 0) ? copy_txt(clean + p, blen) : 0u;
    }
    d.body_len     = blen;
    d.num_params   = num_params;
    d.is_variadic  = is_variadic;
    d.has_named_va = has_named_va;
    d.flags        = (num_params < 0 && blen == 0) ? VMD_EMPTY : 0;

    // Pass B over param list (only when pcnt > 0): emit directly into d_params!
    if (pcnt > 0) {
        uint32_t pstart = atomicAdd(d_num_params, (uint32_t)pcnt);
        if (pstart + (uint32_t)pcnt <= max_params) {
            d.param_start = pstart;
            uint32_t q = plist_start + 1u;
            int k = 0;
            while (q < clen && k < pcnt) {
                while (q < clen && (clean[q] == ' ' || clean[q] == '\t')) q++;
                if (q < clen && clean[q] == ')') break;
                if (q + 2 < clen && clean[q] == '.' && clean[q+1] == '.' && clean[q+2] == '.') break;
                if (q < clen && is_ident_start_ch((unsigned char)clean[q])) {
                    uint32_t ps = q;
                    while (q < clen && is_ident_cont_ch((unsigned char)clean[q])) q++;
                    uint32_t pl = q - ps;
                    d_params[pstart + k] = {fnv1a_hash(clean + ps, pl), copy_txt(clean + ps, pl), pl};
                    k++;
                    while (q < clen && (clean[q] == ' ' || clean[q] == '\t')) q++;
                    if (q + 2 < clen && clean[q] == '.' && clean[q+1] == '.' && clean[q+2] == '.') break;
                }
                while (q < clen && (clean[q] == ' ' || clean[q] == '\t')) q++;
                if (q < clen && clean[q] == ',') { q++; continue; }
                break;
            }
        }
    }
    d_defs[def_id] = d;
    bloom_set_atomic(d_global_macro_bloom, PP_GBLOOM_MASK, nh);
    return def_id;
}

// Parallel Pass 0b: Pre-decode EVERY directive across the entire VFS in parallel!
__global__ void k_vfs_predecode_dirs(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    VfsMacroDef* __restrict__ d_defs, uint32_t* d_num_defs, uint32_t max_defs,
    VfsMacroParam* __restrict__ d_params, uint32_t* d_num_params, uint32_t max_params,
    char* __restrict__ d_text, uint32_t* d_text_used, uint32_t max_text,
    uint32_t* __restrict__ d_global_macro_bloom,
    uint32_t* __restrict__ d_global_undef_bloom)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;

    VfsDirEntry& d = d_dirs[did];
    int32_t fid = d_owner_fid[did];
    const char* data = vfs.d_data;
    uint32_t file_end = (fid >= 0) ? (vfs.d_files[fid].data_off + vfs.d_files[fid].data_len) : vfs.data_size;
    uint32_t g_end = (d.global_end > file_end) ? file_end : d.global_end;

    uint32_t dp = d.global_hash + 1;
    while (dp < g_end && (data[dp] == ' ' || data[dp] == '\t')) dp++;
    uint32_t kw_s = dp;
    while (dp < g_end && is_ident_cont_ch((unsigned char)data[dp])) dp++;
    uint32_t kw_l = dp - kw_s;
    uint32_t rest_s = dp, rest_e = g_end;
    if (rest_e > rest_s && data[rest_e - 1] == '\n') rest_e--;
    uint32_t rlen = (rest_e > rest_s) ? (rest_e - rest_s) : 0;

    if (kw_l == 6 && dev_streq_cstr(data + kw_s, 6, "define")) {
        d.kind = DIR_DEFINE;
        uint32_t did_m = vfs_parse_define_shared(
            data + rest_s, rlen,
            d_defs, d_num_defs, max_defs,
            d_params, d_num_params, max_params,
            d_text, d_text_used, max_text,
            d_global_macro_bloom);
        d.macro_def_id = did_m;
        if (did_m != UINT32_MAX) d.arg_hash = d_defs[did_m].name_hash;
    } else if (kw_l == 5 && dev_streq_cstr(data + kw_s, 5, "undef")) {
        d.kind = DIR_UNDEF;
        uint32_t k = rest_s;
        while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
        uint32_t ns = k;
        while (k < rest_e && is_ident_cont_ch((unsigned char)data[k])) k++;
        if (k > ns && !is_digit_ch((unsigned char)data[ns])) {
            d.arg_off  = ns;
            d.arg_len  = k - ns;
            d.arg_hash = fnv1a_hash(data + ns, k - ns);
            bloom_set_atomic(d_global_undef_bloom, PP_UBLOOM_MASK, d.arg_hash);
        } else d.kind = DIR_BAD;
    } else if (kw_l == 5 && dev_streq_cstr(data + kw_s, 5, "ifdef")) {
        d.kind = DIR_IFDEF;
        uint32_t k = rest_s;
        while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
        uint32_t ns = k;
        while (k < rest_e && is_ident_cont_ch((unsigned char)data[k])) k++;
        if (k > ns) { d.arg_off = ns; d.arg_len = k - ns; d.arg_hash = fnv1a_hash(data + ns, k - ns); }
    } else if (kw_l == 6 && dev_streq_cstr(data + kw_s, 6, "ifndef")) {
        d.kind = DIR_IFNDEF;
        uint32_t k = rest_s;
        while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
        uint32_t ns = k;
        while (k < rest_e && is_ident_cont_ch((unsigned char)data[k])) k++;
        if (k > ns) { d.arg_off = ns; d.arg_len = k - ns; d.arg_hash = fnv1a_hash(data + ns, k - ns); }
    } else if (kw_l == 2 && dev_streq_cstr(data + kw_s, 2, "if")) {
        d.kind = DIR_IF;
        // Fast-fold simple `#if 0`, `#if 1`, `#if defined(X)`, `#if !defined(X)`!
        char cl[256]; uint32_t cln = 0;
        if (rlen < 240) {
            pp_strip_comments_and_splice(data + rest_s, rlen, cl, sizeof(cl), cln);
            uint32_t k = 0; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
            if (cln - k == 1 && cl[k] == '0') { d.kind = DIR_IF_0; return; }
            if (cln - k == 1 && cl[k] == '1') { d.kind = DIR_IF_1; return; }
            bool neg = false;
            if (k < cln && cl[k] == '!') { neg = true; k++; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++; }
            if (cln - k >= 8 && dev_streq_cstr(cl + k, 7, "defined") &&
                !is_ident_cont_ch((unsigned char)cl[k + 7])) {
                k += 7;
                while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
                bool par = false;
                if (k < cln && cl[k] == '(') { par = true; k++; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++; }
                uint32_t ns = k;
                while (k < cln && is_ident_cont_ch((unsigned char)cl[k])) k++;
                uint32_t ne = k;
                if (par) { while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++; if (k < cln && cl[k] == ')') k++; }
                while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
                if (k == cln && ne > ns) {
                    // Locate exact identifier substring in raw vfs.d_data (if simple)
                    uint32_t rk = rest_s;
                    while (rk + (ne - ns) <= rest_e) {
                        if (dev_streq(data + rk, ne - ns, cl + ns, ne - ns) &&
                            (rk == rest_s || !is_ident_cont_ch((unsigned char)data[rk - 1])) &&
                            (rk + (ne - ns) == rest_e || !is_ident_cont_ch((unsigned char)data[rk + (ne - ns)]))) {
                            d.kind = neg ? DIR_IFNDEF : DIR_IFDEF;
                            d.arg_off  = rk;
                            d.arg_len  = ne - ns;
                            d.arg_hash = fnv1a_hash(data + rk, ne - ns);
                            break;
                        }
                        rk++;
                    }
                }
            }
        }
        if (d.kind == DIR_IF) {
            bool clean_expr = true;
            for (uint32_t q = rest_s; q < rest_e; q++) {
                if (data[q] == '/' || data[q] == '\\') { clean_expr = false; break; }
            }
            d._pad[0] = clean_expr ? 1 : 0;
            d.arg_off = rest_s;
            d.arg_len = rlen;
        }
    } else if (kw_l == 4 && dev_streq_cstr(data + kw_s, 4, "elif")) {
        d.kind = DIR_ELIF;
        bool clean_expr = true;
        for (uint32_t q = rest_s; q < rest_e; q++) {
            if (data[q] == '/' || data[q] == '\\') { clean_expr = false; break; }
        }
        if (clean_expr) {
            uint32_t k = rest_s;
            while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
            uint32_t ke = rest_e;
            while (ke > k && (data[ke - 1] == ' ' || data[ke - 1] == '\t' || data[ke - 1] == '\r')) ke--;
            if (ke - k == 1 && data[k] == '0') { d.kind = DIR_ELIF_0; return; }
            if (ke - k == 1 && data[k] == '1') { d.kind = DIR_ELIF_1; return; }
        }
        d._pad[0] = clean_expr ? 1 : 0;
        d.arg_off = rest_s;
        d.arg_len = rlen;
    } else if (kw_l == 4 && dev_streq_cstr(data + kw_s, 4, "else")) {
        d.kind = DIR_ELSE;
    } else if (kw_l == 5 && dev_streq_cstr(data + kw_s, 5, "endif")) {
        d.kind = DIR_ENDIF;
    } else if ((kw_l == 7 && dev_streq_cstr(data + kw_s, 7, "include")) ||
               (kw_l == 12 && dev_streq_cstr(data + kw_s, 12, "include_next"))) {
        bool is_next = (kw_l == 12);
        d.kind = is_next ? DIR_INCLUDE_NEXT : DIR_INCLUDE;
        char cl[384]; uint32_t cln = 0;
        pp_strip_comments_and_splice(data + rest_s, rlen, cl, sizeof(cl), cln);
        uint32_t k = 0; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
        if (k < cln && (cl[k] == '"' || cl[k] == '<')) {
            bool quoted = (cl[k] == '"');
            char close = quoted ? '"' : '>';
            uint32_t e = k + 1;
            while (e < cln && cl[e] != close) e++;
            if (e > k + 1 && e < cln) {
                d.resolved_fid = vfs_resolve_include(vfs, fid, cl + k + 1, e - (k + 1), quoted, is_next, -1); // -2: by each file, like a macro
            } else {
                d.resolved_fid = -1;
            }
        } else {
            d.resolved_fid = -2; // computed `#include MACRO`
        }
        d.arg_off = rest_s;
        d.arg_len = rlen;
    } else if ((kw_l == 4 && dev_streq_cstr(data + kw_s, 4, "line")) || (kw_l > 0 && is_digit_ch((unsigned char)data[kw_s]))) {
        d.kind = DIR_LINE;
        if (kw_l != 4 || is_digit_ch((unsigned char)data[kw_s])) { rest_s = kw_s; rlen = rest_e - rest_s; } // # 12 "file"
        d.arg_off = rest_s;
        d.arg_len = rlen;
    } else if ((kw_l == 5 && dev_streq_cstr(data + kw_s, 5, "error")) || (kw_l == 7 && dev_streq_cstr(data + kw_s, 7, "warning"))) {
        d.kind = kw_l == 5 ? DIR_ERROR : DIR_WARNING;
        d.arg_off = rest_s;
        d.arg_len = rlen;
    } else if (kw_l == 0 ? pp_skip_gap(data, g_end, kw_s) < rest_e
                         : !((kw_l == 6 && dev_streq_cstr(data + kw_s, 6, "pragma")) || (kw_l == 5 && dev_streq_cstr(data + kw_s, 5, "ident")) ||
                             (kw_l == 4 && dev_streq_cstr(data + kw_s, 4, "sccs")))) {
        d.kind = DIR_BAD;
    } else if (kw_l == 6 && dev_streq_cstr(data + kw_s, 6, "pragma")) {
        char cl[128]; uint32_t cln = 0;
        pp_strip_comments_and_splice(data + rest_s, rlen, cl, sizeof(cl), cln);
        uint32_t k = 0; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
        if (cln - k >= 4 && dev_streq_cstr(cl + k, 4, "once")) d.kind = DIR_PRAGMA_ONCE;
        else if (cln - k >= 4 && dev_streq_cstr(cl + k, 4, "pack") &&
                 (cln - k == 4 || !is_ident_cont_ch((unsigned char)cl[k + 4]))) d.kind = DIR_PRAGMA_PACK;
        else if ((cln - k >= 5 && dev_streq_cstr(cl + k, 5, "weak ")) || (cln - k >= 17 && dev_streq_cstr(cl + k, 17, "redefine_extname ")) ||
                 (cln - k >= 10 && dev_streq_cstr(cl + k, 10, "push_macro")) || (cln - k >= 9 && dev_streq_cstr(cl + k, 9, "pop_macro")) ||
                 (cln - k >= 9 && dev_streq_cstr(cl + k, 9, "GCC error"))) d.kind = DIR_BAD; // they change the program, unlike the ones that are ignored
    }
}

// Parse CLI -D predefs into shared VfsMacroDef pool (single thread, <0.05ms)
__global__ void k_vfs_parse_predefs(
    const char* __restrict__ d_predefs, uint32_t predefs_len,
    VfsMacroDef* __restrict__ d_defs, uint32_t* d_num_defs, uint32_t max_defs,
    VfsMacroParam* __restrict__ d_params, uint32_t* d_num_params, uint32_t max_params,
    char* __restrict__ d_text, uint32_t* d_text_used, uint32_t max_text,
    uint32_t* __restrict__ d_global_macro_bloom,
    uint32_t* __restrict__ d_predef_ids, uint32_t* d_num_predefs, uint32_t max_predefs)
{
    uint32_t cnt = 0;
    uint32_t p = 0;
    while (p < predefs_len) {
        uint32_t ls = p;
        while (p < predefs_len && d_predefs[p] != '\n') p++;
        uint32_t le = p;
        if (p < predefs_len) p++;
        if (le - ls > 8 && dev_streq_cstr(d_predefs + ls, 8, "#define ")) {
            uint32_t id = vfs_parse_define_shared(
                d_predefs + ls + 8, le - ls - 8,
                d_defs, d_num_defs, max_defs,
                d_params, d_num_params, max_params,
                d_text, d_text_used, max_text,
                d_global_macro_bloom);
            if (id != UINT32_MAX && cnt < max_predefs) d_predef_ids[cnt++] = id;
        }
    }
    *d_num_predefs = cnt;
}

// Classify VMD_SIMPLE_LIT, VMD_HAS_HASH, VMD_FUNC_NO_RESCAN, VMD_FUNC_CONST, VMD_PASTE_SUFFIX + heavy macro Bloom + VfsNrSeg templates!
__global__ void k_vfs_classify_macros(
    VfsMacroDef* __restrict__ d_defs, uint32_t num_defs,
    const VfsMacroParam* __restrict__ d_params,
    const char* __restrict__ d_text,
    const uint32_t* __restrict__ d_global_macro_bloom,
    uint32_t* __restrict__ d_heavy_bloom,
    VfsNrSeg* __restrict__ d_nr_segs = nullptr,
    uint32_t* __restrict__ d_num_nr_segs = nullptr,
    uint32_t max_nr_segs = 0u,
    uint32_t* __restrict__ d_sheavy_bloom = nullptr)
{
    uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= num_defs) return;
    VfsMacroDef& m = d_defs[id];
    if (m.body_len == 0) {
        if (m.num_params >= 0) m.flags |= VMD_FUNC_NO_RESCAN | VMD_FUNC_CONST;
        return;
    }
    const char* b = d_text + m.body_off;
    uint32_t bl = m.body_len;
    bool has_hash = false;
    bool simple = (m.num_params < 0);
    bool func_nr = (m.num_params >= 0);
    bool uses_param = false;
    bool is_repeater = false;
    uint64_t call_h[4] = {0, 0, 0, 0};
    int n_call_h = 0;
    int tot_p = (m.num_params >= 0) ? (m.num_params + (m.has_named_va ? 1 : 0)) : 0;

    uint32_t i = 0;
    while (i < bl) {
        if (!simple && !func_nr && bl >= 384u) {
            if (!has_hash) {
                while (i < bl) {
                    if (b[i] == '#' || (b[i] == '_' && m.is_variadic && i + 10u <= bl && dev_streq_cstr(b + i, 10u, "__VA_OPT__"))) { has_hash = true; break; }
                    i++;
                }
            }
            break;
        }
        unsigned char c = (unsigned char)b[i];
        if (c == '#') { has_hash = true; simple = false; func_nr = false; i++; continue; }
        if (c == '\\' || (c == '/' && i + 1 < bl && (b[i+1] == '/' || b[i+1] == '*'))) {
            simple = false; func_nr = false; i++; continue;
        }
        if (c == '"' || c == '\'') {
            char q = (char)c; i++;
            while (i < bl && b[i] != q) { if (b[i] == '\\' && i + 1 < bl) i += 2; else i++; }
            if (i < bl) i++;
            continue;
        }
        if (is_digit_ch(c)) {
            bool hex = (c == '0' && i + 1 < bl && (b[i + 1] == 'x' || b[i + 1] == 'X'));
            i++;
            while (i < bl) {
                unsigned char nc = (unsigned char)b[i];
                if (is_ident_cont_ch(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        i++;
                        if (i < bl && (b[i] == '+' || b[i] == '-')) i++;
                        continue;
                    }
                    i++;
                } else break;
            }
            continue;
        }
        if (is_ident_start_ch(c)) {
            uint64_t h = 14695981039346656037ULL;
            h ^= c; h *= 1099511628211ULL;
            uint32_t j = i + 1;
            while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                h ^= (unsigned char)b[j++]; h *= 1099511628211ULL;
            }
            uint32_t ilen = j - i;
            bool is_spec = pp_is_special_builtin(b + i, ilen);
            bool in_gb = bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, h);
            // Handled where # and ## are.
            if (m.is_variadic && ilen == 10u && dev_streq_cstr(b + i, 10u, "__VA_OPT__")) { has_hash = true; func_nr = false; uses_param = true; }
            if (simple && (is_spec || in_gb)) {
                simple = false;
            }
            if (m.num_params >= 0) {
                bool is_param = false;
                if (func_nr || !is_repeater) {
                    is_param = (m.is_variadic && !m.has_named_va && ilen == 11 && dev_streq_cstr(b + i, 11, "__VA_ARGS__"));
                    for (int k = 0; !is_param && k < tot_p; k++) {
                        const VfsMacroParam& pr = d_params[m.param_start + k];
                        if (pr.hash == h && pr.len == ilen && dev_streq(d_text + pr.off, pr.len, b + i, ilen)) {
                            is_param = true;
                        }
                    }
                }
                if (is_param) {
                    uses_param = true;
                    uint32_t q = j;
                    while (q < bl && (b[q] == ' ' || b[q] == '\t')) q++;
                    if (q < bl && b[q] == '(') func_nr = false;
                    // The next argument can start with the "(" of a call: `f args`, as in CALL(NAME, (1, 2)).
                    if (q < bl && is_ident_start_ch((unsigned char)b[q])) {
                        uint32_t e = q + 1u;
                        while (e < bl && is_ident_cont_ch((unsigned char)b[e])) e++;
                        if (m.is_variadic && e - q == 11u && dev_streq_cstr(b + q, 11u, "__VA_ARGS__")) func_nr = false;
                        for (int k = 0; func_nr && k < tot_p; k++) {
                            const VfsMacroParam& pr = d_params[m.param_start + k];
                            if (dev_streq(d_text + pr.off, pr.len, b + q, e - q)) func_nr = false;
                        }
                    }
                } else {
                    if (is_spec || in_gb) {
                        func_nr = false;
                        // Detect multiplicative/repeater macros (e.g. CORE4 -> 2x CORE2, LUT8 -> 2x LUT4, UNI -> 3x FIELD_PREP)!
                        if (!is_repeater && in_gb) {
                            uint32_t q = j;
                            while (q < bl && (b[q] == ' ' || b[q] == '\t')) q++;
                            if (q < bl && b[q] == '(') {
                                bool seen = false;
                                for (int k = 0; k < n_call_h; k++) if (call_h[k] == h) { seen = true; break; }
                                if (seen) is_repeater = true;
                                else if (n_call_h < 4) call_h[n_call_h++] = h;
                            }
                        }
                    }
                }
            }
            i = j; continue;
        }
        i++;
    }
    if (simple) {
        m.flags |= VMD_SIMPLE_LIT;
        // Detect trimmed literal "1" for Linux kconfig IS_ENABLED/IS_BUILTIN fast-path
        {
            uint32_t bs = 0, be = bl;
            while (bs < be && is_space_ch((unsigned char)b[bs])) bs++;
            while (be > bs && is_space_ch((unsigned char)b[be - 1])) be--;
            if (be - bs == 1u && b[bs] == '1') m.extra_flags |= VMDX_IS_LIT_ONE;
        }
        // Pre-parse single (optionally parenthesized) integer literal -> VMD_SIMPLE_INT + simple_int_val!
        PpIfVal sv{0, false};
        if (pp_parse_simple_int_lit(b, bl, sv)) {
            m.flags |= VMD_SIMPLE_INT;
            m.simple_int_val = sv.val;
            if (sv.is_u) m.extra_flags |= VMDX_INT_UNSIGNED;
        }
    }
    if (has_hash) m.flags |= VMD_HAS_HASH;
    if (m.num_params < 0 && !simple && !has_hash && bl > 0) {
        uint32_t bs = 0, be = bl;
        while (bs < be && is_space_ch((unsigned char)b[bs])) bs++;
        while (be > bs && is_space_ch((unsigned char)b[be - 1])) be--;
        if (bs < be && is_ident_start_ch((unsigned char)b[bs])) {
            uint32_t q = bs + 1u;
            while (q < be && is_ident_cont_ch((unsigned char)b[q])) q++;
            if (q == be) m.extra_flags |= VMDX_SINGLE_IDENT;
        }
    }
    if (func_nr) {
        m.flags |= VMD_FUNC_NO_RESCAN;
        if (!uses_param) {
            m.flags |= VMD_FUNC_CONST;
            PpIfVal sv{0, false};
            if (pp_parse_simple_int_lit(b, bl, sv)) {
                m.simple_int_val = sv.val;
                m.extra_flags |= VMDX_FUNC_CONST_INT;
                if (sv.is_u) m.extra_flags |= VMDX_INT_UNSIGNED;
            }
        } else if (!m.is_variadic && m.num_params >= 1 && m.num_params <= 8 && bl >= 1u && bl <= 1024u) {
            // Detect VMDX_PAREN_ARG: trimmed body is literally `param_k` or `(param_k)` (e.g. AV_LE2NEC(s, x) -> (x)!)
            if (bl < 64u) {
                uint32_t ps = 0, pe = bl;
                while (ps < pe && is_space_ch((unsigned char)b[ps])) ps++;
                while (pe > ps && is_space_ch((unsigned char)b[pe - 1])) pe--;
                bool has_par = false;
                if (pe - ps >= 3u && b[ps] == '(' && b[pe - 1] == ')') {
                    has_par = true; ps++; pe--;
                    while (ps < pe && is_space_ch((unsigned char)b[ps])) ps++;
                    while (pe > ps && is_space_ch((unsigned char)b[pe - 1])) pe--;
                }
                if (ps < pe && is_ident_start_ch((unsigned char)b[ps])) {
                    uint32_t q = ps + 1u;
                    while (q < pe && is_ident_cont_ch((unsigned char)b[q])) q++;
                    if (q == pe) {
                        uint32_t il = pe - ps;
                        uint64_t ih = fnv1a_hash(b + ps, il);
                        for (int k = 0; k < tot_p; k++) {
                            const VfsMacroParam& pr = d_params[m.param_start + k];
                            if (pr.hash == ih && pr.len == il && dev_streq(d_text + pr.off, pr.len, b + ps, il)) {
                                m.extra_flags |= VMDX_PAREN_ARG;
                                m.paste_sfx_off = (uint8_t)k;
                                m.paste_sfx_len = has_par ? 1u : 0u;
                                break;
                            }
                        }
                    }
                }
            }
            if (d_nr_segs && d_num_nr_segs && bl >= 3u) {
            // Pre-compile literal+param template segments so Pass 2 expands xda_le/xda_be/ENTRY in bulk 4B puts!
            VfsNrSeg segs[48];
            uint32_t nsegs = 0;
            uint32_t lit_s = 0;
            uint32_t p = 0;
            bool ok_seg = true;
            while (p < bl) {
                unsigned char c = (unsigned char)b[p];
                if (c == '"' || c == '\'') {
                    char q = (char)c; p++;
                    while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                    if (p < bl) p++;
                    continue;
                }
                if (is_digit_ch(c)) {
                    bool hex = (c == '0' && p + 1 < bl && (b[p + 1] == 'x' || b[p + 1] == 'X'));
                    p++;
                    while (p < bl) {
                        unsigned char nc = (unsigned char)b[p];
                        if (is_ident_cont_ch(nc) || nc == '.') {
                            if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                                p++;
                                if (p < bl && (b[p] == '+' || b[p] == '-')) p++;
                                continue;
                            }
                            p++;
                        } else break;
                    }
                    continue;
                }
                if (is_ident_start_ch(c)) {
                    uint64_t h = 14695981039346656037ULL;
                    h ^= c; h *= 1099511628211ULL;
                    uint32_t j = p + 1;
                    while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                        h ^= (unsigned char)b[j++]; h *= 1099511628211ULL;
                    }
                    uint32_t ilen = j - p;
                    int pidx = -1;
                    for (int k = 0; k < tot_p; k++) {
                        const VfsMacroParam& pr = d_params[m.param_start + k];
                        if (pr.hash == h && pr.len == ilen && dev_streq(d_text + pr.off, pr.len, b + p, ilen)) {
                            pidx = k; break;
                        }
                    }
                    if (pidx >= 0) {
                        if (nsegs >= 47u) { ok_seg = false; break; }
                        segs[nsegs++] = {(uint16_t)lit_s, (uint16_t)(p - lit_s), (int16_t)pidx, 0u};
                        lit_s = j;
                    }
                    p = j; continue;
                }
                p++;
            }
            if (ok_seg && nsegs > 0) {
                if (lit_s < bl) segs[nsegs++] = {(uint16_t)lit_s, (uint16_t)(bl - lit_s), (int16_t)-1, 0u};
                uint32_t soff = atomicAdd(d_num_nr_segs, nsegs);
                if (soff + nsegs <= max_nr_segs) {
                    for (uint32_t s = 0; s < nsegs; s++) d_nr_segs[soff + s] = segs[s];
                    m.nr_seg_off = soff;
                    m.nr_seg_cnt = (uint16_t)nsegs;
                }
            }
            }
        }
    }
    if (d_heavy_bloom && (is_repeater ||
                          (m.num_params >= 0 && !func_nr && bl >= 140u) ||
                          (m.num_params >= 5 && !func_nr && bl >= 48u) ||
                          (m.num_params >= 0 && bl >= 384u) ||
                          (m.num_params < 0 && !simple && bl >= 384u))) {
        bloom_set_atomic(d_heavy_bloom, PP_HBLOOM_MASK, m.name_hash);
    }
    if (d_sheavy_bloom && ((m.num_params >= 3 && !func_nr && bl >= 380u) ||
                           (m.num_params >= 0 && !func_nr && bl >= 512u) ||
                           (m.num_params < 0 && !simple && bl >= 1024u))) {
        bloom_set_atomic(d_sheavy_bloom, PP_HBLOOM_MASK, m.name_hash);
    }

    // Detect VMDX_SIMPLE_PASTE: 1-param template with single `PFX##P` or `P##SFX` and ZERO other macros/params!
    // (Crushes FFmpeg mov_chan.c `ID(_0) {.id = c_##_0}` & Linux `X86_FEATURE_##x` / `CONFIG_##x`!)
    if (has_hash && m.num_params == 1 && !m.is_variadic && bl > 2u && bl < 128u && m.nr_seg_cnt == 0u) {
        const VfsMacroParam& pr = d_params[m.param_start];
        int hh_cnt = 0;
        uint32_t hh_pos = 0u;
        bool bad_sp = false;
        for (uint32_t p = 0; p < bl && !bad_sp; ) {
            unsigned char ch = (unsigned char)b[p];
            if (ch == '"' || ch == '\'') {
                char q = (char)ch; p++;
                while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                if (p < bl) p++;
                continue;
            }
            if (ch == '\\' || (ch == '/' && p + 1 < bl && (b[p + 1] == '/' || b[p + 1] == '*'))) {
                bad_sp = true; break;
            }
            if (ch == '#') {
                if (p + 1 < bl && b[p + 1] == '#') {
                    hh_pos = p; hh_cnt++; p += 2;
                    if (hh_cnt > 1) { bad_sp = true; break; }
                    continue;
                }
                bad_sp = true; break;
            }
            p++;
        }
        if (!bad_sp && hh_cnt == 1) {
            uint32_t le = hh_pos;
            while (le > 0 && (b[le - 1] == ' ' || b[le - 1] == '\t')) le--;
            uint32_t ls = le;
            while (ls > 0 && is_ident_cont_ch((unsigned char)b[ls - 1])) ls--;
            uint32_t rs = hh_pos + 2u;
            while (rs < bl && (b[rs] == ' ' || b[rs] == '\t')) rs++;
            uint32_t re = rs;
            while (re < bl && is_ident_cont_ch((unsigned char)b[re])) re++;
            uint32_t ll = le - ls, rl = re - rs;
            bool l_is_p = (ll == pr.len && dev_streq(d_text + pr.off, pr.len, b + ls, ll));
            bool r_is_p = (rl == pr.len && dev_streq(d_text + pr.off, pr.len, b + rs, rl));
            if ((l_is_p ^ r_is_p) && ll > 0 && rl > 0 && (r_is_p ? is_ident_start_ch((unsigned char)b[ls]) : true)) {
                // Verify NO other identifiers in body are param_0, special builtins, or global macros!
                bool ok_rest = true;
                for (uint32_t p = 0; p < bl && ok_rest; ) {
                    if (p == ls) { p = re; continue; }
                    unsigned char ch = (unsigned char)b[p];
                    if (ch == '"' || ch == '\'') {
                        char q = (char)ch; p++;
                        while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                        if (p < bl) p++;
                        continue;
                    }
                    if (is_digit_ch(ch)) {
                        p++;
                        while (p < bl && (is_ident_cont_ch((unsigned char)b[p]) || b[p] == '.')) p++;
                        continue;
                    }
                    if (is_ident_start_ch(ch)) {
                        uint64_t ih = 14695981039346656037ULL;
                        ih ^= ch; ih *= 1099511628211ULL;
                        uint32_t j = p + 1u;
                        while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                            ih ^= (unsigned char)b[j++]; ih *= 1099511628211ULL;
                        }
                        uint32_t il = j - p;
                        if ((il == pr.len && ih == pr.hash && dev_streq(d_text + pr.off, pr.len, b + p, il)) ||
                            pp_is_special_builtin(b + p, il) ||
                            bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, ih)) {
                            ok_rest = false; break;
                        }
                        p = j; continue;
                    }
                    p++;
                }
                if (ok_rest) {
                    uint32_t pre_len  = r_is_p ? le : ls;
                    uint32_t post_off = r_is_p ? re : rs;
                    uint32_t tok_off  = r_is_p ? ls : re;
                    uint32_t is_pfx   = r_is_p ? 1u : 0u;
                    m.extra_flags |= VMDX_SIMPLE_PASTE;
                    m.nr_seg_off = pre_len | (post_off << 8) | (tok_off << 16) | (is_pfx << 24);
                }
            }
        }
    }

    // Detect 1-param `P ## SFX` (UINT64_C) AND `PFX ## P` (__GLIBC_USE) + kconfig/glibc #if fast-eval tags!
    if (has_hash && m.num_params == 1 && !m.is_variadic && bl < 200u) {
        uint32_t p = 0;
        while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
        uint32_t ns = p;
        while (p < bl && is_ident_cont_ch((unsigned char)b[p])) p++;
        uint32_t nl = p - ns;
        const VfsMacroParam& pr = d_params[m.param_start];
        while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
        if (p + 1 < bl && b[p] == '#' && b[p + 1] == '#') {
            p += 2;
            while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
            uint32_t ss = p;
            while (p < bl && is_ident_cont_ch((unsigned char)b[p])) p++;
            uint32_t sl = p - ss;
            while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
            if (p == bl) {
                if (nl == pr.len && dev_streq(d_text + pr.off, pr.len, b + ns, nl) && sl > 0 && sl < 64u && ss < 255u) {
                    m.flags |= VMD_PASTE_SUFFIX;
                    m.paste_sfx_off = (uint8_t)ss;
                    m.paste_sfx_len = (uint8_t)sl;
                } else if (sl == pr.len && dev_streq(d_text + pr.off, pr.len, b + ss, sl) && nl > 0 && nl < 64u && ns < 255u) {
                    m.if_kind = IFK_PREFIX_PASTE;
                    m.paste_sfx_off = (uint8_t)ns;
                    m.paste_sfx_len = (uint8_t)nl;
                }
            }
        }
    }
    // Tag exact Linux kconfig.h & glibc features.h #if macros (100% body-verified!)
    if (m.if_kind == IFK_NONE && m.num_params == 1 && !m.is_variadic) {
        const char* nm = d_text + m.name_off;
        if (m.name_len == 10 && dev_streq_cstr(nm, 10, "IS_ENABLED") &&
            bl == 43 && dev_streq_cstr(b, 43, "__or(IS_BUILTIN(option), IS_MODULE(option))")) {
            m.if_kind = IFK_IS_ENABLED;
        } else if (m.name_len == 10 && dev_streq_cstr(nm, 10, "IS_BUILTIN") &&
                   bl == 20 && dev_streq_cstr(b, 20, "__is_defined(option)")) {
            m.if_kind = IFK_IS_BUILTIN;
        } else if (m.name_len == 9 && dev_streq_cstr(nm, 9, "IS_MODULE") &&
                   bl == 29 && dev_streq_cstr(b, 29, "__is_defined(option##_MODULE)")) {
            m.if_kind = IFK_IS_MODULE;
        } else if (m.name_len == 12 && dev_streq_cstr(nm, 12, "IS_REACHABLE") &&
                   bl >= 60 && dev_streq_cstr(b, 24, "__or(IS_BUILTIN(option),") &&
                   dev_streq_cstr(b + bl - 22, 22, "__is_defined(MODULE)))")) {
            m.if_kind = IFK_IS_REACHABLE;
        }
    } else if (m.if_kind == IFK_NONE && m.num_params == 2 && !m.is_variadic &&
               m.name_len == 13 && dev_streq_cstr(d_text + m.name_off, 13, "__GNUC_PREREQ")) {
        uint32_t bs = 0, be = bl;
        while (bs < be && is_space_ch((unsigned char)b[bs])) bs++;
        while (be > bs && is_space_ch((unsigned char)b[be - 1])) be--;
        if (be - bs == 60 && dev_streq_cstr(b + bs, 60, "((__GNUC__ << 16) + __GNUC_MINOR__ >= ((maj) << 16) + (min))")) {
            m.if_kind = IFK_GNUC_PREREQ;
        }
    }

    // Detect VMD_CALL_WRAPPER: function-like macro whose entire body is strictly `CALLEE(...)`
    // (collapses BUILD_BUG_ON -> BUILD_BUG_ON_MSG -> compiletime_assert -> _compiletime_assert -> __compiletime_assert!)
    if (m.num_params >= 0 && bl < 512u && !(m.flags & (VMD_FUNC_CONST | VMD_PASTE_SUFFIX)) && m.if_kind != IFK_PREFIX_PASTE) {
        uint32_t p = 0;
        while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
        if (p < bl && p < 255u && is_ident_start_ch((unsigned char)b[p])) {
            uint32_t cs = p;
            uint64_t ch = 14695981039346656037ULL;
            while (p < bl && is_ident_cont_ch((unsigned char)b[p])) {
                ch ^= (unsigned char)b[p++]; ch *= 1099511628211ULL;
            }
            uint32_t cl = p - cs;
            while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
            if (cl > 0 && cl < 64u && p < bl && b[p] == '(' &&
                ch != m.name_hash && bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, ch)) {
                bool is_p = (m.is_variadic && !m.has_named_va && cl == 11 && dev_streq_cstr(b + cs, 11, "__VA_ARGS__"));
                for (int k = 0; !is_p && k < tot_p; k++) {
                    const VfsMacroParam& pr = d_params[m.param_start + k];
                    if (pr.hash == ch && pr.len == cl && dev_streq(d_text + pr.off, pr.len, b + cs, cl)) is_p = true;
                }
                if (!is_p) {
                    int pd = 1;
                    p++;
                    uint32_t a0_start = p;
                    while (p < bl && pd > 0) {
                        char ac = b[p];
                        if (ac == '"' || ac == '\'') {
                            char q = ac; p++;
                            while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                            if (p < bl) p++; continue;
                        }
                        if (ac == '(') pd++;
                        else if (ac == ')') pd--;
                        p++;
                    }
                    if (pd == 0) {
                        uint32_t a_end = p - 1u;
                        while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
                        if (p == bl) {
                            m.flags |= VMD_CALL_WRAPPER;
                            m.paste_sfx_off = (uint8_t)cs;
                            m.paste_sfx_len = (uint8_t)cl;
                            // For 1-param wrappers (e.g. AV_LE2NE64C(x) -> AV_LE2NEC(64, x)), check if arg K is literally p0!
                            if (m.num_params == 1 && !m.is_variadic && !has_hash) {
                                const VfsMacroParam& p0 = d_params[m.param_start];
                                uint32_t ap = a0_start;
                                int aidx = 0, apd = 0;
                                uint32_t cur_s = ap;
                                while (ap <= a_end) {
                                    bool at_end = (ap == a_end);
                                    char ac = at_end ? ',' : b[ap];
                                    if (!at_end && ac == '(') { apd++; ap++; continue; }
                                    if (!at_end && ac == ')') { apd--; ap++; continue; }
                                    if (ac == ',' && apd == 0) {
                                        uint32_t ts = cur_s, te = ap;
                                        while (ts < te && is_space_ch((unsigned char)b[ts])) ts++;
                                        while (te > ts && is_space_ch((unsigned char)b[te - 1])) te--;
                                        if (te - ts == p0.len && dev_streq(d_text + p0.off, p0.len, b + ts, p0.len)) {
                                            if (aidx < 8) m._pad_vmd = (uint8_t)(aidx + 1);
                                            break;
                                        }
                                        aidx++;
                                        cur_s = ap + 1u;
                                    }
                                    ap++;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// Propagate heavy-macro Bloom 1 hop (catches wrappers like raw_cpu_inc -> raw_cpu_add -> percpu_add_op!)
__global__ void k_vfs_propagate_heavy_macros(
    const VfsMacroDef* __restrict__ d_defs, uint32_t num_defs,
    const char* __restrict__ d_text,
    const uint32_t* __restrict__ d_hbloom_in,
    uint32_t* __restrict__ d_hbloom_out)
{
    uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= num_defs) return;
    const VfsMacroDef& m = d_defs[id];
    if (m.body_len == 0 || (m.flags & (VMD_EMPTY | VMD_SIMPLE_LIT | VMD_FUNC_NO_RESCAN))) return;
    if (m.num_params < 0 && m.body_len < 48u) return;
    if (bloom_test_ldg(d_hbloom_in, PP_HBLOOM_MASK, m.name_hash)) return;
    const char* b = d_text + m.body_off;
    uint32_t bl = m.body_len;
    uint32_t i = 0;
    while (i < bl) {
        unsigned char c = (unsigned char)b[i];
        if (c == '"' || c == '\'') {
            char q = (char)c; i++;
            while (i < bl && b[i] != q) { if (b[i] == '\\' && i + 1 < bl) i += 2; else i++; }
            if (i < bl) i++; continue;
        }
        if (is_ident_start_ch(c)) {
            uint64_t h = 14695981039346656037ULL;
            h ^= c; h *= 1099511628211ULL;
            uint32_t j = i + 1;
            while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                h ^= (unsigned char)b[j++]; h *= 1099511628211ULL;
            }
            if (bloom_test_ldg(d_hbloom_in, PP_HBLOOM_MASK, h)) {
                bloom_set_atomic(d_hbloom_out, PP_HBLOOM_MASK, m.name_hash);
                return;
            }
            i = j; continue;
        }
        i++;
    }
}

// Parallel 1-thread-per-directive gap classifier (fast even on 9MB single-file sqlite3.c!)
__global__ void k_vfs_classify_gaps(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fdir_s,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_global_macro_bloom,
    const uint32_t* __restrict__ d_heavy_bloom)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;

    const char* data = vfs.d_data;
    uint32_t ds = d_fdir_s[fid];
    uint32_t gs = (did == ds) ? vfs.d_files[fid].data_off : d_dirs[did - 1].global_end;
    uint32_t ge = d_dirs[did].global_start;
    uint8_t gf = 0;
    uint32_t glen = (ge > gs) ? (ge - gs) : 0u;
    if (glen == 0) {
        gf = GAP_WS_ONLY | GAP_RAW_COPY_SAFE;
    } else if (glen <= 4096u) {
        bool ws_only = true;
        bool raw_safe = true;
        bool has_heavy = false;
        int  pbal = 0;
        uint32_t p = gs;
        while (p < ge) {
            unsigned char c = (unsigned char)data[p];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { p++; continue; }
            if (c == '/' && p + 1 < ge && data[p+1] == '/') {
                raw_safe = false; p += 2;
                while (p < ge && data[p] != '\n') p++;
                continue;
            }
            if (c == '/' && p + 1 < ge && data[p+1] == '*') {
                raw_safe = false; p += 2;
                while (p + 1 < ge && !(data[p] == '*' && data[p+1] == '/')) p++;
                if (p + 1 < ge) p += 2;
                continue;
            }
            ws_only = false;
            if (c == '(') { pbal++; p++; continue; }
            if (c == ')') { if (pbal > 0) pbal--; p++; continue; }
            if (c == '\\' && p + 1 < ge && data[p+1] == '\n') { raw_safe = false; p += 2; continue; }
            if (c == '"' || c == '\'') {
                char q = (char)c; p++;
                while (p < ge && data[p] != q) {
                    if (data[p] == '\\' && p + 1 < ge) {
                        if (data[p+1] == '\n') raw_safe = false;
                        p += 2;
                    } else p++;
                }
                if (p < ge) p++;
                continue;
            }
            if ((raw_safe || !has_heavy) && is_ident_start_ch(c)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= c; h *= 1099511628211ULL;
                uint32_t j = p + 1;
                while (j < ge && is_ident_cont_ch((unsigned char)data[j])) {
                    h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
                }
                if (raw_safe && (pp_is_special_builtin(data + p, j - p) ||
                                 bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, h))) {
                    raw_safe = false;
                }
                if (!has_heavy && d_heavy_bloom && bloom_test_ldg(d_heavy_bloom, PP_HBLOOM_MASK, h)) {
                    has_heavy = true;
                }
                p = j; continue;
            }
            p++;
        }
        if (ws_only) gf |= GAP_WS_ONLY;
        if (raw_safe) gf |= GAP_RAW_COPY_SAFE;
        if (pbal > 0 && !raw_safe) {
            gf |= GAP_UNBAL_OPEN_PAREN;
            uint8_t cl = (pbal < 15) ? (uint8_t)pbal : (uint8_t)15u;
            gf |= (uint8_t)(cl << 4);
        }
        if (has_heavy) gf |= GAP_HAS_HEAVY;
    } // k_vfs_giant_reduce sets the flags of the longer ones
    d_dirs[did].gap_flags = gf;
}

__device__ __forceinline__ uint8_t pp_vfs_dfa_state_at(
    const char* data, const uint8_t* d_chunk_st, uint32_t g_off)
{
    uint32_t cid = g_off >> 8;
    uint8_t st = d_chunk_st[cid];
    uint32_t base = cid << 8;
    for (uint32_t p = base; p < g_off; p++) st = dfa_apply(dfa_char_trans((unsigned char)data[p]), st);
    return st;
}

// What is wrong with the structure of a file, whatever the values of its #ifs.
struct PpFileErr {
    int32_t  code; // PpErr
    uint32_t line;
};

// Per-file kernel: link O(1) #if/#elif/#else/#endif jump targets + detect pure include guards!
__global__ void k_vfs_link_if_and_guards(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_global_undef_bloom,
    uint8_t* __restrict__ d_file_pure_guard,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_chunk_st,
    PpFileErr* __restrict__ d_file_err)
{
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= vfs.num_files) return;

    uint32_t ds = d_fdir_s[fid];
    uint32_t de = d_fdir_e[fid];
    const VfsFileEntry& f = vfs.d_files[fid];
    const char* data = vfs.d_data;

    // 1. Link #if/#ifdef/#ifndef -> matching #elif/#else/#endif
    uint32_t stk_open[PP_DEEP_IF_DEPTH];
    uint32_t stk_prev[PP_DEEP_IF_DEPTH];
    int sp = 0;
    PpFileErr err{PPE_NONE, 0u};
    auto fail = [&](int32_t code, uint32_t at) { if (!err.code) err = {code, d_dirs[at].global_nl - d_fbase_nl[fid] + 1u}; };

    for (uint32_t i = ds; i < de; i++) {
        uint8_t k = d_dirs[i].kind;
        if (k < DIR_IFDEF || k == DIR_PRAGMA_ONCE || k >= DIR_PRAGMA_PACK) continue; // Skip #define/#undef/#include/#pragma (~80% of dirs!)
        d_dirs[i].alt_dir_idx   = de;
        d_dirs[i].endif_dir_idx = de;
        if (k == DIR_IF || k == DIR_IF_0 || k == DIR_IF_1 || k == DIR_IFDEF || k == DIR_IFNDEF) {
            if (sp >= (int)PP_DEEP_IF_DEPTH) fail(PPE_IF_DEPTH, i);
            else {
                stk_open[sp] = i;
                stk_prev[sp] = i;
                sp++;
            }
        } else if (k == DIR_ELIF || k == DIR_ELIF_0 || k == DIR_ELIF_1 || k == DIR_ELSE) {
            if (sp == 0) fail(PPE_ELSE, i);
            else {
                uint32_t prev = stk_prev[sp - 1];
                if (d_dirs[prev].kind == DIR_ELSE) fail(PPE_AFTER_ELSE, i);
                d_dirs[prev].alt_dir_idx = i;
                stk_prev[sp - 1] = i;
            }
        } else if (k == DIR_ENDIF) {
            if (sp == 0) fail(PPE_ENDIF, i);
            else {
                sp--;
                uint32_t prev = stk_prev[sp];
                d_dirs[prev].alt_dir_idx = i;
                uint32_t cur = stk_open[sp];
                int guard = 0;
                while (cur < i && guard++ < 256) {
                    d_dirs[cur].endif_dir_idx = i;
                    uint32_t nx = d_dirs[cur].alt_dir_idx;
                    if (nx <= cur || nx >= i) break;
                    cur = nx;
                }
            }
        }
    }

    if (sp > 0) fail(PPE_OPEN_IF, stk_open[sp - 1]);
    // Between files the text is code again, so the state in front of the end tells.
    const uint32_t fend = f.data_off + f.data_len;
    if (f.data_len && pp_vfs_dfa_state_at(data, d_chunk_st, fend) == S_BCOM) err = {PPE_OPEN_COMMENT, 0u};
    d_file_err[fid] = err;

    // 2. Detect pure whole-file include guards (promotable to 1-bit SMEM bitset in Pass 1 + d_dir_cache!)
    uint8_t pure = 0;
    if (de > ds && d_dirs[ds].kind == DIR_PRAGMA_ONCE && (d_dirs[ds].gap_flags & GAP_WS_ONLY)) {
        pure = 1;
    } else if (de > ds + 1 && d_dirs[ds].kind == DIR_IFNDEF && d_dirs[ds].endif_dir_idx == de - 1 &&
        (d_dirs[ds].gap_flags & GAP_WS_ONLY)) {
        bool trail_ws = true;
        uint32_t p = d_dirs[de - 1].global_end;
        while (p < fend) {
            unsigned char c = (unsigned char)data[p];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { p++; continue; }
            if (c == '/' && p + 1 < fend && data[p+1] == '/') { while (p < fend && data[p] != '\n') p++; continue; }
            if (c == '/' && p + 1 < fend && data[p+1] == '*') {
                p += 2; while (p + 1 < fend && !(data[p] == '*' && data[p+1] == '/')) p++;
                if (p + 1 < fend) p += 2; continue;
            }
            trail_ws = false; break;
        }
        if (trail_ws && d_dirs[ds].arg_hash != 0 &&
            !bloom_test(d_global_undef_bloom, PP_UBLOOM_MASK, d_dirs[ds].arg_hash)) {
            pure = 1;
        }
    }
    d_file_pure_guard[fid] = pure;
}

// ============================================================
// Pass 1: Persistent Work-Stealing O(1) Directive-Jumping Skeleton
// ============================================================
struct PpIncFrame {
    int32_t  file_id;
    uint32_t data_off;
    uint32_t len;
    uint32_t pos;
    uint32_t line;
    uint32_t dir_idx;
    uint32_t dir_end;
    uint32_t base_nl;
    uint32_t act_idx; // non-zero act_end => ftlc-style Pass-1 header replay frame!
    uint32_t act_end;
};

__device__ __noinline__ void pp_eval_and_record_if_fb(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs,
    int32_t file_id, uint32_t line_no, uint32_t inc_level, uint32_t tu,
    const char* expr, uint32_t expr_len, PpScratch& scr,
    PpIfFbCache iffb, uint32_t dir_idx, int64_t res_val)
{
    if (!iffb.state || !iffb.global_bloom) return;
    // 2-way associative per-directive cache (handles directives evaluated under 2 macro contexts!)
    uint32_t slot = UINT32_MAX;
    for (uint32_t w = 0; w < 2u; w++) {
        uint32_t s = dir_idx * 2u + w;
        uint32_t stv = ld_acquire_u32(iffb.state + s);
        if (stv == 0u) {
            if (atomicCAS(iffb.state + s, 0u, 1u) == 0u) { slot = s; break; }
        }
    }
    if (slot == UINT32_MAX) return;
    uint32_t smark = scr.mark();
    uint32_t lcap = 0, ecap = 0;
    char* lptr = scr.alloc((uint32_t)((sizeof(PpDepLog) + 7u) & ~7u), lcap);
    char* exp_buf = scr.alloc(4096u, ecap);
    if (lcap < sizeof(PpDepLog) || ecap < 64u) {
        scr.restore(smark);
        st_release_u32(iffb.state + slot, 3u);
        return;
    }
    PpDepLog* dlog = (PpDepLog*)lptr;
    dlog->reset();
    PpOutBuf out{exp_buf, ecap - 1u, 0, false};
    PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, dlog, iffb.global_bloom, file_id, st.epoch};
    ectx.for_if_expr = true;
    ectx.inc_level = inc_level;
    ectx.tu = tu;
    bool ok = pp_expand_line(ectx, line_no, expr, expr_len, out) && !dlog->overflow && !ectx.used_dynamic_builtin && dlog->cnt <= PP_MAX_CACHE_DEPS;
    if (ok) {
        uint32_t doff = (dlog->cnt > 0) ? atomicAdd(iffb.dep_bump, dlog->cnt) : 0u;
        if (doff + dlog->cnt <= iffb.deps_cap) {
            for (uint32_t k = 0; k < dlog->cnt; k++) {
                iffb.deps[doff + k] = {dlog->hash[k], dlog->def_id[k], 0u};
            }
            iffb.meta[slot] = {doff, (uint16_t)dlog->cnt, (uint8_t)(res_val != 0 ? 1 : 0), 0u};
            __threadfence();
            st_release_u32(iffb.state + slot, 2u);
        } else {
            st_release_u32(iffb.state + slot, 3u);
        }
    } else {
        st_release_u32(iffb.state + slot, 3u);
    }
    scr.restore(smark);
}

__device__ __noinline__ bool pp_verify_dep_list_serial(
    const PpTuState& st, const PpVfsShared& sh,
    const HdrCacheDep* deps, uint32_t d0, uint32_t dc)
{
    for (uint32_t k = 0; k < dc; k++) {
        HdrCacheDep dep = deps[d0 + k];
        if (dep.def_id == UINT32_MAX) {
            if (bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) {
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
                uint16_t tag = (uint16_t)(dep.hash >> 32);
                while (cur != PP_HASH_EMPTY) {
                    uint4 raw = *(const uint4*)(st.macros + cur);
                    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && sh.defs[raw.x].name_hash == dep.hash) {
                        return false;
                    }
                    cur = (uint16_t)(raw.w & 0xFFFFu);
                }
            }
        } else {
            if (!bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) return false;
            uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
            uint16_t tag = (uint16_t)(dep.hash >> 32);
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(st.macros + cur);
                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dep.def_id) {
                    found = true; break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
            if (!found) return false;
        }
    }
    return true;
}

struct PpIncludeName { const char* text; uint32_t len; bool quoted; };
// The file of an `#include MACRO`. Returns an error or PPE_NONE; `name` stays valid until the next use of the scratch memory.
__device__ __noinline__ int32_t pp_computed_include_ni(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs, const PpIncFrame& fr, const VfsDirEntry& dir,
    int32_t file_id, uint32_t line, uint32_t inc_level, int32_t root_fid, PpScratch& scr, PpIncludeName& name, int32_t& target)
{
    const uint32_t smark = scr.mark();
    const char* s = vfs.d_data + fr.data_off;
    uint32_t end = dir.global_end - fr.data_off;
    if (end > fr.len) end = fr.len;
    uint32_t p = (dir.global_hash - fr.data_off) + 1;
    while (p < end && (s[p] == ' ' || s[p] == '\t')) p++;
    while (p < end && is_ident_cont_ch((unsigned char)s[p])) p++;
    if (end > p && s[end - 1] == '\n') end--;
    uint32_t cap = 0, cap2 = 0, n = 0, k = 0, len = 0, z = 0;
    char* clean = scr.alloc(end - p + 32, cap);
    char* text  = scr.alloc(4096, cap2);
    pp_strip_comments_and_splice(s + p, end - p, clean, cap, n);
    while (k < n && is_space_ch((unsigned char)clean[k])) k++;
    PpOutBuf out{text, cap2 > 0 ? (cap2 - 1) : 0, 0, false};
    const bool plain = k < n && (clean[k] == '"' || clean[k] == '<'); // the name is there, but not whose directories to search
    for (uint32_t q = k; plain && q < n; q++) out.putc(clean[q]);
    PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, nullptr, nullptr, file_id, st.epoch};
    ectx.inc_level = inc_level;
    const bool expanded = plain || pp_expand_line(ectx, line, clean + k, n - k, out);
    scr.restore(smark);
    if (!expanded) return ectx.err ? ectx.err : PP_ERR_SCRATCH;
    for (uint32_t q = 0; q < out.len; q++) if (text[q] != PP_PAINT && text[q] != PP_SEP) text[len++] = text[q]; // the marks of the expander are not part of a name
    while (z < len && is_space_ch((unsigned char)text[z])) z++;
    text += z; len -= z;
    if (len < 2 || (text[0] != '"' && text[0] != '<')) return PPE_INCLUDE_FORM;
    const bool quoted = text[0] == '"';
    uint32_t e = 1;
    while (e < len && text[e] != (quoted ? '"' : '>')) e++;
    if (e == 1 || e == len) return PPE_INCLUDE_FORM;
    name = {text + 1, e - 1, quoted};
    target = vfs_resolve_include(vfs, fr.file_id, name.text, name.len, quoted, dir.kind == DIR_INCLUDE_NEXT, root_fid);
    return target >= 0 ? PPE_NONE : target == -1 ? PPE_INCLUDE : PPE_INCLUDE_FORM;
}

// The value of an #if or #elif that needs the macro expander, remembered for the other files. Returns an error or PPE_NONE.
// Not inline, so that the code of the kernels stays small: it is rarely needed.
__device__ __noinline__ int32_t pp_eval_if_dir_ni(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs, const PpIncFrame& fr, const VfsDirEntry& bd, uint32_t dir_idx,
    int32_t file_id, uint32_t line, uint32_t inc_level, uint32_t tu, PpScratch& scr, const PpIfFbCache& iffb, bool remember, bool& cond,
    uint32_t* p_dir_cnt = nullptr, uint32_t* p_fb_cnt = nullptr, uint64_t* p_fb_clk = nullptr)
{
    const uint32_t smark = scr.mark();
    const char* text = vfs.d_data + bd.arg_off;
    uint32_t len = bd.arg_len;
    if (bd._pad[0] == 0) { // there are comments or joined lines in it
        const char* s = vfs.d_data + fr.data_off;
        uint32_t end = bd.global_end - fr.data_off;
        if (end > fr.len) end = fr.len;
        uint32_t p = (bd.global_hash - fr.data_off) + 1;
        while (p < end && (s[p] == ' ' || s[p] == '\t')) p++;
        while (p < end && is_ident_cont_ch((unsigned char)s[p])) p++;
        if (end > p && s[end - 1] == '\n') end--;
        uint32_t cap = 0;
        char* clean = scr.alloc(end - p + 32, cap);
        pp_strip_comments_and_splice(s + p, end - p, clean, cap, len = 0);
        text = clean;
    }
    int64_t value = 0;
    const int32_t err = pp_eval_if_expr(st, sh, vfs, file_id, line, inc_level, tu, text, len, scr, value, p_dir_cnt, p_fb_cnt, p_fb_clk);
    cond = value != 0;
    if (!err && remember && iffb.state) {
        bool known = false;
        for (uint32_t w = 0; w < 2u && !known; w++) {
            if (ld_acquire_u32(iffb.state + dir_idx * 2u + w) != 2u) continue;
            const PpIfFbMeta fm = iffb.meta[dir_idx * 2u + w];
            known = pp_verify_dep_list_serial(st, sh, iffb.deps, fm.dep_off, fm.dep_cnt);
        }
        if (!known) pp_eval_and_record_if_fb(st, sh, vfs, file_id, line, inc_level, tu, text, len, scr, iffb, dir_idx, value);
    }
    scr.restore(smark);
    return err;
}

struct VfsSubChunk {
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t flags; // CHK_NORMAL or CHK_RAW_COPY_SAFE
};

// The last piece of a gap that Pass 0 has split and that ends inside a call, or null.
__device__ __forceinline__ const VfsSubChunk* pp_gap_tail(
    uint8_t gflags, uint32_t gid, uint32_t len, const uint32_t* cnt, const uint32_t* off, const VfsSubChunk* sub)
{
    if (!(gflags & GAP_UNBAL_OPEN_PAREN) || len <= 4096u || gid == UINT32_MAX || !sub || cnt[gid] < 2u) return nullptr;
    return sub + off[gid] + cnt[gid] - 1u;
}

// #pragma pack is copied as it is, unless a macro is in it.
__device__ __noinline__ bool pp_pack_is_plain_ni(const PpTuState& st, const char* data, const VfsDirEntry& dir) {
    for (uint32_t q = dir.global_start; q < dir.global_end;) {
        if (!is_ident_start_ch((unsigned char)data[q])) { if (data[q++] == '\\') return false; continue; }
        uint32_t e = q;
        while (e < dir.global_end && is_ident_cont_ch((unsigned char)data[e])) e++;
        if (bloom_test(st.bloom, PP_BLOOM_MASK, fnv1a_hash(data + q, e - q))) return false;
        q = e;
    }
    return true;
}

// Reads #line. `name_at` is where the text of the name starts in vfs.d_data, or 0.
__device__ __noinline__ bool pp_parse_line_directive_ni(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs, int32_t file_id, uint32_t cur_line,
    const VfsDirEntry& dir, PpScratch& scr, uint32_t& line, int32_t& name_at)
{
    const uint32_t sm = scr.mark();
    const char* s = vfs.d_data;
    uint32_t p = dir.arg_off, e = dir.arg_off + dir.arg_len, cap = 0;
    char* buf = nullptr;
    p = pp_skip_gap(s, e, p);
    if (p < e && !is_digit_ch((unsigned char)s[p])) { // the numbers come from macros
        char* cl = scr.alloc(dir.arg_len + 16u, cap);
        uint32_t n = 0;
        pp_strip_comments_and_splice(s + dir.arg_off, dir.arg_len, cl, cap, n);
        buf = scr.alloc(1024u, cap);
        PpOutBuf out{buf, cap ? cap - 1u : 0u, 0, false};
        PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, nullptr, nullptr, file_id, st.epoch};
        if (!pp_expand_line(ectx, cur_line, cl, n, out)) { scr.restore(sm); return false; }
        s = buf;
        p = pp_skip_gap(s, out.len, 0u);
        e = out.len;
    }
    uint64_t v = 0;
    uint32_t d = 0;
    for (; p < e && is_digit_ch((unsigned char)s[p]); p++, d++) if (v < (1ULL << 40)) v = v * 10u + (uint32_t)(s[p] - '0');
    line = (uint32_t)v;
    name_at = 0;
    bool ok = d > 0 && v < (1ULL << 31);
    p = pp_skip_gap(s, e, p);
    if (ok && p < e) {
        // A name from a macro has no place in the source to refer to.
        ok = s[p] == '"' && !buf;
        name_at = (int32_t)(p + 1u);
        for (p++; p < e && s[p] != '"'; p++) if (s[p] == '\\') p++;
        ok = ok && p < e;
    }
    scr.restore(sm);
    return ok;
}

__device__ __noinline__ void pp_rec_if_bc_deps_ni(
    const PpTuState& lst, const PpVfsShared& sh, const char* vfs_data,
    const PpIfFastCache& if_fc, uint32_t bc_off, uint32_t rec_entry_epoch,
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps, bool& rec_ok);

__device__ __noinline__ void run_pp_skeleton_one(
    uint32_t tu,
    int32_t root_fid,
    bool is_template_build,
    const GpuVfs& vfs,
    const PpVfsShared& sh,
    PpTuState& st,
    PpScratch& scr,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_start,
    const uint32_t* __restrict__ d_fdir_end,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    const uint32_t* __restrict__ d_predef_ids,
    uint32_t num_predefs,
    PpChunk* my_chunks,
    uint32_t max_chunks_per_tu,
    uint32_t& out_nchunks,
    const PpFileErr* __restrict__ d_file_err,
    const uint32_t* __restrict__ d_gap_sub_cnt,
    const uint32_t* __restrict__ d_gap_sub_off,
    const struct VfsSubChunk* __restrict__ d_vfs_subchunks,
    uint32_t* d_tmpl_fids = nullptr,
    uint32_t* d_p1_prof = nullptr,
    PpP1HdrCache p1h = {},
    PpIfStack* s_if_vals = nullptr,
    PpIfFbCache iffb = {})
{
    // Deeper stacks than those of k_pp_skeleton_fast.
    uint32_t stk_cap = 0;
    PpIncFrame* inc_stk      = (PpIncFrame*)scr.alloc(PP_DEEP_INC_DEPTH * sizeof(PpIncFrame), stk_cap);
    uint32_t*   if_endif_stk = (uint32_t*)scr.alloc(PP_DEEP_IF_DEPTH * sizeof(uint32_t), stk_cap);
    if (stk_cap < PP_DEEP_IF_DEPTH * sizeof(uint32_t)) { st.err_code = PP_ERR_SCRATCH; out_nchunks = 0; return; }

    int  inc_sp  = 0;
    bool stopped = false; // an error ended the file

    // #line in the current file: added to its line numbers, and the file id that stands for the name.
    int32_t line_delta[PP_DEEP_INC_DEPTH];
    int32_t line_file[PP_DEEP_INC_DEPTH]; // -1: its own name

    auto file_of = [&](int32_t fid) { return inc_sp > 0 && line_file[inc_sp - 1] != -1 ? line_file[inc_sp - 1] : fid; };
    auto line_of = [&](uint32_t line) { return inc_sp > 0 ? (uint32_t)((int32_t)line + line_delta[inc_sp - 1]) : line; };
    auto set_note = [&](PpNote& n, int32_t code, uint32_t line, uint32_t off, uint32_t len) {
        n.code = code; n.tu = tu; n.line = line_of(line); n.off = off; n.len = len; n.name_len = 0;
        n.file_id = inc_sp > 0 ? file_of(inc_stk[inc_sp - 1].file_id) : root_fid;
    };
    auto stop = [&](int32_t code, uint32_t line, uint32_t off = 0u, uint32_t len = 0u) {
        if (code == PP_ERR_SCRATCH) st.err_code = PP_ERR_SCRATCH;
        else if (!stopped) set_note(sh.notes.list[tu], code, line, off, len);
        stopped = true;
    };

    uint32_t nchunks = 0;
    uint64_t t_tu0 = d_p1_prof ? clock64() : 0ULL;
    uint64_t t_gap = 0, t_def = 0, t_inc = 0, t_if = 0, t_if_fb = 0;
    uint32_t n_dirs_vis = 0, n_inc_vis = 0, n_gap_bytes = 0, n_if_dir = 0, n_if_fb = 0;
    uint32_t max_fb_kclk = 0, max_fb_off = 0, max_fb_len = 0, max_fb_fid = 0;

    // ftlc-style Per-Header Pass-1 recording state (records 1 pure-guarded header at a time!)
    int32_t      rec_fid         = -1;
    int          rec_sp          = -1;
    int          rec_entry_if_sp = 0;
    uint32_t     rec_entry_epoch = 0;
    uint32_t     rec_smark       = 0;
    PpP1Act*     rec_acts        = nullptr;
    HdrCacheDep* rec_deps        = nullptr;
    uint32_t     rec_nacts       = 0;
    uint32_t     rec_ndeps       = 0;
    bool         rec_ok          = false;
    bool         rec_child_inc   = false;
    bool         rec_had_undef   = false;
    static constexpr uint32_t P1_MAX_REC_ACTS = 2048u;
    static constexpr uint32_t P1_MAX_REC_DEPS = 64u;

    auto rec_push_act = [&](uint64_t w0, uint32_t w1, uint32_t w2) {
        if (!rec_ok) return;
        if (rec_nacts < P1_MAX_REC_ACTS) {
            rec_acts[rec_nacts++] = {w0, w1, w2};
        } else {
            rec_ok = false;
        }
    };
    auto rec_push_dep = [&](uint64_t dh, uint32_t ddid) {
        if (!rec_ok) return;
        for (uint32_t k = 0; k < rec_ndeps; k++) {
            if (rec_deps[k].hash == dh) {
                if (rec_deps[k].def_id != ddid) rec_ok = false;
                return;
            }
        }
        if (rec_ndeps < P1_MAX_REC_DEPS) {
            rec_deps[rec_ndeps++] = {dh, ddid, 0u};
        } else {
            rec_ok = false;
        }
    };

    auto emit_chunk = [&](int32_t fid, uint32_t global_off, uint32_t len, uint32_t lstart, uint32_t cflags, uint32_t cache_did = UINT32_MAX) {
        if (!(cflags & (CHK_TU_END | CHK_TMPL_BLOB)) && len == 0) return;
        uint32_t limit = (cflags & CHK_TU_END) ? max_chunks_per_tu : (max_chunks_per_tu > 0 ? max_chunks_per_tu - 1 : 0);
        if (nchunks < limit) {
            PpChunk& c = my_chunks[nchunks++];
            c.tu_id      = tu;
            c.file_id    = file_of(fid);
            c.src_off    = global_off;
            c.src_len    = len;
            c.line_start = line_of(lstart);
            c.epoch      = st.epoch;
            c.flags      = cflags | ((uint32_t)(inc_sp > 0 ? inc_sp - 1 : 0) << CHK_LEVEL_SHIFT);
            c.dir_id     = cache_did;
        } else st.err_code = PP_ERR_CHUNKS;
    };

    // O(1) gap emission! ZERO byte scanning in Pass 1 — all chunk splitting runs in parallel Pass 1.5 on all cores
    auto emit_active_gap = [&](const PpIncFrame& fr, uint32_t rel_s, uint32_t rel_e, uint32_t line_s, uint8_t gflags, uint32_t cur_did) {
        if (rel_e <= rel_s || (gflags & GAP_WS_ONLY)) return;
        uint32_t cflags = (gflags & GAP_RAW_COPY_SAFE) ? CHK_RAW_COPY_SAFE : CHK_NORMAL;
        bool is_hdr = (fr.file_id >= 0 && fr.file_id != root_fid && line_file[inc_sp - 1] == -1);
        if (is_hdr && !(cflags & CHK_RAW_COPY_SAFE)) cflags |= CHK_CACHEABLE;
        emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, cflags, cur_did);
    };

    int if_sp  = 0;
    PpIfFastCache if_fc;
    if_fc.init();

    // Cross-#if/#else/#endif unbalanced-paren macro continuation state (e.g. malloc(\n#ifdef...\n#else...\n#endif\n);)
    int      cont_pbal   = 0;
    int32_t  cont_fid    = -1;
    uint32_t cont_leader = UINT32_MAX;
    uint32_t cont_bytes  = 0;


    auto emit_gap_with_cont = [&](const PpIncFrame& fr, uint32_t rel_s, uint32_t rel_e, uint32_t line_s, uint8_t gflags, uint32_t cur_did, bool before_cond_dir) {
        if (rel_e <= rel_s || (gflags & GAP_WS_ONLY)) return;
        const char* fdata = vfs.d_data + fr.data_off;
        if (cont_pbal > 0 && fr.file_id == cont_fid && cont_leader < nchunks) {
            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
            uint32_t close_rel = UINT32_MAX;
            int nbal = pp_scan_paren_bal(fdata + rel_s, rel_e - rel_s, cont_pbal, &close_rel);
            if (close_rel != UINT32_MAX && cont_bytes + close_rel <= 49152u) {
                emit_chunk(fr.file_id, fr.data_off + rel_s, close_rel, line_s, CHK_CONT_PREV, UINT32_MAX);
                my_chunks[cont_leader].epoch = st.epoch;
                cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
                for (uint32_t p = rel_s; p < rel_s + close_rel; p++) if (fdata[p] == '\n') line_s++;
                rel_s += close_rel;
                cur_did = UINT32_MAX;
                gflags = GAP_UNBAL_OPEN_PAREN; // what follows is not classified: look for another open call
                if (rel_s >= rel_e) return;
                // Fall through to emit remainder normally (and check if it opens a new unbalanced paren!)
            } else if (close_rel == UINT32_MAX && cont_bytes + (rel_e - rel_s) <= 49152u) {
                emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, CHK_CONT_PREV, UINT32_MAX);
                my_chunks[cont_leader].epoch = st.epoch;
                cont_pbal = nbal;
                cont_bytes += (rel_e - rel_s);
                return;
            } else {
                cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
            }
        }
        uint32_t prev_nc = nchunks;
        const VfsSubChunk* last = before_cond_dir ? pp_gap_tail(gflags, cur_did, rel_e - rel_s, d_gap_sub_cnt, d_gap_sub_off, d_vfs_subchunks) : nullptr;
        if (last) {
            // Only the last piece of a long gap can have the open call.
            const uint32_t cut = last->src_off - (fr.data_off + rel_s);
            emit_chunk(fr.file_id, fr.data_off + rel_s, cut, line_s, CHK_NORMAL | CHK_DROP_LAST, cur_did);
            emit_chunk(fr.file_id, last->src_off, last->src_len, last->line_start, CHK_NORMAL);
        } else emit_active_gap(fr, rel_s, rel_e, line_s, gflags, cur_did);
        if (before_cond_dir && cont_pbal == 0 && nchunks > prev_nc &&
            ((gflags & GAP_UNBAL_OPEN_PAREN) != 0)) {
            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
            PpChunk& lc = my_chunks[nchunks - 1];
            if (lc.src_len > 0 && lc.src_len <= 49152u && !(lc.flags & (CHK_TMPL_BLOB | CHK_TU_END))) {
                // O(1) exact pbal from k_vfs_classify_gaps upper 4 bits (eliminates 5M+ clk scan_paren_bal on sqlite3.c!)
                int b = (int)(gflags >> 4);
                if (b == 0 || b >= 15) b = pp_scan_paren_bal(vfs.d_data + lc.src_off, lc.src_len, 0, nullptr);
                if (b > 0) {
                    lc.flags  = (lc.flags & ~(CHK_RAW_COPY_SAFE | CHK_CACHEABLE)) | CHK_HAS_CONT;
                    lc.dir_id = UINT32_MAX;
                    cont_pbal   = b;
                    cont_fid    = fr.file_id;
                    cont_leader = nchunks - 1;
                    cont_bytes  = lc.src_len;
                }
            }
        }
        if (rec_ok && inc_sp - 1 == rec_sp && nchunks > prev_nc) {
            const PpChunk& ec = my_chunks[nchunks - 1];
            if (ec.line_start < 0x1000000u && !(ec.flags & (CHK_HAS_CONT | CHK_CONT_PREV | CHK_TU_END | CHK_TMPL_BLOB))) {
                uint64_t w0 = ((uint64_t)ec.src_len << 32) | (uint64_t)ec.src_off;
                uint32_t w2 = (ec.line_start & 0xFFFFFFu) | ((ec.flags & 0xFu) << 24) | ((uint32_t)P1ACT_CHUNK << 28);
                rec_push_act(w0, ec.dir_id, w2);
            } else {
                rec_ok = false;
            }
        }
    };

    auto verify_p1_deps = [&](const PpP1HdrMeta& meta) -> bool {
        uint32_t d0 = meta.dep_off, dc = meta.dep_cnt & 0x7FFFFFFFu;
        for (uint32_t k = 0; k < dc; k++) {
            HdrCacheDep dep = p1h.deps[d0 + k];
            if (dep.def_id == UINT32_MAX) {
                if (bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) {
                    uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
                    uint16_t tag = (uint16_t)(dep.hash >> 32);
                    while (cur != PP_HASH_EMPTY) {
                        const PpMacroVer& mv = st.macros[cur];
                        if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag && sh.defs[mv.def_id].name_hash == dep.hash) {
                            return false;
                        }
                        cur = mv.next;
                    }
                }
            } else {
                if (!bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) return false;
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
                uint16_t tag = (uint16_t)(dep.hash >> 32);
                bool found = false;
                while (cur != PP_HASH_EMPTY) {
                    const PpMacroVer& mv = st.macros[cur];
                    if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag && mv.def_id == dep.def_id) {
                        found = true; break;
                    }
                    cur = mv.next;
                }
                if (!found) return false;
            }
        }
        return true;
    };

    auto push_file = [&](int32_t fid) {
        if (inc_sp >= (int)PP_DEEP_INC_DEPTH) { stop(PPE_INCLUDE_DEPTH, inc_stk[inc_sp - 1].line); return; }
        {
            line_delta[inc_sp] = 0;
            line_file[inc_sp]  = -1;
            if (st.seen) st.seen[(uint32_t)fid >> 5] |= 1u << ((uint32_t)fid & 31);
            if (d_file_err[fid].code) {
                inc_stk[inc_sp] = {};
                inc_stk[inc_sp++].file_id = fid;
                stop(d_file_err[fid].code, d_file_err[fid].line);
                return;
            }
            if (d_tmpl_fids && fid >= 0) d_tmpl_fids[(uint32_t)fid >> 5] |= (1u << ((uint32_t)fid & 31));
            const VfsFileEntry& f = vfs.d_files[fid];
            uint32_t ds = d_fdir_start[fid], de = d_fdir_end[fid];
            if (!is_template_build && p1h.state && cont_pbal == 0 && fid >= 0 && fid != root_fid && d_file_pure_guard[fid]) {
                uint32_t st_h = ld_acquire_u32(p1h.state + fid);
                if (st_h == 2u) {
                    PpP1HdrMeta meta = p1h.meta[fid];
                    if (verify_p1_deps(meta)) {
                        if (p1h.bumps) atomicAdd(p1h.bumps + 2, 1u);
                        if (meta.act_cnt > 0) {
                            inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, 0, 0, 0, meta.act_off, meta.act_off + meta.act_cnt};
                        }
                        return;
                    }
                } else if (st_h == 0u && rec_fid < 0 && (de - ds) >= 8u && atomicCAS(p1h.state + fid, 0u, 1u) == 0u) {
                    rec_smark = scr.mark();
                    uint32_t acap = 0, dcap = 0;
                    rec_acts = (PpP1Act*)scr.alloc(P1_MAX_REC_ACTS * sizeof(PpP1Act), acap);
                    rec_deps = (HdrCacheDep*)scr.alloc(P1_MAX_REC_DEPS * sizeof(HdrCacheDep), dcap);
                    if (acap >= P1_MAX_REC_ACTS * sizeof(PpP1Act) && dcap >= P1_MAX_REC_DEPS * sizeof(HdrCacheDep)) {
                        rec_fid         = fid;
                        rec_sp          = inc_sp;
                        rec_entry_if_sp = if_sp;
                        rec_entry_epoch = st.epoch;
                        rec_nacts       = 0;
                        rec_ndeps       = 0;
                        rec_ok          = true;
                        rec_child_inc   = false;
                        rec_had_undef   = false;
                    } else {
                        scr.restore(rec_smark);
                        st_release_u32(p1h.state + fid, 3u);
                    }
                }
            }
            inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, ds, de, d_fbase_nl[fid], 0u, 0u};
        }
    };

    auto missing_header = [&](const VfsDirEntry& dir, uint32_t line, const char* name, uint32_t len, bool quoted, bool next) {
        stop(PPE_INCLUDE, line, dir.global_start, dir.global_end - dir.global_start);
        PpNote& n = sh.notes.list[tu];
        n.quoted = quoted; n.next = next;
        n.file_id = inc_stk[inc_sp - 1].file_id; // where the search starts, whatever #line says
        n.name_len = len < sizeof(n.name) ? len : 0u;
        for (uint32_t q = 0; q < n.name_len; q++) n.name[q] = name[q];
    };

    if (is_template_build) {
        for (uint32_t i = 0; i < num_predefs; i++) {
            pp_install_macro_def(st, sh, d_predef_ids[i]);
        }
        for (int fi = (int)vfs.num_force_inc - 1; fi >= 0; fi--) {
            if (vfs.force_inc_fids[fi] >= 0) push_file(vfs.force_inc_fids[fi]);
        }
    } else {
        // Emit cached pre-expanded forced-header blob as chunk 0
        if (sh.tmpl_pp_len > 0) {
            emit_chunk(-1, 0, sh.tmpl_pp_len, 1, CHK_TMPL_BLOB);
        }
        push_file(root_fid);
    }

    while (inc_sp > 0 && !stopped) {
        PpIncFrame& fr = inc_stk[inc_sp - 1];

        // Ultra-fast tight-loop ftlc-style header macro-batch replay (ZERO d_dirs reads, ZERO #if evals!)
        if (fr.act_end > 0u) {
            uint32_t aidx = fr.act_idx;
            uint32_t aend = fr.act_end;
            int32_t  rfid = fr.file_id;
            const PpP1Act* acts = p1h.acts;
            bool pushed_child = false;
            while (aidx < aend) {
                PpP1Act act = acts[aidx++];
                uint8_t ak = (uint8_t)(act.w2 >> 28);
                if (ak == P1ACT_DEF) {
                    uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                    pp_install_macro_def(st, sh, act.w1, act.w0);
                    if (d_p1_prof) t_def += clock64() - td0;
                } else if (ak == P1ACT_CHUNK) {
                    uint32_t src_off = (uint32_t)(act.w0 & 0xFFFFFFFFULL);
                    uint32_t src_len = (uint32_t)(act.w0 >> 32);
                    uint32_t lstart  = act.w2 & 0xFFFFFFu;
                    uint32_t cflags  = (act.w2 >> 24) & 0xFu;
                    emit_chunk(rfid, src_off, src_len, lstart, cflags, act.w1);
                } else if (ak == P1ACT_INC) {
                    uint64_t ti0 = d_p1_prof ? clock64() : 0ULL;
                    if (d_p1_prof) n_inc_vis++;
                    int32_t target = (int32_t)(uint32_t)act.w0;
                    uint32_t word = (uint32_t)target >> 5;
                    uint32_t bit  = 1u << ((uint32_t)target & 31);
                    if (!(st.pragma_once[word] & bit)) {
                        const VfsFileEntry& tf = vfs.d_files[target];
                        bool guarded = (tf.guard_hash != 0 &&
                                        pp_bc_lookup_global(st, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash) >= 0);
                        if (guarded) {
                            if (d_file_pure_guard[target]) st.pragma_once[word] |= bit;
                        } else {
                            if (d_file_pure_guard[target]) st.pragma_once[word] |= bit;
                            fr.act_idx = aidx;
                            push_file(target);
                            if (d_p1_prof) t_inc += clock64() - ti0;
                            pushed_child = true;
                            break;
                        }
                    }
                    if (d_p1_prof) t_inc += clock64() - ti0;
                } else if (ak == P1ACT_UNDEF) {
                    uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                    pp_undef_macro(st, sh, vfs.d_data + act.w1, act.w2 & 0xFFFFFFu, act.w0);
                    if (d_p1_prof) t_def += clock64() - td0;
                } else if (ak == P1ACT_PRAGMA_PACK) {
                    uint32_t src_off = (uint32_t)(act.w0 & 0xFFFFFFFFULL);
                    uint32_t src_len = (uint32_t)(act.w0 >> 32);
                    emit_chunk(rfid, src_off, src_len, act.w2 & 0xFFFFFFu, CHK_RAW_COPY_SAFE, UINT32_MAX);
                }
            }
            if (!pushed_child) inc_sp--;
            continue;
        }

        if (fr.dir_idx >= fr.dir_end) {
            if (fr.pos < fr.len) {
                uint32_t tail_did = (fr.file_id >= 0) ? (total_dirs + (uint32_t)fr.file_id) : UINT32_MAX;
                emit_gap_with_cont(fr, fr.pos, fr.len, fr.line, 0, tail_did, false);
            }
            if (fr.file_id == cont_fid) { cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0; }
            if (rec_fid >= 0 && inc_sp - 1 == rec_sp) {
                if (rec_ok && if_sp == rec_entry_if_sp && cont_pbal == 0) {
                    uint32_t aoff = (rec_nacts > 0) ? atomicAdd(p1h.bumps + 0, rec_nacts) : 0u;
                    uint32_t doff = (rec_ndeps > 0) ? atomicAdd(p1h.bumps + 1, rec_ndeps) : 0u;
                    if (aoff + rec_nacts <= p1h.acts_cap && doff + rec_ndeps <= p1h.deps_cap) {
                        for (uint32_t k = 0; k < rec_nacts; k++) p1h.acts[aoff + k] = rec_acts[k];
                        for (uint32_t k = 0; k < rec_ndeps; k++) p1h.deps[doff + k] = rec_deps[k];
                        p1h.meta[rec_fid] = {aoff, rec_nacts, doff, rec_ndeps};
                        __threadfence();
                        st_release_u32(p1h.state + rec_fid, 2u);
                        if (p1h.bumps) atomicAdd(p1h.bumps + 3, 1u);
                    } else {
                        st_release_u32(p1h.state + rec_fid, 3u);
                    }
                } else {
                    st_release_u32(p1h.state + rec_fid, 3u);
                }
                scr.restore(rec_smark);
                rec_fid = -1; rec_sp = -1; rec_ok = false;
            }
            inc_sp--;
            continue;
        }

        uint32_t cur_did = fr.dir_idx++;
        const VfsDirEntry& dir = d_dirs[cur_did];
        uint32_t rel_ls  = dir.global_start - fr.data_off;
        uint32_t rel_end = dir.global_end   - fr.data_off;
        if (rel_end > fr.len) rel_end = fr.len;
        uint32_t line_start_no = (dir.global_nl - fr.base_nl) + 1;
        uint32_t end_line_no   = (dir.end_global_nl - fr.base_nl) + 1;

        uint8_t dk = dir.kind;
        if (rel_ls > fr.pos) {
            uint64_t tg0 = d_p1_prof ? clock64() : 0ULL;
            if (d_p1_prof) n_gap_bytes += (rel_ls - fr.pos);
            emit_gap_with_cont(fr, fr.pos, rel_ls, fr.line, dir.gap_flags, cur_did, dk != DIR_PRAGMA_PACK);
            if (d_p1_prof) t_gap += clock64() - tg0;
        }
        fr.pos  = rel_end;
        fr.line = end_line_no;
        if (d_p1_prof) n_dirs_vis++;

        // O(1) fast path: #define installs pre-parsed shared VfsMacroDef in 1 global load!
        if (dk == DIR_DEFINE) {
            uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
            if (dir.macro_def_id == UINT32_MAX) { stop(PPE_DEFINE, line_start_no, dir.global_start, dir.global_end - dir.global_start); break; }
            {
                pp_install_macro_def(st, sh, dir.macro_def_id, dir.arg_hash);
                if (rec_ok && inc_sp - 1 == rec_sp) {
                    rec_push_act(dir.arg_hash, dir.macro_def_id, ((uint32_t)P1ACT_DEF << 28));
                }
            }
            if (d_p1_prof) t_def += clock64() - td0;
            continue;
        }
        if (dk == DIR_UNDEF) {
            uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
            if (dir.arg_len > 0) {
                pp_undef_macro(st, sh, vfs.d_data + dir.arg_off, dir.arg_len, dir.arg_hash);
                if (rec_ok && inc_sp - 1 == rec_sp) {
                    rec_had_undef = true;
                    if (dir.arg_len < 0x1000000u) {
                        rec_push_act(dir.arg_hash, dir.arg_off, (dir.arg_len & 0xFFFFFFu) | ((uint32_t)P1ACT_UNDEF << 28));
                    } else rec_ok = false;
                }
            }
            if (d_p1_prof) t_def += clock64() - td0;
            continue;
        }
        if (dk == DIR_INCLUDE || dk == DIR_INCLUDE_NEXT) {
            uint64_t ti0 = d_p1_prof ? clock64() : 0ULL;
            if (d_p1_prof) n_inc_vis++;
            int32_t target = dir.resolved_fid;
            if (target == -2) {
                if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
                PpIncludeName name;
                if (const int32_t e = pp_computed_include_ni(st, sh, vfs, fr, dir, file_of(fr.file_id), line_of(line_start_no), (uint32_t)(inc_sp - 1), root_fid, scr, name, target)) {
                    if (e == PPE_INCLUDE) missing_header(dir, line_start_no, name.text, name.len, name.quoted, dk == DIR_INCLUDE_NEXT);
                    else if (e == PPE_INCLUDE_FORM) stop(e, line_start_no);
                    else stop(e, line_start_no, dir.global_start, dir.global_end - dir.global_start);
                    break;
                }
            }
            if (target == -1) {
                uint32_t q = dir.arg_off, e = dir.arg_off + dir.arg_len;
                while (q < e && vfs.d_data[q] != '"' && vfs.d_data[q] != '<') q++;
                const char close = q < e && vfs.d_data[q] == '<' ? '>' : '"';
                uint32_t z = q + 1u;
                while (z < e && vfs.d_data[z] != close) z++;
                if (z >= e || z == q + 1u) stop(PPE_INCLUDE_FORM, line_start_no);
                else missing_header(dir, line_start_no, vfs.d_data + q + 1u, z - q - 1u, close == '"', dk == DIR_INCLUDE_NEXT);
                break;
            }
            if (target >= 0) {
                if (rec_ok && inc_sp - 1 == rec_sp) {
                    rec_push_act((uint64_t)(uint32_t)target, 0u, ((uint32_t)P1ACT_INC << 28));
                }
                uint32_t word = (uint32_t)target >> 5;
                uint32_t bit  = 1u << ((uint32_t)target & 31);
                if (st.pragma_once[word] & bit) {
                    if (d_p1_prof) t_inc += clock64() - ti0;
                    continue; // 1-bit O(1) skip!
                }
                const VfsFileEntry& tf = vfs.d_files[target];
                bool guarded = (tf.guard_hash != 0 &&
                                pp_bc_lookup_global(st, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash) >= 0);
                if (guarded) {
                    if (d_file_pure_guard[target]) st.pragma_once[word] |= bit;
                    if (d_p1_prof) t_inc += clock64() - ti0;
                    continue;
                }
                if (d_file_pure_guard[target]) st.pragma_once[word] |= bit; // promote pure guard to 1-bit!
                if (rec_ok && inc_sp - 1 == rec_sp) rec_child_inc = true;
                push_file(target);
            }
            if (d_p1_prof) t_inc += clock64() - ti0;
            continue;
        }
        if (dk == DIR_PRAGMA_ONCE) {
            uint32_t word = (uint32_t)fr.file_id >> 5;
            uint32_t bit  = 1u << ((uint32_t)fr.file_id & 31);
            st.pragma_once[word] |= bit;
            continue;
        }
        if (dk == DIR_LINE) {
            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
            int32_t name_at = 0;
            uint32_t line = 0;
            if (!pp_parse_line_directive_ni(st, sh, vfs, fr.file_id, line_of(line_start_no), dir, scr, line, name_at)) {
                if (sh.assembler) continue; // `# 7 rounds follow' is a comment, too
                stop(PPE_LINE, line_start_no);
                break;
            }
            line_delta[inc_sp - 1] = (int32_t)line - (int32_t)end_line_no;
            if (name_at) line_file[inc_sp - 1] = -2 - name_at;
            continue;
        }
        if (dk == DIR_ERROR) { // the rest is still preprocessed, for -E and for further errors
            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
            if (PpNote* n = sh.notes.add()) { set_note(*n, PPE_ERROR, line_start_no, dir.global_start, dir.global_end - dir.global_start); continue; }
            stop(PPE_ERROR, line_start_no, dir.global_start, dir.global_end - dir.global_start);
            break;
        }
        if (dk == DIR_WARNING) {
            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false; // each file shows it
            if (PpNote* n = sh.notes.add()) set_note(*n, PPN_WARNING, line_start_no, dir.global_start, dir.global_end - dir.global_start);
            continue;
        }
        if (dk == DIR_BAD && sh.assembler) continue;
        if (dk == DIR_BAD) { stop(PPE_DIRECTIVE, line_start_no, dir.global_start, dir.global_end - dir.global_start); break; }
        if (dk == DIR_PRAGMA_PACK) {
            uint32_t plen = dir.global_end - dir.global_start;
            const bool plain = pp_pack_is_plain_ni(st, vfs.d_data, dir); // gcc expands macros in the operands
            emit_chunk(fr.file_id, dir.global_start, plen, line_start_no, plain ? CHK_RAW_COPY_SAFE : CHK_NORMAL, UINT32_MAX);
            if (!plain) { if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false; continue; }
            if (rec_ok && inc_sp - 1 == rec_sp) {
                if (line_start_no < 0x1000000u) {
                    rec_push_act(((uint64_t)plen << 32) | (uint64_t)dir.global_start, 0u,
                                 (line_start_no & 0xFFFFFFu) | ((uint32_t)P1ACT_PRAGMA_PACK << 28));
                } else rec_ok = false;
            }
            continue;
        }
        if (dk == DIR_ENDIF) {
            if (if_sp > 0) if_sp--;
            continue;
        }
        if (dk == DIR_ELIF || dk == DIR_ELIF_0 || dk == DIR_ELIF_1 || dk == DIR_ELSE) {
            // We were executing the TAKEN branch! Jump O(1) directly past matching #endif!
            if (if_sp > 0) {
                uint32_t end_i = if_endif_stk[--if_sp];
                if (end_i < fr.dir_end) {
                    const VfsDirEntry& ed = d_dirs[end_i];
                    uint32_t er = ed.global_end - fr.data_off;
                    if (er > fr.len) er = fr.len;
                    fr.pos = er;
                    fr.line = (ed.end_global_nl - fr.base_nl) + 1;
                    fr.dir_idx = end_i + 1;
                }
            }
            continue;
        }
        if (dk == DIR_IF || dk == DIR_IF_0 || dk == DIR_IF_1 || dk == DIR_IFDEF || dk == DIR_IFNDEF) {
            uint64_t tif0 = d_p1_prof ? clock64() : 0ULL;
            // Evaluate branch chain iteratively with O(1) alt_dir_idx jumps when false!
            uint32_t b_idx = cur_did;
            uint32_t end_i = dir.endif_dir_idx;
            bool taken = false;
            while (b_idx < end_i && b_idx < fr.dir_end) {
                const VfsDirEntry& bd = d_dirs[b_idx];
                uint8_t bk = bd.kind;
                bool cond = false;
                if (bk == DIR_IF_1 || bk == DIR_ELIF_1 || bk == DIR_ELSE) {
                    cond = true;
                } else if (bk == DIR_IF_0 || bk == DIR_ELIF_0) {
                    cond = false;
                } else if (bk == DIR_IFDEF || bk == DIR_IFNDEF) {
                    if (bd.arg_len == 0) { stop(PPE_NO_NAME, line_start_no, bd.global_start, bd.global_end - bd.global_start); break; }
                    int32_t mid = (bd.arg_len > 0)
                                  ? pp_bc_lookup_global(st, sh, vfs.d_data + bd.arg_off, bd.arg_len, bd.arg_hash) : -1;
                    cond = (bk == DIR_IFDEF) ? (mid >= 0) : (mid < 0);
                    if (rec_ok && inc_sp - 1 == rec_sp) {
                        bool is_own_guard = (bk == DIR_IFNDEF && b_idx == d_fdir_start[rec_fid]);
                        if (!is_own_guard) {
                            if (rec_child_inc || rec_had_undef) {
                                rec_ok = false;
                            } else if (mid >= 0) {
                                if (st.macros[mid].def_epoch <= rec_entry_epoch) {
                                    rec_push_dep(bd.arg_hash, st.macros[mid].def_id);
                                }
                            } else {
                                rec_push_dep(bd.arg_hash, UINT32_MAX);
                            }
                        }
                    }
                } else if (bk == DIR_IF || bk == DIR_ELIF) {
                    bool rec_this_if = (rec_ok && inc_sp - 1 == rec_sp);
                    uint32_t* p_dc = d_p1_prof ? &n_if_dir : nullptr;
                    uint32_t* p_fc = d_p1_prof ? &n_if_fb  : nullptr;
                    uint64_t* p_fk = d_p1_prof ? &t_if_fb  : nullptr;
                    uint64_t prev_fk = t_if_fb;
                    int64_t bc_val = 0;
                    if (sh.if_bc && bd.macro_def_id != UINT32_MAX &&
                        pp_eval_if_bc(st, sh, vfs.d_data, if_fc, bd.macro_def_id, bc_val, *s_if_vals)) {
                        cond = (bc_val != 0);
                        if (p_dc) (*p_dc)++;
                        if (rec_this_if) {
                            if (rec_child_inc || rec_had_undef) {
                                rec_ok = false;
                            } else {
                                pp_rec_if_bc_deps_ni(st, sh, vfs.d_data, if_fc, bd.macro_def_id, rec_entry_epoch, rec_deps, rec_ndeps, P1_MAX_REC_DEPS, rec_ok);
                            }
                        }
                    } else {
                        if (rec_this_if) rec_ok = false;
                        const uint32_t if_line = (bd.global_nl - fr.base_nl) + 1;
                        if (const int32_t e = pp_eval_if_dir_ni(st, sh, vfs, fr, bd, b_idx, file_of(fr.file_id), line_of(if_line), (uint32_t)(inc_sp - 1), tu,
                                                                scr, iffb, !is_template_build, cond, p_dc, p_fc, p_fk)) {
                            stop(e, if_line, bd.global_start, bd.global_end - bd.global_start);
                            break;
                        }
                    }
                    if (d_p1_prof && t_if_fb > prev_fk) {
                        uint32_t dfk = (uint32_t)((t_if_fb - prev_fk) >> 10);
                        if (dfk > max_fb_kclk) {
                            max_fb_kclk = dfk;
                            max_fb_off  = bd.arg_off;
                            max_fb_len  = bd.arg_len;
                            max_fb_fid  = (uint32_t)fr.file_id;
                        }
                    }
                }
                if (cond) {
                    // Enter taken branch!
                    uint32_t b_re = bd.global_end - fr.data_off;
                    if (b_re > fr.len) b_re = fr.len;
                    fr.pos = b_re;
                    fr.line = (bd.end_global_nl - fr.base_nl) + 1;
                    fr.dir_idx = b_idx + 1;
                    if (if_sp >= (int)PP_DEEP_IF_DEPTH) { stop(PPE_IF_DEPTH, line_start_no); break; }
                    if_endif_stk[if_sp++] = end_i;
                    taken = true;
                    break;
                }
                // False -> O(1) jump straight to next #elif / #else / #endif!
                uint32_t next_b = bd.alt_dir_idx;
                if (next_b <= b_idx || next_b >= end_i) break;
                b_idx = next_b;
            }
            if (stopped) break;
            if (!taken && end_i < fr.dir_end) {
                // Entire #if..#endif block skipped in O(1)!
                const VfsDirEntry& ed = d_dirs[end_i];
                uint32_t er = ed.global_end - fr.data_off;
                if (er > fr.len) er = fr.len;
                fr.pos = er;
                fr.line = (ed.end_global_nl - fr.base_nl) + 1;
                fr.dir_idx = end_i + 1;
            }
            if (d_p1_prof) t_if += clock64() - tif0;
            continue;
        }
    }

    if (rec_fid >= 0 && p1h.state) {
        st_release_u32(p1h.state + rec_fid, 3u);
    }
    if (!is_template_build) {
        inc_sp = 0;
        emit_chunk(root_fid, 0, 1, 1, CHK_TU_END);
    }
    out_nchunks = nchunks;
    if (d_p1_prof) {
        uint32_t dt_kclk = (uint32_t)((clock64() - t_tu0) >> 10);
        uint32_t old_mx = atomicMax(d_p1_prof + 0, dt_kclk);
        if (dt_kclk > old_mx) {
            d_p1_prof[1] = (uint32_t)root_fid;
            d_p1_prof[2] = (uint32_t)(t_gap >> 10);
            d_p1_prof[3] = (uint32_t)(t_def >> 10);
            d_p1_prof[4] = (uint32_t)(t_inc >> 10);
            d_p1_prof[5] = (uint32_t)(t_if >> 10);
            d_p1_prof[6] = n_dirs_vis;
            d_p1_prof[7] = n_gap_bytes;
            d_p1_prof[8] = nchunks;
            d_p1_prof[9] = n_if_dir;
            d_p1_prof[10] = n_if_fb;
            d_p1_prof[11] = (uint32_t)(t_if_fb >> 10);
            d_p1_prof[12] = max_fb_kclk;
            d_p1_prof[13] = max_fb_off;
            d_p1_prof[14] = max_fb_len;
            d_p1_prof[15] = max_fb_fid;
        }
    }
}

__global__ void k_pp_build_template(
    GpuVfs vfs, PpVfsShared sh,
    PpTuState* __restrict__ d_tmpl_state,
    char* __restrict__ d_scr, uint32_t scr_sz,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    const uint32_t* __restrict__ d_predef_ids,
    uint32_t num_predefs,
    PpChunk* __restrict__ d_tmpl_chunks,
    uint32_t max_tmpl_chunks,
    uint32_t* __restrict__ d_tmpl_nchunks,
    uint32_t* __restrict__ d_tmpl_fids,
    const PpFileErr* __restrict__ d_file_err)
{
    __shared__ PpIfStack  s_if_vals;
    PpScratch scr{d_scr, 0, scr_sz};
    uint32_t nc = 0;
    run_pp_skeleton_one(0, -1, true, vfs, sh, d_tmpl_state[0], scr,
                        d_dirs, total_dirs, d_fdir_s, d_fdir_e, d_fbase_nl, d_file_pure_guard,
                        d_predef_ids, num_predefs, d_tmpl_chunks, max_tmpl_chunks, nc,
                        d_file_err, nullptr, nullptr, nullptr, d_tmpl_fids, nullptr, {}, &s_if_vals);
    *d_tmpl_nchunks = nc;
}

// Pass 0.5a: Mark every macro #define'd or #undef'd outside template files into d_mut_bloom!
// Also detect if any non-guarded template file is #include'd from outside (conservative soundness).
__global__ void k_vfs_mark_mutable_macros(
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    const VfsMacroDef* __restrict__ d_defs,
    const uint32_t* __restrict__ d_tmpl_fids,
    const PpTuState* __restrict__ d_tmpl_state,
    uint32_t* __restrict__ d_mut_bloom,
    uint32_t* __restrict__ d_reinc_tmpl)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;
    bool in_tmpl = (d_tmpl_fids[(uint32_t)fid >> 5] & (1u << ((uint32_t)fid & 31))) != 0;
    if (in_tmpl) return;

    const VfsDirEntry& d = d_dirs[did];
    if (d.kind == DIR_DEFINE && d.macro_def_id != UINT32_MAX) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d_defs[d.macro_def_id].name_hash);
    } else if (d.kind == DIR_UNDEF && d.arg_len > 0) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d.arg_hash);
    } else if ((d.kind == DIR_INCLUDE || d.kind == DIR_INCLUDE_NEXT) && d.resolved_fid >= 0) {
        uint32_t tf = (uint32_t)d.resolved_fid;
        if ((d_tmpl_fids[tf >> 5] & (1u << (tf & 31))) &&
            !(d_tmpl_state[0].pragma_once[tf >> 5] & (1u << (tf & 31)))) {
            atomicOr(d_reinc_tmpl + (tf >> 5), 1u << (tf & 31));
        }
    }
}

__global__ void k_vfs_mark_reinc_tmpl_macros(
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    const VfsMacroDef* __restrict__ d_defs,
    const uint32_t* __restrict__ d_reinc_tmpl,
    uint32_t* __restrict__ d_mut_bloom)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;
    if (!(d_reinc_tmpl[(uint32_t)fid >> 5] & (1u << ((uint32_t)fid & 31)))) return;
    const VfsDirEntry& d = d_dirs[did];
    if (d.kind == DIR_DEFINE && d.macro_def_id != UINT32_MAX) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d_defs[d.macro_def_id].name_hash);
    } else if (d.kind == DIR_UNDEF && d.arg_len > 0) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d.arg_hash);
    }
}

// Pass 0.5b: Parallel fold of DIR_IFDEF / DIR_IFNDEF whose symbol is immutable across all non-template files!
__global__ void k_vfs_fold_tmpl_ifdefs(
    GpuVfs vfs, PpVfsShared sh,
    const PpTuState* __restrict__ d_tmpl_state,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_tmpl_fids,
    const uint32_t* __restrict__ d_mut_bloom,
    uint32_t* __restrict__ d_if_list,
    uint32_t* __restrict__ d_num_ifs,
    uint32_t* __restrict__ d_folded_cnt)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;
    if (d_tmpl_fids[(uint32_t)fid >> 5] & (1u << ((uint32_t)fid & 31))) return;

    VfsDirEntry& d = d_dirs[did];
    if (d.kind == DIR_IFDEF || d.kind == DIR_IFNDEF) {
        if (d.arg_len > 0 && !bloom_test_ldg(d_mut_bloom, PP_GBLOOM_MASK, d.arg_hash)) {
            const PpTuState& ts = d_tmpl_state[0];
            bool is_def = (bloom_test(ts.bloom, PP_BLOOM_MASK, d.arg_hash) &&
                           pp_find_macro_epoch(ts, sh, vfs.d_data + d.arg_off, d.arg_len, d.arg_hash, ts.epoch) >= 0);
            bool cond = (d.kind == DIR_IFDEF) ? is_def : !is_def;
            d.kind = cond ? DIR_IF_1 : DIR_IF_0;
            if (d_folded_cnt) atomicAdd(d_folded_cnt, 1u);
        }
    } else if (d.kind == DIR_IF || d.kind == DIR_ELIF) {
        uint32_t pos = atomicAdd(d_num_ifs, 1u);
        d_if_list[pos] = did;
    }
}

// Pass 0.5c: Zero-divergence work-stealing evaluator folding template-pure #if/#elif (e.g. IS_ENABLED(CONFIG_*))!
__global__ __launch_bounds__(1, 16) void k_vfs_fold_tmpl_ifs(
    GpuVfs vfs, PpVfsShared sh,
    const PpTuState* __restrict__ d_tmpl_state,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint32_t* __restrict__ d_gbloom,
    const uint32_t* __restrict__ d_mut_bloom,
    const uint32_t* __restrict__ d_if_list,
    uint32_t num_ifs,
    uint32_t* __restrict__ d_next_if,
    char* __restrict__ d_scr_all,
    uint32_t scr_per_worker,
    uint32_t* __restrict__ d_folded_cnt)
{
    uint32_t wid = blockIdx.x;
    PpScratch scr{d_scr_all + (size_t)wid * scr_per_worker, 0, scr_per_worker};
    const PpTuState& ts = d_tmpl_state[0];

    while (true) {
        uint32_t slot = atomicAdd(d_next_if, 1u);
        if (slot >= num_ifs) break;
        uint32_t did = d_if_list[slot];
        VfsDirEntry& d = d_dirs[did];
        int32_t fid = d_owner_fid[did];
        if (fid < 0) continue;

        const VfsFileEntry& f = vfs.d_files[fid];
        const char* s = vfs.d_data + f.data_off;
        uint32_t b_re = d.global_end - f.data_off;
        if (b_re > f.data_len) b_re = f.data_len;
        uint32_t dp = (d.global_hash - f.data_off) + 1;
        while (dp < b_re && (s[dp] == ' ' || s[dp] == '\t')) dp++;
        while (dp < b_re && is_ident_cont_ch((unsigned char)s[dp])) dp++;
        uint32_t rest_e = b_re;
        if (rest_e > dp && s[rest_e - 1] == '\n') rest_e--;
        uint32_t rlen = (rest_e > dp) ? (rest_e - dp) : 0;

        scr.pos = 0;
        uint32_t cap = 0;
        char* cl = scr.alloc(rlen + 32, cap);
        uint32_t cln = 0;
        pp_strip_comments_and_splice(s + dp, rlen, cl, cap, cln);

        bool hit_mut = false;
        int64_t val = pp_eval_if_expr_track_mut(ts, sh, vfs, fid, (d.global_nl - d_fbase_nl[fid]) + 1,
                                                cl, cln, scr, d_gbloom, d_mut_bloom, hit_mut);
        if (!hit_mut) {
            if (d.kind == DIR_IF) d.kind = (val != 0) ? DIR_IF_1 : DIR_IF_0;
            else if (d.kind == DIR_ELIF) d.kind = (val != 0) ? DIR_ELIF_1 : DIR_ELIF_0;
            if (d_folded_cnt) atomicAdd(d_folded_cnt, 1u);
        }
    }
}

// Pass 0.5d: Parallel #if/#elif -> 16-byte Bytecode Compiler (runs ONCE on all cores)
struct IfBcCompiler {
    const char* data;
    uint32_t    p;
    uint32_t    end;
    IfBcInst*   out;
    uint32_t    cnt;
    uint32_t    cap;
    bool        ok;
    const GpuVfs* vfs;
    int32_t     fid;
    uint8_t        chars;
    // For the value of a macro:
    const VfsMacroDef*   macro  = nullptr;
    const VfsMacroParam* params = nullptr;
    bool                 apart  = true; // each parameter is in parentheses

    // Is data[s, e) a number, a name, a call, or in parentheses? Only then can its value stand for it wherever it is.
    __device__ bool whole(uint32_t s, uint32_t e) const {
        while (s < e && is_space_ch((unsigned char)data[s])) s++;
        while (e > s && is_space_ch((unsigned char)data[e - 1u])) e--;
        if (s >= e) return false;
        while (s < e && is_ident_cont_ch((unsigned char)data[s])) s++;
        while (s < e && is_space_ch((unsigned char)data[s])) s++;
        if (s == e) return true;
        if (data[s] != '(') return false;
        for (int open = 0; s < e; s++) {
            if (data[s] == '(') open++;
            else if (data[s] == ')' && --open == 0) return s + 1u == e;
        }
        return false;
    }
    // `( arg, arg )` at p, without the first parenthesis
    __device__ bool arguments(int depth, uint32_t& n, bool& all_whole) {
        n = 0u; all_whole = true;
        skip_ws();
        if (p < end && data[p] == ')') { p++; return ok; }
        while (true) {
            const uint32_t s = p;
            parse_expr(depth + 1);
            if (!ok || ++n > 8u) return false;
            all_whole &= whole(s, p);
            skip_ws();
            if (p >= end || (data[p] != ',' && data[p] != ')')) return false;
            if (data[p++] == ')') return ok;
        }
    }
    // `_AC(number, suffix)`, whose parts are pasted
    __device__ bool linux_constant() {
        skip_ws();
        const uint32_t s = p;
        while (p < end && is_ident_cont_ch((unsigned char)data[p])) p++;
        PpIfVal v{0, false};
        const int32_t param = param_of(s, p);
        if (param < 0 && !pp_parse_simple_int_lit(data + s, p - s, v)) return false;
        skip_ws();
        if (p >= end || data[p++] != ',') return false;
        skip_ws();
        bool u = false;
        const uint32_t from = p;
        for (; p < end && is_ident_cont_ch((unsigned char)data[p]); p++) {
            if (data[p] == 'U' || data[p] == 'u') u = true;
            else if (data[p] != 'L' && data[p] != 'l') return false;
        }
        skip_ws();
        if (p == from || p >= end || data[p++] != ')') return false;
        if (param >= 0) emit(IBC_PARAM, 0u, 0u, (uint32_t)param); else emit(IBC_PUSH_INT, v.is_u ? 1u : 0u, (uint64_t)v.val);
        emit(IBC_AC, u ? 1u : 0u);
        return ok;
    }
    __device__ int32_t param_of(uint32_t s, uint32_t e) const {
        for (int32_t k = 0; macro && k < macro->num_params; k++) {
            const VfsMacroParam& q = params[macro->param_start + k];
            if (q.len == e - s && dev_streq(data + q.off, q.len, data + s, e - s)) return k;
        }
        return -1;
    }

    __device__ void skip_ws() {
        while (p < end) {
            char c = data[p];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { p++; continue; }
            if (c == '\\' && p + 1 < end && data[p + 1] == '\n') { p += 2; continue; }
            if (c == '/' && p + 1 < end && data[p + 1] == '/') { p = end; break; }
            if (c == '/' && p + 1 < end && data[p + 1] == '*') {
                p += 2;
                while (p + 1 < end && !(data[p] == '*' && data[p + 1] == '/')) p++;
                if (p + 1 < end) p += 2;
                else { ok = false; break; }
                continue;
            }
            break;
        }
    }

    __device__ uint32_t emit(uint8_t op, uint8_t flags = 0, uint64_t val = 0, uint32_t aux = 0, uint16_t len = 0) {
        if (cnt >= cap) { ok = false; return 0; }
        uint32_t idx = cnt++;
        out[idx] = {val, aux, len, op, flags};
        return idx;
    }

    __device__ bool match_op(const char* op, uint32_t olen) {
        skip_ws();
        if (p + olen > end) return false;
        for (uint32_t i = 0; i < olen; i++) if (data[p + i] != op[i]) return false;
        if (olen == 1u) {
            char c = op[0], nx = (p + 1 < end) ? data[p + 1] : 0;
            if ((c == '<' || c == '>') && (nx == c || nx == '=')) return false;
            if ((c == '&' || c == '|') && nx == c) return false;
            if ((c == '=' || c == '!') && nx == '=') return false;
            if ((c == '+' || c == '-') && nx == c) { ok = false; return false; } // `++` and `--` are no operators here
        }
        p += olen;
        return true;
    }

    __device__ void parse_expr(int depth) {
        if (!ok || depth > 12) { ok = false; return; }
        parse_ternary(depth);
    }

    // __has_include(<x>) and its relatives, when the operand is plain.
    __device__ void has(uint8_t id, uint64_t h, uint32_t ns, uint32_t nl) {
        ok = false;
        while (p < end && is_space_ch((unsigned char)data[p])) p++;
        if (p >= end || data[p] != '(') return;
        for (p++; p < end && is_space_ch((unsigned char)data[p]); p++) {}
        if (p >= end) return;
        bool yes;
        if (id == PPB_HAS_INCLUDE || id == PPB_HAS_INCLUDE_NEXT) {
            const char open = data[p], close = open == '<' ? '>' : '"';
            if (open != '<' && open != '"') return;
            const uint32_t s = ++p;
            while (p < end && data[p] != close && data[p] != '\n') p++;
            if (p >= end || data[p] != close) return;
            yes = vfs_resolve_include(*vfs, fid, data + s, p - s, open == '"', id == PPB_HAS_INCLUDE_NEXT, -1) >= 0;
            if (!yes) return; // the slower way asks the host whether there is one
            p++;
        } else {
            const uint32_t s = p;
            while (p < end && is_ident_cont_ch((unsigned char)data[p])) p++;
            if (p == s) return;
            yes = id == PPB_HAS_BUILTIN ? pp_has_builtin_ni(data + s, p - s) : id == PPB_HAS_ATTRIBUTE && pp_has_attribute_ni(data + s, p - s);
        }
        while (p < end && is_space_ch((unsigned char)data[p])) p++;
        if (p >= end || data[p] != ')') return;
        p++;
        ok = true;
        emit(IBC_HAS, yes ? 1u : 0u, h, ns, (uint16_t)nl);
    }

    __device__ void parse_primary(int depth) {
        skip_ws();
        if (!ok || p >= end) { ok = false; return; }
        unsigned char c = (unsigned char)data[p];
        if (c == '(') {
            p++;
            parse_expr(depth + 1);
            skip_ws();
            if (p >= end || data[p] != ')') { ok = false; return; }
            p++;
            return;
        }
        if (c == '\'') {
            p++;
            int64_t cv = 0;
            if (!pp_char_value(data, p, end, 0, chars, cv)) { ok = false; return; }
            emit(IBC_PUSH_INT, 0u, (uint64_t)cv);
            return;
        }
        if (is_digit_ch(c)) {
            uint64_t v = 0; bool is_u = false;
            if (c == '0' && p + 1 < end && (data[p + 1] == 'x' || data[p + 1] == 'X')) {
                p += 2;
                while (p < end && is_xdigit_ch((unsigned char)data[p])) {
                    char ch = data[p++];
                    uint64_t d = (ch >= '0' && ch <= '9') ? (ch - '0') : (ch >= 'a' && ch <= 'f') ? (ch - 'a' + 10) : (ch - 'A' + 10);
                    v = (v << 4) | d;
                }
            } else if (c == '0' && p + 1 < end && (data[p + 1] == 'b' || data[p + 1] == 'B')) {
                p += 2;
                while (p < end && (data[p] == '0' || data[p] == '1')) v = (v << 1) | (data[p++] - '0');
            } else if (c == '0') {
                p++;
                while (p < end && data[p] >= '0' && data[p] <= '7') v = (v << 3) | (data[p++] - '0');
            } else {
                while (p < end && is_digit_ch((unsigned char)data[p])) v = v * 10ULL + (data[p++] - '0');
            }
            while (p < end && (data[p] == 'u' || data[p] == 'U' || data[p] == 'l' || data[p] == 'L')) {
                if (data[p] == 'u' || data[p] == 'U') is_u = true;
                p++;
            }
            if (p < end && (is_ident_cont_ch((unsigned char)data[p]) || data[p] == '.')) { ok = false; return; }
            if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
            emit(IBC_PUSH_INT, is_u ? 1u : 0u, v);
            return;
        }
        if (is_ident_start_ch(c)) {
            uint32_t ns = p;
            uint64_t h = 14695981039346656037ULL;
            while (p < end && is_ident_cont_ch((unsigned char)data[p])) {
                h ^= (unsigned char)data[p++]; h *= 1099511628211ULL;
            }
            if (p < end && (data[p] == '\\' || data[p] == '\'')) { ok = false; return; } // line-spliced, or the prefix of a character
            uint32_t nl = p - ns;
            if (nl > 65535u) { ok = false; return; }
            if (const int32_t k = param_of(ns, p); k >= 0) {
                uint32_t l = ns, r = p;
                while (l > 0u && is_space_ch((unsigned char)data[l - 1u])) l--;
                while (r < end && is_space_ch((unsigned char)data[r])) r++;
                apart &= l > macro->body_off && data[l - 1u] == '(' && r < end && data[r] == ')';
                if (r < end && data[r] == '(') { ok = false; return; } // the argument is called
                emit(IBC_PARAM, 0u, 0u, (uint32_t)k);
                return;
            }
            if (macro && nl == 7u && dev_streq_cstr(data + ns, 7u, "defined")) { ok = false; return; }
            if (nl == 7u && c == 'd' && dev_streq_cstr(data + ns, 7u, "defined")) {
                skip_ws();
                bool par = false;
                if (p < end && data[p] == '(') { par = true; p++; skip_ws(); }
                if (p >= end || !is_ident_start_ch((unsigned char)data[p])) { ok = false; return; }
                uint32_t ms = p;
                uint64_t mh = 14695981039346656037ULL;
                while (p < end && is_ident_cont_ch((unsigned char)data[p])) {
                    mh ^= (unsigned char)data[p++]; mh *= 1099511628211ULL;
                }
                if (p < end && data[p] == '\\') { ok = false; return; }
                uint32_t ml = p - ms;
                if (par) { skip_ws(); if (p >= end || data[p] != ')') { ok = false; return; } p++; }
                if (ml == 0 || ml > 65535u) { ok = false; return; }
                emit(IBC_PUSH_DEFINED, 0u, mh, ms, (uint16_t)ml);
                return;
            }
            const uint8_t bi = pp_builtin_id(data + ns, nl);
            if (bi != PPB_NONE && bi < PPB_HAS_INCLUDE) { ok = false; return; }
            if (macro && bi != PPB_NONE && bi != PPB_HAS_BUILTIN && bi != PPB_HAS_ATTRIBUTE) { ok = false; return; } // depends on the file that uses it
            if (bi != PPB_NONE) { has(bi, h, ns, nl); return; }
            skip_ws();
            if (p < end && data[p] == '(') {
                uint32_t arg_s = ++p;
                int pd = 1;
                while (p < end && pd > 0) {
                    char ch = data[p];
                    if (ch == '\\' && p + 1 < end && data[p + 1] == '\n') { p += 2; continue; }
                    if (ch == '"' || ch == '\'' || ch == '\\' || ch == '/') { ok = false; return; }
                    if (ch == '(') pd++;
                    else if (ch == ')') pd--;
                    p++;
                }
                if (pd != 0) { ok = false; return; }
                uint32_t arg_e = p - 1u;

                // 1) __GNUC_PREREQ(maj, min)
                if (nl == 13u && dev_streq_cstr(data + ns, 13u, "__GNUC_PREREQ")) {
                    uint32_t comma = arg_e;
                    for (uint32_t q = arg_s; q < arg_e; q++) if (data[q] == ',') { comma = q; break; }
                    if (comma < arg_e) {
                        PpIfVal majv, minv;
                        if (pp_parse_simple_int_lit(data + arg_s, comma - arg_s, majv) &&
                            pp_parse_simple_int_lit(data + comma + 1u, arg_e - (comma + 1u), minv)) {
                            uint64_t ver = (uint64_t)((majv.val << 16) + minv.val);
                            emit(IBC_CALL_GNUC_PRQ, 0u, ver);
                            return;
                        }
                    }
                    ok = false; return;
                }
                // 2) Linux kconfig IS_ENABLED / IS_BUILTIN / IS_MODULE / IS_REACHABLE(OPT)
                uint8_t kcfg = 0;
                if (nl == 10u && dev_streq_cstr(data + ns, 10u, "IS_ENABLED")) kcfg = IFK_IS_ENABLED;
                else if (nl == 10u && dev_streq_cstr(data + ns, 10u, "IS_BUILTIN")) kcfg = IFK_IS_BUILTIN;
                else if (nl == 9u && dev_streq_cstr(data + ns, 9u, "IS_MODULE")) kcfg = IFK_IS_MODULE;
                else if (nl == 12u && dev_streq_cstr(data + ns, 12u, "IS_REACHABLE")) kcfg = IFK_IS_REACHABLE;
                if (kcfg) {
                    uint32_t as = arg_s, ae = arg_e;
                    while (as < ae && is_space_ch((unsigned char)data[as])) as++;
                    while (ae > as && is_space_ch((unsigned char)data[ae - 1])) ae--;
                    uint32_t al = ae - as;
                    if (al > 0 && al <= 112u && is_ident_start_ch((unsigned char)data[as])) {
                        bool all_id = true;
                        uint64_t oh = 14695981039346656037ULL;
                        for (uint32_t q = as; q < ae; q++) {
                            unsigned char ch = (unsigned char)data[q];
                            if (!is_ident_cont_ch(ch)) { all_id = false; break; }
                            oh ^= ch; oh *= 1099511628211ULL;
                        }
                        if (all_id) {
                            uint64_t mh = oh;
                            const char sfx[7] = {'_','M','O','D','U','L','E'};
                            for (int q = 0; q < 7; q++) { mh ^= (unsigned char)sfx[q]; mh *= 1099511628211ULL; }
                            emit(IBC_CALL_KCFG, kcfg, oh, as, (uint16_t)al);
                            emit(IBC_ARG_HASH2, 0u, mh);
                            return;
                        }
                    }
                    ok = false; return;
                }
                // 3) glibc __GLIBC_USE(F)
                if (nl == 11u && dev_streq_cstr(data + ns, 11u, "__GLIBC_USE")) {
                    uint32_t as = arg_s, ae = arg_e;
                    while (as < ae && is_space_ch((unsigned char)data[as])) as++;
                    while (ae > as && is_space_ch((unsigned char)data[ae - 1])) ae--;
                    uint32_t al = ae - as;
                    if (al > 0 && al <= 112u && is_ident_start_ch((unsigned char)data[as])) {
                        bool all_id = true;
                        uint64_t ph = 14695981039346656037ULL;
                        const char pfx[12] = {'_','_','G','L','I','B','C','_','U','S','E','_'};
                        for (int q = 0; q < 12; q++) { ph ^= (unsigned char)pfx[q]; ph *= 1099511628211ULL; }
                        for (uint32_t q = as; q < ae; q++) {
                            unsigned char ch = (unsigned char)data[q];
                            if (!is_ident_cont_ch(ch)) { all_id = false; break; }
                            ph ^= ch; ph *= 1099511628211ULL;
                        }
                        if (all_id) {
                            emit(IBC_CALL_PFX_PASTE, 0u, ph, as, (uint16_t)al);
                            return;
                        }
                    }
                    ok = false; return;
                }
                // 4) Any other call, with the values of its arguments if they are expressions
                {
                    const uint32_t after = p, before = cnt;
                    const bool was_apart = apart;
                    uint32_t n = 0u;
                    bool all_whole = true;
                    p = arg_s;
                    if (nl == 3u && dev_streq_cstr(data + ns, 3u, "_AC")) { if (linux_constant() && p == after) return; }
                    else if (arguments(depth, n, all_whole) && p == after) { emit(IBC_CALL, (uint8_t)(n << 1 | (all_whole ? 1u : 0u)), h, ns, (uint16_t)nl); return; }
                    ok = true; p = after; cnt = before; apart = was_apart;
                    if (macro) { ok = false; return; }
                }
                // An argument that is no expression, as in __glibc_has_attribute(name): fine if the macro doesn't use it
                emit(IBC_CALL_UNDEF_CHK, 0u, h, ns, (uint16_t)nl);
                return;
            }
            emit(IBC_PUSH_IDENT, 0u, h, ns, (uint16_t)nl);
            return;
        }
        ok = false;
    }

    __device__ void parse_unary(int depth) {
        skip_ws();
        if (!ok || p >= end) { ok = false; return; }
        char c = data[p];
        if ((c == '+' || c == '-') && p + 1 < end && data[p + 1] == c) { ok = false; return; }
        if (c == '+') { p++; parse_unary(depth + 1); return; }
        if (c == '-') { p++; parse_unary(depth + 1); emit(IBC_UNARY, 1u); return; }
        if (c == '~') { p++; parse_unary(depth + 1); emit(IBC_UNARY, 2u); return; }
        if (c == '!' && (p + 1 >= end || data[p + 1] != '=')) {
            p++;
            uint32_t before = cnt;
            parse_unary(depth + 1);
            // Fuse `!defined(X)` into single IBC_PUSH_DEFINED(flags^1)!
            if (ok && cnt == before + 1u && out[before].op == IBC_PUSH_DEFINED) {
                out[before].flags ^= 1u;
            } else {
                emit(IBC_UNARY, 3u);
            }
            return;
        }
        parse_primary(depth);
    }
    __device__ void parse_mul(int d) {
        parse_unary(d);
        while (ok) {
            if (match_op("*", 1)) { parse_unary(d); emit(IBC_BINOP, IOP_MUL); }
            else if (match_op("/", 1)) { parse_unary(d); emit(IBC_BINOP, IOP_DIV); }
            else if (match_op("%", 1)) { parse_unary(d); emit(IBC_BINOP, IOP_MOD); }
            else break;
        }
    }
    __device__ void parse_add(int d) {
        parse_mul(d);
        while (ok) {
            if (match_op("+", 1)) { parse_mul(d); emit(IBC_BINOP, IOP_ADD); }
            else if (match_op("-", 1)) { parse_mul(d); emit(IBC_BINOP, IOP_SUB); }
            else break;
        }
    }
    __device__ void parse_shift(int d) {
        parse_add(d);
        while (ok) {
            if (match_op("<<", 2)) { parse_add(d); emit(IBC_BINOP, IOP_SHL); }
            else if (match_op(">>", 2)) { parse_add(d); emit(IBC_BINOP, IOP_SHR); }
            else break;
        }
    }
    __device__ void parse_rel(int d) {
        parse_shift(d);
        while (ok) {
            if (match_op("<=", 2)) { parse_shift(d); emit(IBC_BINOP, IOP_LE); }
            else if (match_op(">=", 2)) { parse_shift(d); emit(IBC_BINOP, IOP_GE); }
            else if (match_op("<", 1)) { parse_shift(d); emit(IBC_BINOP, IOP_LT); }
            else if (match_op(">", 1)) { parse_shift(d); emit(IBC_BINOP, IOP_GT); }
            else break;
        }
    }
    __device__ void parse_eq(int d) {
        parse_rel(d);
        while (ok) {
            if (match_op("==", 2)) { parse_rel(d); emit(IBC_BINOP, IOP_EQ); }
            else if (match_op("!=", 2)) { parse_rel(d); emit(IBC_BINOP, IOP_NE); }
            else break;
        }
    }
    __device__ void parse_bitand(int d) { parse_eq(d); while (ok && match_op("&", 1)) { parse_eq(d); emit(IBC_BINOP, IOP_BAND); } }
    __device__ void parse_bitxor(int d) { parse_bitand(d); while (ok && match_op("^", 1)) { parse_bitand(d); emit(IBC_BINOP, IOP_BXOR); } }
    __device__ void parse_bitor(int d)  { parse_bitxor(d); while (ok && match_op("|", 1)) { parse_bitxor(d); emit(IBC_BINOP, IOP_BOR); } }
    __device__ void parse_land(int d) {
        parse_bitor(d);
        while (ok && match_op("&&", 2)) {
            uint32_t jz = emit(IBC_JZ_KEEP);
            parse_bitor(d);
            emit(IBC_TO_BOOL);
            if (ok) out[jz].aux = cnt;
        }
    }
    __device__ void parse_lor(int d) {
        parse_land(d);
        while (ok && match_op("||", 2)) {
            uint32_t jnz = emit(IBC_JNZ_KEEP);
            parse_land(d);
            emit(IBC_TO_BOOL);
            if (ok) out[jnz].aux = cnt;
        }
    }
    __device__ void parse_ternary(int d) {
        parse_lor(d);
        if (ok && match_op("?", 1)) ok = false; // the type depends on both operands, which jumps can't express
    }
};

// The same for the values of macros, where they can stand for the macro in any expression.
__global__ void k_vfs_compile_macros(
    GpuVfs vfs, VfsMacroDef* __restrict__ d_defs, uint32_t num_defs, const VfsMacroParam* __restrict__ d_params, const char* __restrict__ d_text,
    IfBcInst* __restrict__ d_if_bc, uint32_t* __restrict__ d_bc_bump, uint32_t max_if_bc, uint8_t chars)
{
    // Each worker needs a whole stack, so there are not as many as macros.
    for (uint32_t id = blockIdx.x * blockDim.x + threadIdx.x; id < num_defs; id += gridDim.x * blockDim.x) {
    VfsMacroDef& m = d_defs[id];
    if (m.body_len == 0u || m.body_len > 256u || (m.flags & (VMD_HAS_HASH | VMD_SIMPLE_INT)) || m.is_variadic || m.num_params > 8) continue;
    IfBcInst tmp[32];
    IfBcCompiler comp{d_text, m.body_off, m.body_off + m.body_len, tmp, 0u, 31u, true, &vfs, -1, chars, &m, d_params};
    if (!comp.whole(comp.p, comp.end)) continue;
    comp.parse_expr(0);
    comp.skip_ws();
    if (!comp.ok || comp.p != comp.end || comp.cnt == 0u) continue;
    tmp[comp.cnt++] = {0ULL, 0u, 0u, IBC_END, 0u};
    const uint32_t base = atomicAdd(d_bc_bump, comp.cnt);
    if (base + comp.cnt > max_if_bc) return;
    for (uint32_t k = 0; k < comp.cnt; k++) d_if_bc[base + k] = tmp[k];
    m.if_args_apart = comp.apart;
    m.if_bc = base + 1u;
    }
}

__global__ void k_vfs_compile_ifs(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const uint32_t* __restrict__ d_if_list,
    uint32_t num_ifs,
    IfBcInst* __restrict__ d_if_bc,
    uint32_t* __restrict__ d_bc_bump,
    uint32_t max_if_bc,
    const int32_t* __restrict__ d_owner_fid,
    uint8_t chars)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_ifs) return;
    uint32_t did = d_if_list[idx];
    VfsDirEntry& d = d_dirs[did];
    if (d.kind != DIR_IF && d.kind != DIR_ELIF) return;
    if (d.arg_len == 0 || d.arg_off + d.arg_len > vfs.data_size) return;

    IfBcInst tmp[48];
    IfBcCompiler comp{vfs.d_data, d.arg_off, d.arg_off + d.arg_len, tmp, 0u, 47u, true, &vfs, d_owner_fid[did], chars};
    comp.parse_expr(0);
    comp.skip_ws();
    if (!comp.ok || comp.p != comp.end || comp.cnt == 0) return;
    tmp[comp.cnt++] = {0ULL, 0u, 0u, IBC_END, 0u};

    uint32_t base = atomicAdd(d_bc_bump, comp.cnt);
    if (base + comp.cnt > max_if_bc) return;
    for (uint32_t k = 0; k < comp.cnt; k++) d_if_bc[base + k] = tmp[k];
    d.macro_def_id = base;
}

// Vectorized 240 GB/s template clone into all TUs in wave (1 block per TU!)
__global__ void k_pp_clone_template(
    const PpTuState* __restrict__ d_tmpl,
    PpTuState* __restrict__ d_states,
    uint32_t num_tus,
    uint32_t once_words,
    const uint32_t* __restrict__ d_tu_list = nullptr)
{
    uint32_t idx = blockIdx.x;
    if (idx >= num_tus) return;
    uint32_t tu = d_tu_list ? d_tu_list[idx] : idx;
    const PpTuState& src = d_tmpl[0];
    PpTuState& dst = d_states[tu];

    // Copy hash_head (uint4 vectorized)
    uint32_t h8 = src.hash_cap >> 3;
    const uint4* hs = (const uint4*)src.hash_head;
    uint4*       hd = (uint4*)dst.hash_head;
    for (uint32_t i = threadIdx.x; i < h8; i += blockDim.x) hd[i] = hs[i];

    // Copy active PpMacroVer entries (16B each == uint4!)
    uint32_t nm = src.num_macros;
    const uint4* ms = (const uint4*)src.macros;
    uint4*       md = (uint4*)dst.macros;
    for (uint32_t i = threadIdx.x; i < nm; i += blockDim.x) md[i] = ms[i];

    // Copy 16KB Bloom filter (uint4 vectorized)
    uint32_t b4 = PP_BLOOM_WORDS >> 2;
    const uint4* bs = (const uint4*)src.bloom;
    uint4*       bd = (uint4*)dst.bloom;
    for (uint32_t i = threadIdx.x; i < b4; i += blockDim.x) bd[i] = bs[i];

    // Copy pragma_once bitset
    for (uint32_t i = threadIdx.x; i < once_words; i += blockDim.x) { dst.pragma_once[i] = src.pragma_once[i]; dst.seen[i] = src.seen[i]; }

    if (threadIdx.x == 0) {
        dst.num_macros = src.num_macros;
        dst.epoch      = src.epoch;
        dst.err_code   = 0;
    }
}

// Outlined cold helper for unbalanced-paren continuation scan (keeps k_pp_skeleton_fast hot loop tiny!)

// 32-lane warp-parallel dep verification for cached p1hdr headers!
__device__ __forceinline__ bool pp_verify_deps_warp(
    uint32_t lane, const PpTuState& st, const PpVfsShared& sh,
    const HdrCacheDep* deps, uint32_t d0, uint32_t dc)
{
    bool ok = true;
    uint32_t hmask = st.hash_cap - 1u;
    for (uint32_t k = lane; k < dc; k += 32u) {
        if (!ok) continue;
        HdrCacheDep dep = deps[d0 + k];
        if (dep.def_id == UINT32_MAX) {
            if (bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) {
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
                uint16_t tag = (uint16_t)(dep.hash >> 32);
                while (cur != PP_HASH_EMPTY) {
                    uint4 raw = *(const uint4*)(st.macros + cur);
                    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && sh.defs[raw.x].name_hash == dep.hash) {
                        ok = false; break;
                    }
                    cur = (uint16_t)(raw.w & 0xFFFFu);
                }
            }
        } else {
            if (!bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) { ok = false; continue; }
            uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
            uint16_t tag = (uint16_t)(dep.hash >> 32);
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(st.macros + cur);
                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dep.def_id) {
                    found = true; break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
            if (!found) ok = false;
        }
    }
    return __all_sync(0xFFFFFFFFu, ok);
}

// Outlined cold Pass 1 recording helpers (keeps k_pp_skeleton_fast main directive loop <40KB for 32KB L0 I-cache!)
__device__ __forceinline__ void pp_rec_push_dep_h(
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps, bool& rec_ok, uint64_t dh, uint32_t ddid)
{
    if (!rec_ok) return;
    for (uint32_t k = 0; k < rec_ndeps; k++) {
        if (rec_deps[k].hash == dh) { if (rec_deps[k].def_id != ddid) rec_ok = false; return; }
    }
    if (rec_ndeps < max_deps) rec_deps[rec_ndeps++] = {dh, ddid, 0u};
    else rec_ok = false;
}

__device__ __noinline__ void pp_rec_if_bc_deps_ni(
    const PpTuState& lst, const PpVfsShared& sh, const char* vfs_data,
    const PpIfFastCache& if_fc, uint32_t bc_off, uint32_t rec_entry_epoch,
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps, bool& rec_ok)
{
    // The code of the condition, and then of the macros in it
    static constexpr uint32_t MOST = 32u;
    uint32_t code[MOST], n_code = 1u;
    code[0] = bc_off;
    const char* const file_text = vfs_data;
    auto add_macro = [&](const VfsMacroDef& m) {
        for (uint32_t k = 0u; k < n_code; k++) if (code[k] == m.if_bc - 1u) return;
        if (n_code < MOST) code[n_code++] = m.if_bc - 1u; else rec_ok = false;
    };
    for (uint32_t c = 0u; c < n_code; c++)
    for (uint32_t q = 0; rec_ok; q++) {
        const IfBcInst* bc = sh.if_bc + code[c];
        vfs_data = c ? sh.text : file_text;
        IfBcInst bi = bc[q];
        if (bi.op == IBC_END) break;
        if (bi.op == IBC_AC) {
            const int32_t mid = pp_bc_lookup_global(lst, sh, "_AC", 3u, fnv1a_hash("_AC", 3u));
            if (mid < 0) rec_ok = false;
            else if (lst.macros[mid].def_epoch <= rec_entry_epoch) pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, sh.defs[lst.macros[mid].def_id].name_hash, lst.macros[mid].def_id);
        } else if (bi.op == IBC_PUSH_DEFINED || bi.op == IBC_PUSH_IDENT || bi.op == IBC_CALL_UNDEF_CHK || bi.op == IBC_CALL) {
            int32_t mid = pp_bc_lookup_global(lst, sh, vfs_data + bi.aux, bi.len, bi.val);
            if (mid >= 0) {
                const VfsMacroDef& dm = sh.defs[lst.macros[mid].def_id];
                if (bi.op == IBC_PUSH_IDENT ? dm.num_params < 0 && !(dm.flags & VMD_SIMPLE_INT) : bi.op == IBC_CALL && !(dm.extra_flags & VMDX_FUNC_CONST_INT)) {
                    if (dm.if_bc) add_macro(dm); else rec_ok = false;
                }
                if (lst.macros[mid].def_epoch <= rec_entry_epoch)
                    pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, lst.macros[mid].def_id);
            } else pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, UINT32_MAX);
        } else if (bi.op == IBC_CALL_GNUC_PRQ) {
            if (if_fc.mid_gnuc >= 0 && lst.macros[if_fc.mid_gnuc].def_epoch <= rec_entry_epoch)
                pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, sh.defs[lst.macros[if_fc.mid_gnuc].def_id].name_hash, lst.macros[if_fc.mid_gnuc].def_id);
            if (if_fc.mid_gnuc_minor >= 0 && lst.macros[if_fc.mid_gnuc_minor].def_epoch <= rec_entry_epoch)
                pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, sh.defs[lst.macros[if_fc.mid_gnuc_minor].def_id].name_hash, lst.macros[if_fc.mid_gnuc_minor].def_id);
        } else if (bi.op == IBC_CALL_KCFG) {
            uint64_t h_mod = bc[++q].val;
            int32_t m1 = pp_bc_lookup_global(lst, sh, vfs_data + bi.aux, bi.len, bi.val);
            if (m1 >= 0) { if (lst.macros[m1].def_epoch <= rec_entry_epoch) pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, lst.macros[m1].def_id); }
            else pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, UINT32_MAX);
            int32_t m2 = pp_bc_lookup_joined(lst, sh, vfs_data + bi.aux, bi.len, h_mod, false);
            if (m2 >= 0) { if (lst.macros[m2].def_epoch <= rec_entry_epoch) pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, h_mod, lst.macros[m2].def_id); }
            else pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, h_mod, UINT32_MAX);
            if (bi.flags == IFK_IS_REACHABLE) rec_ok = false;
        } else if (bi.op == IBC_CALL_PFX_PASTE) {
            int32_t m1 = pp_bc_lookup_joined(lst, sh, vfs_data + bi.aux, bi.len, bi.val, true);
            if (m1 >= 0) { if (lst.macros[m1].def_epoch <= rec_entry_epoch) pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, lst.macros[m1].def_id); }
            else pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, UINT32_MAX);
        }
    }
}

__device__ __noinline__ bool pp_check_if_fb_cache_ni(
    const PpTuState& lst, const PpVfsShared& sh, const PpIfFbCache& iffb, uint32_t b_idx,
    bool rec_this_if, bool rec_child_inc, bool rec_had_undef, uint32_t rec_entry_epoch,
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps, bool& rec_ok, bool& out_cond)
{
    if (!iffb.state) return false;
    uint32_t hmask = lst.hash_cap - 1u;
    for (uint32_t w = 0; w < 2u; w++) {
        uint32_t sl = b_idx * 2u + w;
        if (ld_acquire_u32(iffb.state + sl) != 2u) continue;
        PpIfFbMeta fm = iffb.meta[sl];
        if (pp_verify_dep_list_serial(lst, sh, iffb.deps, fm.dep_off, fm.dep_cnt)) {
            out_cond = (fm.res_bool != 0);
            if (rec_this_if) {
                if (rec_child_inc || rec_had_undef) rec_ok = false;
                else {
                    for (uint32_t dk_i = 0; dk_i < fm.dep_cnt && rec_ok; dk_i++) {
                        HdrCacheDep dp = iffb.deps[fm.dep_off + dk_i];
                        if (dp.def_id == UINT32_MAX) {
                            pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, UINT32_MAX);
                        } else {
                            uint16_t cur = lst.hash_head[(uint32_t)(dp.hash & hmask)];
                            uint16_t tag = (uint16_t)(dp.hash >> 32);
                            while (cur != PP_HASH_EMPTY) {
                                uint4 raw = *(const uint4*)(lst.macros + cur);
                                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dp.def_id) {
                                    if (raw.y <= rec_entry_epoch)
                                        pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, dp.def_id);
                                    break;
                                }
                                cur = (uint16_t)(raw.w & 0xFFFFu);
                            }
                        }
                    }
                }
            }
            return true;
        }
    }
    return false;
}

__device__ __noinline__ bool pp_rec_child_p1_deps_ni(
    const PpTuState& lst, const PpVfsShared& sh, const PpP1HdrCache& p1h,
    int32_t target, uint64_t guard_hash, uint32_t rec_entry_epoch,
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps,
    bool& rec_ok, bool& rec_had_undef)
{
    PpP1HdrMeta tm = p1h.meta[target];
    uint32_t tdc = tm.dep_cnt & 0x7FFFFFFFu;
    if (!pp_verify_dep_list_serial(lst, sh, p1h.deps, tm.dep_off, tdc)) return false;
    if (tm.dep_cnt & 0x80000000u) rec_had_undef = true;
    pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, guard_hash, UINT32_MAX);
    uint32_t hmask = lst.hash_cap - 1u;
    for (uint32_t dk_i = 0; dk_i < tdc && rec_ok; dk_i++) {
        HdrCacheDep dp = p1h.deps[tm.dep_off + dk_i];
        if (dp.def_id == UINT32_MAX) {
            pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, UINT32_MAX);
        } else {
            uint16_t cur = lst.hash_head[(uint32_t)(dp.hash & hmask)];
            uint16_t tag = (uint16_t)(dp.hash >> 32);
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(lst.macros + cur);
                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dp.def_id) {
                    if (raw.y <= rec_entry_epoch)
                        pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, dp.def_id);
                    break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
        }
    }
    return true;
}

__device__ __noinline__ void pp_commit_p1hdr_ni(
    PpP1HdrCache p1h, int32_t rec_fid, const PpP1Act* rec_acts, uint32_t rec_nacts,
    const HdrCacheDep* rec_deps, uint32_t rec_ndeps, bool rec_had_undef)
{
    uint32_t aoff = (rec_nacts > 0) ? atomicAdd(p1h.bumps + 0, rec_nacts) : 0u;
    uint32_t doff = (rec_ndeps > 0) ? atomicAdd(p1h.bumps + 1, rec_ndeps) : 0u;
    if (aoff + rec_nacts <= p1h.acts_cap && doff + rec_ndeps <= p1h.deps_cap) {
        for (uint32_t k = 0; k < rec_nacts; k++) p1h.acts[aoff + k] = rec_acts[k];
        for (uint32_t k = 0; k < rec_ndeps; k++) p1h.deps[doff + k] = rec_deps[k];
        p1h.meta[rec_fid] = {aoff, rec_nacts, doff, rec_ndeps | (rec_had_undef ? 0x80000000u : 0u)};
        __threadfence();
        st_release_u32(p1h.state + rec_fid, 2u);
        if (p1h.bumps) atomicAdd(p1h.bumps + 3, 1u);
    } else {
        st_release_u32(p1h.state + rec_fid, 3u);
    }
}

// For the trace: how long the files took. to: 16 = done by k_pp_skeleton_fast, 20 = given up by it, 24 = done by k_pp_skeleton
__device__ __noinline__ void pp_note_time(uint32_t* d_p1_prof, uint32_t to, uint64_t since) {
    if (!d_p1_prof) return;
    const uint32_t kclk = (uint32_t)((clock64() - since) >> 10);
    atomicMax(d_p1_prof + to, kclk); atomicAdd(d_p1_prof + to + 1u, kclk); atomicAdd(d_p1_prof + to + 2u, 1u);
}

// ============================================================
// ULTRA-LEAN Pass 1 Fast Kernel (no macro expander
// 32-lane Warp-Parallel p1hdr DEF+CHUNK Batch Replay + Dep-Verified IfFbCache!)
// A file with an error, #line or other rare directives is left to k_pp_skeleton, which starts it over.
// ============================================================
__global__ __launch_bounds__(32, 6) void k_pp_skeleton_fast(
    GpuVfs vfs, PpVfsShared sh,
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    uint32_t* __restrict__ d_next_tu,
    PpTuState* __restrict__ d_states,
    char* __restrict__ d_scratch_all,
    uint32_t scratch_per_worker,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_start,
    const uint32_t* __restrict__ d_fdir_end,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    PpChunk* __restrict__ d_chunks,
    uint32_t* __restrict__ d_tu_chunk_counts,
    uint32_t max_chunks_per_tu,
    uint32_t* d_p1_prof,
    PpP1HdrCache p1h,
    PpIfFbCache iffb,
    uint32_t once_words,
    uint32_t* __restrict__ d_fb_tus,
    uint32_t* __restrict__ d_num_fb,
    const PpFileErr* __restrict__ d_file_err,
    const uint32_t* __restrict__ d_gap_sub_cnt,
    const uint32_t* __restrict__ d_gap_sub_off,
    const VfsSubChunk* __restrict__ d_vfs_subchunks,
    uint32_t* __restrict__ d_fb_diag = nullptr)
{
    __shared__ alignas(16) uint32_t s_bloom[PP_BLOOM_WORDS];
    __shared__ uint32_t             s_once[256];
    __shared__ PpIfStack            s_if_vals;
    __shared__ PpIncFrame           inc_stk[PP_MAX_INC_DEPTH];
    __shared__ uint32_t             if_endif_stk[PP_MAX_IF_DEPTH];
    __shared__ uint32_t             s_tu;
    __shared__ uint32_t             s_ctrl[8]; // [0]=inc_sp, [1]=nchunks, [2]=epoch, [3]=num_macros, [4]=err_code, [5]=abort_fb, [6]=pending_push_fid, [7]=warp_dep_ok

    uint32_t wid  = blockIdx.x;
    uint32_t lane = threadIdx.x;
    PpScratch scr{d_scratch_all + (size_t)wid * scratch_per_worker, 0, scratch_per_worker};

    while (true) {
        if (lane == 0) s_tu = atomicAdd(d_next_tu, 1u);
        __syncwarp();
        uint32_t tu = s_tu;
        if (tu >= num_tus) break;

        PpTuState g_st = d_states[tu];
        bool use_shash = (g_st.hash_cap <= 8192u && (g_st.hash_cap & 7u) == 0u);
        bool use_sonce = (once_words > 0u && once_words <= 256u);
        if (!use_shash) {
            if (lane == 0) d_fb_tus[atomicAdd(d_num_fb, 1u)] = tu;
            __syncwarp();
            continue;
        }

        // 100% coalesced uint4 SMEM load
        {
            const uint4* src_b = (const uint4*)g_st.bloom;
            uint4*       dst_b = (uint4*)s_bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
            if (use_sonce) {
                for (uint32_t i = lane; i < once_words; i += 32u) s_once[i] = g_st.pragma_once[i];
            }
        }
        __syncwarp();

        PpTuState lst = g_st;
        uint16_t* const s_hash_head = g_st.hash_head; // not in shared memory: with its 16 KB, only half as many files would be read at once
        lst.bloom     = s_bloom;
        if (use_sonce) lst.pragma_once = s_once;
        PpChunk* my_chunks = d_chunks + (size_t)tu * max_chunks_per_tu;
        int32_t  root_fid  = d_tus[tu].vfs_file_id;
        uint32_t chunk_lim = (max_chunks_per_tu > 0) ? (max_chunks_per_tu - 1u) : 0u;
        uint32_t hmask     = lst.hash_cap - 1u;

        // Per-TU scalar state (lane 0 owns during scalar mode; synced across warp via s_ctrl)
        uint64_t t_tu0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
        uint64_t t_gap = 0, t_def = 0, t_inc = 0, t_if = 0;
        uint32_t n_dirs_vis = 0, n_inc_vis = 0, n_gap_bytes = 0, n_if_dir = 0;
        int      inc_sp = 0, if_sp = 0;
        uint32_t nchunks = 0;
        bool     need_slow = false; // the file has something only k_pp_skeleton handles
        PpIfFastCache if_fc;
        if_fc.init();

        int      cont_pbal   = 0;
        int32_t  cont_fid    = -1;
        uint32_t cont_leader = UINT32_MAX;
        uint32_t cont_bytes  = 0;

        int32_t      rec_fid         = -1;
        int          rec_sp          = -1;
        int          rec_entry_if_sp = 0;
        uint32_t     rec_entry_epoch = 0;
        uint32_t     rec_smark       = 0;
        PpP1Act*     rec_acts        = nullptr;
        HdrCacheDep* rec_deps        = nullptr;
        uint32_t     rec_nacts       = 0;
        uint32_t     rec_ndeps       = 0;
        bool         rec_ok          = false;
        bool         rec_child_inc   = false;
        bool         rec_had_undef   = false;
        bool         rec_retry_child = false;
        static constexpr uint32_t P1_MAX_REC_ACTS = 4096u;
        static constexpr uint32_t P1_MAX_REC_DEPS = 192u;

        auto rec_push_act = [&](uint64_t w0, uint32_t w1, uint32_t w2) {
            if (!rec_ok) return;
            if (rec_nacts < P1_MAX_REC_ACTS) rec_acts[rec_nacts++] = {w0, w1, w2};
            else rec_ok = false;
        };
        auto rec_push_dep = [&](uint64_t dh, uint32_t ddid) {
            if (!rec_ok) return;
            for (uint32_t k = 0; k < rec_ndeps; k++) {
                if (rec_deps[k].hash == dh) { if (rec_deps[k].def_id != ddid) rec_ok = false; return; }
            }
            if (rec_ndeps < P1_MAX_REC_DEPS) rec_deps[rec_ndeps++] = {dh, ddid, 0u};
            else rec_ok = false;
        };
        auto emit_chunk = [&](int32_t fid, uint32_t global_off, uint32_t len, uint32_t lstart, uint32_t cflags, uint32_t cache_did = UINT32_MAX) {
            if (!(cflags & (CHK_TU_END | CHK_TMPL_BLOB)) && len == 0) return;
            uint32_t limit = (cflags & CHK_TU_END) ? max_chunks_per_tu : chunk_lim;
            if (nchunks < limit) {
                PpChunk& c = my_chunks[nchunks++];
                c.tu_id = tu; c.file_id = fid; c.src_off = global_off; c.src_len = len;
                c.line_start = lstart; c.epoch = lst.epoch; c.dir_id = cache_did;
                c.flags = cflags | ((uint32_t)(inc_sp > 0 ? inc_sp - 1 : 0) << CHK_LEVEL_SHIFT);
            } else lst.err_code = PP_ERR_CHUNKS;
        };
        auto emit_gap_with_cont = [&](const PpIncFrame& fr, uint32_t rel_s, uint32_t rel_e, uint32_t line_s, uint8_t gflags, uint32_t cur_did, bool before_cond_dir) {
            if (rel_e <= rel_s || (gflags & GAP_WS_ONLY)) return;
            const char* fdata = vfs.d_data + fr.data_off;
            if (cont_pbal > 0 && fr.file_id == cont_fid && cont_leader < nchunks) {
                if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
                uint32_t close_rel = UINT32_MAX;
                int nbal = pp_scan_paren_bal(fdata + rel_s, rel_e - rel_s, cont_pbal, &close_rel);
                if (close_rel != UINT32_MAX && cont_bytes + close_rel <= 49152u) {
                    emit_chunk(fr.file_id, fr.data_off + rel_s, close_rel, line_s, CHK_CONT_PREV, UINT32_MAX);
                    my_chunks[cont_leader].epoch = lst.epoch;
                    cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
                    for (uint32_t p = rel_s; p < rel_s + close_rel; p++) if (fdata[p] == '\n') line_s++;
                    rel_s += close_rel;
                    cur_did = UINT32_MAX; gflags = GAP_UNBAL_OPEN_PAREN; // what follows is not classified: look for another open call
                    if (rel_s >= rel_e) return;
                } else if (close_rel == UINT32_MAX && cont_bytes + (rel_e - rel_s) <= 49152u) {
                    emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, CHK_CONT_PREV, UINT32_MAX);
                    my_chunks[cont_leader].epoch = lst.epoch;
                    cont_pbal = nbal;
                    cont_bytes += (rel_e - rel_s);
                    return;
                } else {
                    cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
                }
            }
            uint32_t prev_nc = nchunks;
            const VfsSubChunk* last = before_cond_dir ? pp_gap_tail(gflags, cur_did, rel_e - rel_s, d_gap_sub_cnt, d_gap_sub_off, d_vfs_subchunks) : nullptr;
            if (last) {
                // Only the last piece of a long gap can have the open call.
                emit_chunk(fr.file_id, fr.data_off + rel_s, last->src_off - (fr.data_off + rel_s), line_s, CHK_NORMAL | CHK_DROP_LAST, cur_did);
                emit_chunk(fr.file_id, last->src_off, last->src_len, last->line_start, CHK_NORMAL);
            } else {
                uint32_t cflags = (gflags & GAP_RAW_COPY_SAFE) ? CHK_RAW_COPY_SAFE : CHK_NORMAL;
                bool is_hdr = (fr.file_id >= 0 && fr.file_id != root_fid);
                if (is_hdr && !(cflags & CHK_RAW_COPY_SAFE)) cflags |= CHK_CACHEABLE;
                emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, cflags, cur_did);
            }
            if (before_cond_dir && cont_pbal == 0 && nchunks > prev_nc && ((gflags & GAP_UNBAL_OPEN_PAREN) != 0)) {
                if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
                PpChunk& lc = my_chunks[nchunks - 1];
                if (lc.src_len > 0 && lc.src_len <= 49152u && !(lc.flags & (CHK_TMPL_BLOB | CHK_TU_END))) {
                    int b = (int)(gflags >> 4);
                    if (b == 0 || b >= 15) b = pp_scan_paren_bal(vfs.d_data + lc.src_off, lc.src_len, 0, nullptr);
                    if (b > 0) {
                        lc.flags  = (lc.flags & ~(CHK_RAW_COPY_SAFE | CHK_CACHEABLE)) | CHK_HAS_CONT;
                        lc.dir_id = UINT32_MAX;
                        cont_pbal = b; cont_fid = fr.file_id; cont_leader = nchunks - 1; cont_bytes = lc.src_len;
                    }
                }
            }
            if (rec_ok && inc_sp - 1 == rec_sp && nchunks > prev_nc) {
                const PpChunk& ec = my_chunks[nchunks - 1];
                if (ec.line_start < 0x1000000u && !(ec.flags & (CHK_HAS_CONT | CHK_CONT_PREV | CHK_TU_END | CHK_TMPL_BLOB))) {
                    uint64_t w0 = ((uint64_t)ec.src_len << 32) | (uint64_t)ec.src_off;
                    uint32_t w2 = (ec.line_start & 0xFFFFFFu) | ((ec.flags & 0xFu) << 24) | ((uint32_t)P1ACT_CHUNK << 28);
                    rec_push_act(w0, ec.dir_id, w2);
                } else {
                    rec_ok = false;
                }
            }
        };
        auto push_file_scalar = [&](int32_t fid, bool warp_checked_hit = false) {
            if (inc_sp >= (int)PP_MAX_INC_DEPTH || d_file_err[fid].code) need_slow = true;
            else {
                if (lst.seen) lst.seen[(uint32_t)fid >> 5] |= 1u << ((uint32_t)fid & 31);
                const VfsFileEntry& f = vfs.d_files[fid];
                uint32_t ds = d_fdir_start[fid], de = d_fdir_end[fid];
                if (p1h.state && cont_pbal == 0 && fid >= 0 && fid != root_fid && d_file_pure_guard[fid]) {
                    uint32_t st_h = ld_acquire_u32(p1h.state + fid);
                    if (st_h == 2u) {
                        PpP1HdrMeta meta = p1h.meta[fid];
                        uint32_t dc = meta.dep_cnt & 0x7FFFFFFFu;
                        if (warp_checked_hit || pp_verify_dep_list_serial(lst, sh, p1h.deps, meta.dep_off, dc)) {
                            if (p1h.bumps) atomicAdd(p1h.bumps + 2, 1u);
                            if (meta.act_cnt > 0) {
                                inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, 0, 0, 0, meta.act_off, meta.act_off + meta.act_cnt};
                            }
                            return;
                        }
                    } else if (st_h == 0u && rec_fid < 0 && (de - ds) >= 2u && atomicCAS(p1h.state + fid, 0u, 1u) == 0u) {
                        rec_smark = scr.mark();
                        uint32_t acap = 0, dcap = 0;
                        rec_acts = (PpP1Act*)scr.alloc(P1_MAX_REC_ACTS * sizeof(PpP1Act), acap);
                        rec_deps = (HdrCacheDep*)scr.alloc(P1_MAX_REC_DEPS * sizeof(HdrCacheDep), dcap);
                        if (acap >= P1_MAX_REC_ACTS * sizeof(PpP1Act) && dcap >= P1_MAX_REC_DEPS * sizeof(HdrCacheDep)) {
                            rec_fid = fid; rec_sp = inc_sp; rec_entry_if_sp = if_sp; rec_entry_epoch = lst.epoch;
                            rec_nacts = 0; rec_ndeps = 0; rec_ok = true; rec_child_inc = false; rec_had_undef = false; rec_retry_child = false;
                        } else {
                            scr.restore(rec_smark);
                            st_release_u32(p1h.state + fid, 3u);
                        }
                    }
                }
                inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, ds, de, d_fbase_nl[fid], 0u, 0u};
            }
        };

        // Copies for functions that are rarely called: what they get by reference can't stay in registers, in all of the kernel.
        struct RareArgs { PpVfsShared sh; GpuVfs vfs; PpIfFbCache iffb; PpIncFrame fr; };
        // Leaves the file to k_pp_skeleton, which starts it over.
        auto give_up = [&](uint32_t reason, uint32_t dir, uint32_t state) {
            if (rec_fid >= 0 && p1h.state) st_release_u32(p1h.state + rec_fid, 0u);
            uint32_t fpos = atomicAdd(d_num_fb, 1u);
            d_fb_tus[fpos] = tu;
            if (d_fb_diag && fpos == 0u) { d_fb_diag[0] = (uint32_t)root_fid; d_fb_diag[1] = reason; d_fb_diag[2] = dir; d_fb_diag[3] = state; }
            d_tu_chunk_counts[tu] = 0u;
            s_ctrl[5] = 1u;
            pp_note_time(d_p1_prof, 20u, t_tu0);
            if (d_p1_prof) atomicAdd(d_p1_prof + 28u + reason, 1u);
        };

        if (lane == 0) {
            scr.pos = 0;
            if (sh.tmpl_pp_len > 0) emit_chunk(-1, 0, sh.tmpl_pp_len, 1, CHK_TMPL_BLOB);
            push_file_scalar(root_fid);
            s_ctrl[0] = (uint32_t)inc_sp;
            s_ctrl[1] = nchunks;
            s_ctrl[2] = lst.epoch;
            s_ctrl[3] = lst.num_macros;
            s_ctrl[4] = (uint32_t)lst.err_code;
            s_ctrl[5] = 0u; // abort_fb
            s_ctrl[6] = 0u; // warp_def_mode
            if (need_slow) give_up(5u, 0u, 0u);
        }
        __syncwarp();

        // Main warp-cooperative loop: uniform dispatch between Warp-Parallel p1hdr Replay, Warp-Parallel DIR_DEFINE Batch & Scalar VFS Directives!
        while (s_ctrl[0] > 0u && s_ctrl[5] == 0u) {
            int cur_sp = (int)s_ctrl[0];
            uint32_t top_aend = inc_stk[cur_sp - 1].act_end;

            if (s_ctrl[6] != 0u) {
                // ===== 32-LANE WARP-PARALLEL CONSECUTIVE DIR_DEFINE BATCH ENGINE (non-p1hdr files like sqlite3.c!) =====
                PpIncFrame& fr = inc_stk[cur_sp - 1];
                uint32_t didx   = fr.dir_idx;
                uint32_t dend   = fr.dir_end;
                uint32_t cur_ep = s_ctrl[2];
                uint32_t cur_nm = s_ctrl[3];
                PpMacroVer* macros = lst.macros;
                uint32_t max_m = (lst.max_macros < 65534u) ? lst.max_macros : 65534u;
                bool first_batch = true;
                uint32_t last_did = UINT32_MAX;

                while (didx < dend) {
                    bool in_r = (didx + lane < dend);
                    VfsDirEntry d{};
                    bool is_def = false;
                    if (in_r) {
                        d = d_dirs[didx + lane];
                        is_def = (d.kind == DIR_DEFINE && d.macro_def_id != UINT32_MAX &&
                                  ((first_batch && lane == 0u) || (d.gap_flags & GAP_WS_ONLY)));
                    }
                    uint32_t non_def_m = __ballot_sync(0xFFFFFFFFu, !is_def);
                    uint32_t run = non_def_m ? (uint32_t)(__ffs(non_def_m) - 1) : 32u;
                    if (run < 2u) break;

                    uint64_t t0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
                    bool active = (lane < run);
                    uint64_t nh = d.arg_hash;
                    uint32_t b  = (uint32_t)(nh & hmask);
                    uint16_t head = PP_HASH_EMPTY;
                    uint16_t tag  = (uint16_t)(nh >> 32);
                    bool bad_def = false;
                    if (active) {
                        head = s_hash_head[b];
                        if (head != PP_HASH_EMPTY && bloom_test(s_bloom, PP_BLOOM_MASK, nh)) {
                            uint16_t cur = head;
                            while (cur != PP_HASH_EMPTY) {
                                uint4 raw = *(const uint4*)(macros + cur);
                                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag) {
                                    bad_def = true; break;
                                }
                                cur = (uint16_t)(raw.w & 0xFFFFu);
                            }
                        }
                    }
                    uint32_t bkey   = active ? b : (0x80000000u | lane);
                    uint32_t same_b = __match_any_sync(0xFFFFFFFFu, bkey);
                    uint32_t lt_m   = (1u << lane) - 1u;
                    bool dup_b      = active && ((same_b & lt_m) != 0u);
                    uint32_t bad_m  = __ballot_sync(0xFFFFFFFFu, (!active) || bad_def || dup_b);
                    uint32_t par_cnt = bad_m ? (uint32_t)(__ffs(bad_m) - 1) : 32u;

                    if (par_cnt == 0u || cur_nm + par_cnt > max_m) break;

                    if (lane < par_cnt) {
                        uint32_t ep  = cur_ep + 1u + lane;
                        uint32_t mid = cur_nm + lane;
                        *(uint4*)&macros[mid] = make_uint4(d.macro_def_id, ep, UINT32_MAX, (uint32_t)head | ((uint32_t)tag << 16));
                        s_hash_head[b] = (uint16_t)mid;
                        bloom_set_atomic(s_bloom, PP_BLOOM_MASK, nh);
                    }
                    cur_ep += par_cnt;
                    cur_nm += par_cnt;
                    last_did = didx + par_cnt - 1u;
                    didx += par_cnt;
                    first_batch = false;
                    if (lane == 0 && d_p1_prof) {
                        t_def += clock64() - t0;
                        n_dirs_vis += par_cnt;
                    }
                    __syncwarp();
                    if (par_cnt < 32u) break;
                }
                if (lane == 0) {
                    if (last_did != UINT32_MAX) {
                        const VfsDirEntry& ld = d_dirs[last_did];
                        uint32_t rel_end = ld.global_end - fr.data_off;
                        if (rel_end > fr.len) rel_end = fr.len;
                        fr.pos = rel_end;
                        fr.line = (ld.end_global_nl - fr.base_nl) + 1u;
                        fr.dir_idx = didx;
                    } else {
                        // Collision on very first define -> install serially so scalar loop makes progress!
                        uint32_t cur_did = fr.dir_idx++;
                        const VfsDirEntry& d0 = d_dirs[cur_did];
                        uint32_t rel_end = d0.global_end - fr.data_off;
                        if (rel_end > fr.len) rel_end = fr.len;
                        fr.pos = rel_end;
                        fr.line = (d0.end_global_nl - fr.base_nl) + 1u;
                        lst.epoch = cur_ep; lst.num_macros = cur_nm;
                        uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                        pp_install_macro_def(lst, sh, d0.macro_def_id, d0.arg_hash);
                        if (d_p1_prof) { t_def += clock64() - td0; n_dirs_vis++; }
                        cur_ep = lst.epoch; cur_nm = lst.num_macros;
                    }
                    lst.epoch = cur_ep; lst.num_macros = cur_nm;
                    s_ctrl[2] = cur_ep;
                    s_ctrl[3] = cur_nm;
                    s_ctrl[6] = 0u;
                }
                __syncwarp();
                continue;
            }

            if (top_aend > 0u) {
                // ===== 32-LANE WARP-PARALLEL p1hdr REPLAY ENGINE =====
                uint32_t aidx   = inc_stk[cur_sp - 1].act_idx;
                uint32_t aend   = top_aend;
                int32_t  rfid   = inc_stk[cur_sp - 1].file_id;
                uint32_t cur_nc = s_ctrl[1];
                uint32_t cur_ep = s_ctrl[2];
                uint32_t cur_nm = s_ctrl[3];
                const PpP1Act* acts = p1h.acts;
                PpMacroVer* macros  = lst.macros;
                uint32_t max_m = (lst.max_macros < 65534u) ? lst.max_macros : 65534u;
                bool pushed_child = false;

                while (aidx < aend) {
                    // Coalesced 32-lane uint4 load of up to 32 consecutive PpP1Acts!
                    bool in_r = (aidx + lane < aend);
                    PpP1Act act = in_r ? acts[aidx + lane] : PpP1Act{0ULL, 0u, 0xF0000000u};
                    uint8_t ak  = in_r ? (uint8_t)(act.w2 >> 28) : 255u;
                    bool is_par = (ak == P1ACT_DEF || ak == P1ACT_CHUNK);
                    uint32_t non_par_m = __ballot_sync(0xFFFFFFFFu, !is_par);
                    uint32_t run = non_par_m ? (uint32_t)(__ffs(non_par_m) - 1) : 32u;

                    if (run >= 2u) {
                        uint64_t t0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
                        bool is_def = (lane < run && ak == P1ACT_DEF);
                        uint64_t nh = act.w0;
                        uint32_t b  = (uint32_t)(nh & hmask);
                        uint16_t head = PP_HASH_EMPTY;
                        uint16_t tag  = (uint16_t)(nh >> 32);
                        bool bad_def = false;
                        if (is_def) {
                            head = s_hash_head[b];
                            if (head != PP_HASH_EMPTY && bloom_test(s_bloom, PP_BLOOM_MASK, nh)) {
                                // Parallel chain tag check: rejects 99.998% of Bloom FPs without sh.defs loads!
                                uint16_t cur = head;
                                while (cur != PP_HASH_EMPTY) {
                                    uint4 raw = *(const uint4*)(macros + cur);
                                    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag) {
                                        bad_def = true; break;
                                    }
                                    cur = (uint16_t)(raw.w & 0xFFFFu);
                                }
                            }
                        }
                        // Intra-batch hash-bucket collision check via __match_any_sync!
                        uint32_t bkey   = is_def ? b : (0x80000000u | lane);
                        uint32_t same_b = __match_any_sync(0xFFFFFFFFu, bkey);
                        uint32_t lt_m   = (1u << lane) - 1u;
                        bool dup_b      = is_def && ((same_b & lt_m) != 0u);
                        uint32_t bad_m  = __ballot_sync(0xFFFFFFFFu, (lane >= run) || bad_def || dup_b);
                        uint32_t par_cnt = bad_m ? (uint32_t)(__ffs(bad_m) - 1) : 32u;

                        if (par_cnt >= 1u) {
                            uint32_t def_m = __ballot_sync(0xFFFFFFFFu, lane < par_cnt && ak == P1ACT_DEF);
                            uint32_t chk_m = __ballot_sync(0xFFFFFFFFu, lane < par_cnt && ak == P1ACT_CHUNK);
                            uint32_t tot_d = (uint32_t)__popc(def_m);
                            uint32_t tot_c = (uint32_t)__popc(chk_m);
                            if (cur_nm + tot_d <= max_m) {
                                uint32_t d_bef = (uint32_t)__popc(def_m & lt_m);
                                uint32_t c_bef = (uint32_t)__popc(chk_m & lt_m);
                                if (lane < par_cnt && ak == P1ACT_DEF) {
                                    uint32_t ep  = cur_ep + 1u + d_bef;
                                    uint32_t mid = cur_nm + d_bef;
                                    *(uint4*)&macros[mid] = make_uint4(act.w1, ep, UINT32_MAX, (uint32_t)head | ((uint32_t)tag << 16));
                                    s_hash_head[b] = (uint16_t)mid;
                                    bloom_set_atomic(s_bloom, PP_BLOOM_MASK, nh);
                                } else if (lane < par_cnt && ak == P1ACT_CHUNK) {
                                    uint32_t cidx = cur_nc + c_bef;
                                    if (cidx < chunk_lim) {
                                        PpChunk& c = my_chunks[cidx];
                                        c.tu_id      = tu;
                                        c.file_id    = rfid;
                                        c.src_off    = (uint32_t)(act.w0 & 0xFFFFFFFFULL);
                                        c.src_len    = (uint32_t)(act.w0 >> 32);
                                        c.line_start = act.w2 & 0xFFFFFFu;
                                        c.epoch      = cur_ep + d_bef;
                                        c.flags      = ((act.w2 >> 24) & 0xFu) | ((uint32_t)(cur_sp - 1) << CHK_LEVEL_SHIFT);
                                        c.dir_id     = act.w1;
                                    }
                                }
                                cur_ep += tot_d;
                                cur_nm += tot_d;
                                if (cur_nc + tot_c <= chunk_lim) cur_nc += tot_c;
                                else { cur_nc = chunk_lim; lst.err_code = PP_ERR_CHUNKS; }
                                aidx += par_cnt;
                                if (lane == 0 && d_p1_prof && tot_d > 0u) t_def += clock64() - t0;
                                __syncwarp();
                                continue;
                            }
                        }
                    }

                    // Scalar fallback for 1 action at `aidx` (P1ACT_INC, P1ACT_UNDEF, P1ACT_PRAGMA_PACK, or colliding DEF)
                    uint8_t ak0 = (uint8_t)(__shfl_sync(0xFFFFFFFFu, (uint32_t)ak, 0));
                    if (ak0 == P1ACT_INC) {
                        int32_t target = (int32_t)(uint32_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)act.w0, 0);
                        uint32_t w2_0  = __shfl_sync(0xFFFFFFFFu, act.w2, 0);
                        bool pre_verified = ((w2_0 & (1u << 27)) != 0u);
                        uint32_t need_push = 0u;
                        uint32_t p1_ready  = 0u;
                        uint32_t dep_off = 0u, dep_cnt = 0u;
                        uint64_t ti0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
                        if (lane == 0) {
                            lst.epoch = cur_ep; lst.num_macros = cur_nm; nchunks = cur_nc;
                            if (d_p1_prof) n_inc_vis++;
                            uint32_t word = (uint32_t)target >> 5;
                            uint32_t bit  = 1u << ((uint32_t)target & 31);
                            if (pre_verified && !(lst.pragma_once[word] & bit)) {
                                // Parent p1hdr deps ALREADY proved target guard absent & all target deps match!
                                // Zero guard lookup, zero redundant warp dep-check!
                                if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                need_push = 2u; // 2 = push directly with warp_checked_hit=true!
                            } else if (!(lst.pragma_once[word] & bit)) {
                                const VfsFileEntry& tf = vfs.d_files[target];
                                bool guarded = (tf.guard_hash != 0 &&
                                                pp_bc_lookup_global(lst, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash) >= 0);
                                if (guarded) {
                                    if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                } else {
                                    if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                    need_push = 1u;
                                    if (p1h.state && cont_pbal == 0 && target >= 0 && target != root_fid && d_file_pure_guard[target] &&
                                        ld_acquire_u32(p1h.state + target) == 2u) {
                                        PpP1HdrMeta meta = p1h.meta[target];
                                        p1_ready = 1u; dep_off = meta.dep_off; dep_cnt = meta.dep_cnt & 0x7FFFFFFFu;
                                    }
                                }
                            }
                        }
                        need_push = __shfl_sync(0xFFFFFFFFu, need_push, 0);
                        aidx++;
                        if (need_push) {
                            bool dep_ok = (need_push == 2u);
                            if (!dep_ok) {
                                p1_ready = __shfl_sync(0xFFFFFFFFu, p1_ready, 0);
                                if (p1_ready) {
                                    dep_off = __shfl_sync(0xFFFFFFFFu, dep_off, 0);
                                    dep_cnt = __shfl_sync(0xFFFFFFFFu, dep_cnt, 0);
                                    dep_ok = (dep_cnt == 0u) ? true : pp_verify_deps_warp(lane, lst, sh, p1h.deps, dep_off, dep_cnt);
                                }
                            }
                            if (lane == 0) {
                                inc_stk[cur_sp - 1].act_idx = aidx;
                                push_file_scalar(target, dep_ok);
                                if (d_p1_prof) t_inc += clock64() - ti0;
                                if (need_slow) give_up(5u, 0u, 0u);
                                s_ctrl[0] = (uint32_t)inc_sp;
                                s_ctrl[1] = nchunks;
                                s_ctrl[2] = lst.epoch;
                                s_ctrl[3] = lst.num_macros;
                            }
                            __syncwarp();
                            pushed_child = true;
                            break;
                        } else {
                            if (lane == 0 && d_p1_prof) t_inc += clock64() - ti0;
                        }
                    } else {
                        if (lane == 0) {
                            lst.epoch = cur_ep; lst.num_macros = cur_nm; nchunks = cur_nc;
                            if (ak0 == P1ACT_DEF) {
                                uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                                pp_install_macro_def(lst, sh, act.w1, act.w0);
                                if (d_p1_prof) t_def += clock64() - td0;
                            } else if (ak0 == P1ACT_CHUNK) {
                                emit_chunk(rfid, (uint32_t)(act.w0 & 0xFFFFFFFFULL), (uint32_t)(act.w0 >> 32),
                                           act.w2 & 0xFFFFFFu, (act.w2 >> 24) & 0xFu, act.w1);
                            } else if (ak0 == P1ACT_UNDEF) {
                                uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                                pp_undef_macro(lst, sh, vfs.d_data + act.w1, act.w2 & 0xFFFFFFu, act.w0);
                                if (d_p1_prof) t_def += clock64() - td0;
                            } else if (ak0 == P1ACT_PRAGMA_PACK) {
                                emit_chunk(rfid, (uint32_t)(act.w0 & 0xFFFFFFFFULL), (uint32_t)(act.w0 >> 32),
                                           act.w2 & 0xFFFFFFu, CHK_RAW_COPY_SAFE, UINT32_MAX);
                            }
                            cur_ep = lst.epoch; cur_nm = lst.num_macros; cur_nc = nchunks;
                        }
                        cur_ep = __shfl_sync(0xFFFFFFFFu, cur_ep, 0);
                        cur_nm = __shfl_sync(0xFFFFFFFFu, cur_nm, 0);
                        cur_nc = __shfl_sync(0xFFFFFFFFu, cur_nc, 0);
                        aidx++;
                        __syncwarp();
                    }
                }
                if (!pushed_child) {
                    if (lane == 0) {
                        inc_sp--;
                        lst.epoch = cur_ep; lst.num_macros = cur_nm; nchunks = cur_nc;
                        s_ctrl[0] = (uint32_t)inc_sp;
                        s_ctrl[1] = nchunks;
                        s_ctrl[2] = lst.epoch;
                        s_ctrl[3] = lst.num_macros;
                    }
                    __syncwarp();
                }
                continue;
            }

            // ===== SCALAR VFS DIRECTIVE LOOP (lane 0 runs until inc_sp==0, top becomes p1hdr, or fallback abort) =====
            if (lane == 0) {
                bool abort_fb = false;
                uint32_t fb_reason = 0u, fb_dir = 0u;
                while (inc_sp > 0 && inc_stk[inc_sp - 1].act_end == 0u) {
                    PpIncFrame& fr = inc_stk[inc_sp - 1];
                    if (fr.dir_idx >= fr.dir_end) {
                        if (fr.pos < fr.len) {
                            uint32_t tail_did = (fr.file_id >= 0) ? (total_dirs + (uint32_t)fr.file_id) : UINT32_MAX;
                            emit_gap_with_cont(fr, fr.pos, fr.len, fr.line, 0, tail_did, false);
                        }
                        if (fr.file_id == cont_fid) { cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0; }
                        if (rec_fid >= 0 && inc_sp - 1 == rec_sp) {
                            if (rec_ok && if_sp == rec_entry_if_sp && cont_pbal == 0) {
                                pp_commit_p1hdr_ni(p1h, rec_fid, rec_acts, rec_nacts, rec_deps, rec_ndeps, rec_had_undef);
                            } else {
                                st_release_u32(p1h.state + rec_fid, rec_retry_child ? 0u : 3u);
                            }
                            scr.restore(rec_smark);
                            rec_fid = -1; rec_sp = -1; rec_ok = false; rec_retry_child = false;
                        }
                        inc_sp--;
                        continue;
                    }

                    uint32_t cur_did = fr.dir_idx++;
                    const VfsDirEntry& dir = d_dirs[cur_did];
                    uint32_t rel_ls  = dir.global_start - fr.data_off;
                    uint32_t rel_end = dir.global_end   - fr.data_off;
                    if (rel_end > fr.len) rel_end = fr.len;
                    uint32_t line_start_no = (dir.global_nl - fr.base_nl) + 1;
                    uint32_t end_line_no   = (dir.end_global_nl - fr.base_nl) + 1;
                    uint8_t dk = dir.kind;
                    if (dk >= DIR_LINE || (dk == DIR_DEFINE && dir.macro_def_id == UINT32_MAX) ||
                        (dk == DIR_PRAGMA_PACK && !pp_pack_is_plain_ni(lst, vfs.d_data, dir))) {
                        abort_fb = true; fb_reason = 3u; fb_dir = cur_did;
                        break;
                    }

                    if (rel_ls > fr.pos) {
                        uint64_t tg0 = d_p1_prof ? clock64() : 0ULL;
                        if (d_p1_prof) n_gap_bytes += (rel_ls - fr.pos);
                        emit_gap_with_cont(fr, fr.pos, rel_ls, fr.line, dir.gap_flags, cur_did, dk != DIR_PRAGMA_PACK);
                        if (d_p1_prof) t_gap += clock64() - tg0;
                    }
                    fr.pos  = rel_end;
                    fr.line = end_line_no;
                    if (d_p1_prof) n_dirs_vis++;

                    if (dk == DIR_DEFINE) {
                        if (rec_fid < 0 && cont_pbal == 0 && dir.macro_def_id != UINT32_MAX &&
                            cur_did + 3u < fr.dir_end) {
                            const VfsDirEntry& d1 = d_dirs[cur_did + 1u];
                            const VfsDirEntry& d2 = d_dirs[cur_did + 2u];
                            if (d1.kind == DIR_DEFINE && (d1.gap_flags & GAP_WS_ONLY) && d1.macro_def_id != UINT32_MAX &&
                                d2.kind == DIR_DEFINE && (d2.gap_flags & GAP_WS_ONLY) && d2.macro_def_id != UINT32_MAX) {
                                fr.dir_idx = cur_did;
                                if (d_p1_prof) n_dirs_vis--; // will be counted in warp batch
                                s_ctrl[6] = 1u;
                                break;
                            }
                        }
                        uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                        if (dir.macro_def_id != UINT32_MAX) {
                            pp_install_macro_def(lst, sh, dir.macro_def_id, dir.arg_hash);
                            if (rec_ok && inc_sp - 1 == rec_sp) {
                                rec_push_act(dir.arg_hash, dir.macro_def_id, ((uint32_t)P1ACT_DEF << 28));
                            }
                        }
                        if (d_p1_prof) t_def += clock64() - td0;
                        continue;
                    }
                    if (dk == DIR_UNDEF) {
                        uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                        if (dir.arg_len > 0) {
                            pp_undef_macro(lst, sh, vfs.d_data + dir.arg_off, dir.arg_len, dir.arg_hash);
                            if (rec_ok && inc_sp - 1 == rec_sp) {
                                rec_had_undef = true;
                                if (dir.arg_len < 0x1000000u) {
                                    rec_push_act(dir.arg_hash, dir.arg_off, (dir.arg_len & 0xFFFFFFu) | ((uint32_t)P1ACT_UNDEF << 28));
                                } else rec_ok = false;
                            }
                        }
                        if (d_p1_prof) t_def += clock64() - td0;
                        continue;
                    }
                    if (dk == DIR_INCLUDE || dk == DIR_INCLUDE_NEXT) {
                        uint64_t ti0 = d_p1_prof ? clock64() : 0ULL;
                        if (d_p1_prof) n_inc_vis++;
                        int32_t target = dir.resolved_fid;
                        if (target == -2) {
                            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
                            PpIncludeName name;
                            const RareArgs c{sh, vfs, iffb, fr};
                            PpScratch room = scr;
                            int32_t found = target;
                            const int32_t err = pp_computed_include_ni(lst, c.sh, c.vfs, c.fr, dir, fr.file_id, line_start_no, (uint32_t)(inc_sp - 1), root_fid, room, name, found);
                            target = found;
                            if (err) {
                                abort_fb = true; fb_reason = 1u; fb_dir = cur_did; // k_pp_skeleton reports the error, or gets more memory
                                break;
                            }
                        }
                        if (target < 0) { abort_fb = true; fb_reason = 4u; fb_dir = cur_did; break; } // not found
                        {
                            bool rec_here = (rec_ok && inc_sp - 1 == rec_sp);
                            uint32_t word = (uint32_t)target >> 5;
                            uint32_t bit  = 1u << ((uint32_t)target & 31);
                            const VfsFileEntry& tf = vfs.d_files[target];
                            bool already_once = ((lst.pragma_once[word] & bit) != 0u);
                            int32_t gmid = -1;
                            bool guarded = false;
                            if (!already_once && tf.guard_hash != 0) {
                                gmid = pp_bc_lookup_global(lst, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash);
                                guarded = (gmid >= 0);
                            }
                            if (already_once || guarded) {
                                if (guarded && d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                if (rec_here) {
                                    // 100% sound guard dep propagation: omit skipped pure-guard P1ACT_INC completely!
                                    if (d_file_pure_guard[target] && tf.guard_hash != 0) {
                                        if (already_once) {
                                            gmid = pp_bc_lookup_global(lst, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash);
                                        }
                                        if (gmid >= 0) {
                                            if (lst.macros[gmid].def_epoch <= rec_entry_epoch) {
                                                rec_push_dep(tf.guard_hash, lst.macros[gmid].def_id);
                                            }
                                        } else {
                                            rec_push_act((uint64_t)(uint32_t)target, 0u, ((uint32_t)P1ACT_INC << 28));
                                            rec_child_inc = true;
                                        }
                                    } else {
                                        rec_push_act((uint64_t)(uint32_t)target, 0u, ((uint32_t)P1ACT_INC << 28));
                                        rec_child_inc = true;
                                    }
                                }
                                if (d_p1_prof) t_inc += clock64() - ti0;
                                continue;
                            }
                            if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                            bool pre_p1_hit = false;
                            if (rec_here) {
                                if (p1h.state && cont_pbal == 0 && !rec_had_undef && target != root_fid &&
                                    d_file_pure_guard[target] && tf.guard_hash != 0) {
                                    uint32_t tst = ld_acquire_u32(p1h.state + target);
                                    if (tst == 2u) {
                                        if (pp_rec_child_p1_deps_ni(lst, sh, p1h, target, tf.guard_hash, rec_entry_epoch,
                                                                    rec_deps, rec_ndeps, P1_MAX_REC_DEPS, rec_ok, rec_had_undef)) {
                                            pre_p1_hit = true;
                                        } else {
                                            rec_child_inc = true;
                                        }
                                    } else if (tst == 0u || tst == 1u) {
                                        uint32_t cds = d_fdir_start[target], cde = d_fdir_end[target];
                                        if (tst == 0u && (cde - cds) >= 2u) {
                                            st_release_u32(p1h.state + rec_fid, 0u);
                                            scr.restore(rec_smark);
                                            rec_fid = -1; rec_sp = -1; rec_ok = false; rec_retry_child = false;
                                            rec_here = false;
                                        } else {
                                            rec_child_inc = true;
                                            rec_retry_child = true;
                                        }
                                    } else {
                                        rec_child_inc = true;
                                    }
                                } else {
                                    rec_child_inc = true;
                                }
                                if (rec_here && rec_ok) {
                                    // Bit 27 = pre_verified child p1hdr (replay skips guard & warp dep check!)
                                    rec_push_act((uint64_t)(uint32_t)target, 0u,
                                                 ((uint32_t)P1ACT_INC << 28) | (pre_p1_hit ? (1u << 27) : 0u));
                                }
                            }
                            push_file_scalar(target, pre_p1_hit);
                            if (need_slow) { abort_fb = true; fb_reason = 3u; fb_dir = cur_did; break; }
                        }
                        if (d_p1_prof) t_inc += clock64() - ti0;
                        continue;
                    }
                    if (dk == DIR_PRAGMA_ONCE) {
                        uint32_t word = (uint32_t)fr.file_id >> 5;
                        lst.pragma_once[word] |= (1u << ((uint32_t)fr.file_id & 31));
                        continue;
                    }
                    if (dk == DIR_PRAGMA_PACK) {
                        uint32_t plen = dir.global_end - dir.global_start;
                        emit_chunk(fr.file_id, dir.global_start, plen, line_start_no, CHK_RAW_COPY_SAFE, UINT32_MAX);
                        if (rec_ok && inc_sp - 1 == rec_sp) {
                            if (line_start_no < 0x1000000u) {
                                rec_push_act(((uint64_t)plen << 32) | (uint64_t)dir.global_start, 0u,
                                             (line_start_no & 0xFFFFFFu) | ((uint32_t)P1ACT_PRAGMA_PACK << 28));
                            } else rec_ok = false;
                        }
                        continue;
                    }
                    if (dk == DIR_ENDIF) {
                        if (if_sp > 0) if_sp--;
                        continue;
                    }
                    if (dk == DIR_ELIF || dk == DIR_ELIF_0 || dk == DIR_ELIF_1 || dk == DIR_ELSE) {
                        if (if_sp > 0) {
                            uint32_t end_i = if_endif_stk[--if_sp];
                            if (end_i < fr.dir_end) {
                                const VfsDirEntry& ed = d_dirs[end_i];
                                uint32_t er = ed.global_end - fr.data_off;
                                if (er > fr.len) er = fr.len;
                                fr.pos = er;
                                fr.line = (ed.end_global_nl - fr.base_nl) + 1;
                                fr.dir_idx = end_i + 1;
                            }
                        }
                        continue;
                    }
                    if (dk == DIR_IF || dk == DIR_IF_0 || dk == DIR_IF_1 || dk == DIR_IFDEF || dk == DIR_IFNDEF) {
                        uint64_t tif0 = d_p1_prof ? clock64() : 0ULL;
                        uint32_t b_idx = cur_did;
                        uint32_t end_i = dir.endif_dir_idx;
                        bool taken = false;
                        while (b_idx < end_i && b_idx < fr.dir_end) {
                            const VfsDirEntry& bd = d_dirs[b_idx];
                            uint8_t bk = bd.kind;
                            bool cond = false;
                            if (bk == DIR_IF_1 || bk == DIR_ELIF_1 || bk == DIR_ELSE) {
                                cond = true;
                            } else if (bk == DIR_IF_0 || bk == DIR_ELIF_0) {
                                cond = false;
                            } else if (bk == DIR_IFDEF || bk == DIR_IFNDEF) {
                                if (bd.arg_len == 0) { abort_fb = true; fb_reason = 3u; fb_dir = b_idx; break; }
                                int32_t mid = (bd.arg_len > 0)
                                              ? pp_bc_lookup_global(lst, sh, vfs.d_data + bd.arg_off, bd.arg_len, bd.arg_hash) : -1;
                                cond = (bk == DIR_IFDEF) ? (mid >= 0) : (mid < 0);
                                if (rec_ok && inc_sp - 1 == rec_sp) {
                                    bool is_own_guard = (bk == DIR_IFNDEF && b_idx == d_fdir_start[rec_fid]);
                                    if (!is_own_guard) {
                                        if (rec_child_inc || rec_had_undef) rec_ok = false;
                                        else if (mid >= 0) { if (lst.macros[mid].def_epoch <= rec_entry_epoch) rec_push_dep(bd.arg_hash, lst.macros[mid].def_id); }
                                        else rec_push_dep(bd.arg_hash, UINT32_MAX);
                                    }
                                }
                            } else if (bk == DIR_IF || bk == DIR_ELIF) {
                                bool rec_this_if = (rec_ok && inc_sp - 1 == rec_sp);
                                int64_t bc_val = 0;
                                if (sh.if_bc && bd.macro_def_id != UINT32_MAX &&
                                    pp_eval_if_bc(lst, sh, vfs.d_data, if_fc, bd.macro_def_id, bc_val, s_if_vals)) {
                                    cond = (bc_val != 0);
                                    if (d_p1_prof) n_if_dir++;
                                    if (rec_this_if) {
                                        if (rec_child_inc || rec_had_undef) rec_ok = false;
                                        else pp_rec_if_bc_deps_ni(lst, sh, vfs.d_data, if_fc, bd.macro_def_id, rec_entry_epoch,
                                                                  rec_deps, rec_ndeps, P1_MAX_REC_DEPS, rec_ok);
                                    }
                                } else {
                                    bool hit_fb_cache = pp_check_if_fb_cache_ni(
                                        lst, sh, iffb, b_idx, rec_this_if, rec_child_inc, rec_had_undef,
                                        rec_entry_epoch, rec_deps, rec_ndeps, P1_MAX_REC_DEPS, rec_ok, cond);
                                    if (d_p1_prof) n_if_dir++;
                                    if (!hit_fb_cache) {
                                        const RareArgs c{sh, vfs, iffb, fr};
                                        PpScratch room = scr;
                                        bool value = false;
                                        const int32_t err = pp_eval_if_dir_ni(lst, c.sh, c.vfs, c.fr, bd, b_idx, fr.file_id, (bd.global_nl - fr.base_nl) + 1u, (uint32_t)(inc_sp - 1), tu, room, c.iffb, true, value);
                                        cond = value;
                                        if (err) {
                                            abort_fb = true; // k_pp_skeleton reports the error, or gets more memory
                                            fb_reason = 2u;
                                            fb_dir = b_idx;
                                            break;
                                        }
                                        // what it depends on is in the cache now, unless that had no room
                                        bool same = false;
                                        if (rec_this_if && !pp_check_if_fb_cache_ni(lst, sh, iffb, b_idx, true, rec_child_inc, rec_had_undef, rec_entry_epoch,
                                                                                    rec_deps, rec_ndeps, P1_MAX_REC_DEPS, rec_ok, same)) rec_ok = false;
                                    }
                                }
                            }
                            if (cond) {
                                uint32_t b_re = bd.global_end - fr.data_off;
                                if (b_re > fr.len) b_re = fr.len;
                                fr.pos = b_re;
                                fr.line = (bd.end_global_nl - fr.base_nl) + 1;
                                fr.dir_idx = b_idx + 1;
                                if (if_sp >= (int)PP_MAX_IF_DEPTH) { abort_fb = true; fb_reason = 3u; fb_dir = b_idx; break; }
                                if_endif_stk[if_sp++] = end_i;
                                taken = true;
                                break;
                            }
                            uint32_t next_b = bd.alt_dir_idx;
                            if (next_b <= b_idx || next_b >= end_i) break;
                            b_idx = next_b;
                        }
                        if (abort_fb) break;
                        if (!taken && end_i < fr.dir_end) {
                            const VfsDirEntry& ed = d_dirs[end_i];
                            uint32_t er = ed.global_end - fr.data_off;
                            if (er > fr.len) er = fr.len;
                            fr.pos = er;
                            fr.line = (ed.end_global_nl - fr.base_nl) + 1;
                            fr.dir_idx = end_i + 1;
                        }
                        if (d_p1_prof) t_if += clock64() - tif0;
                        continue;
                    }
                }
                if (abort_fb) {
                    give_up(fb_reason, fb_dir, 0u);
                } else {
                    s_ctrl[0] = (uint32_t)inc_sp;
                    s_ctrl[1] = nchunks;
                    s_ctrl[2] = lst.epoch;
                    s_ctrl[3] = lst.num_macros;
                    s_ctrl[4] = (uint32_t)lst.err_code;
                }
            }
            __syncwarp();
        }

        if (s_ctrl[5] != 0u) {
            continue; // Aborted to fallback list; host will re-clone and run k_pp_skeleton on this TU!
        }

        if (lane == 0) {
            if (rec_fid >= 0 && p1h.state) st_release_u32(p1h.state + rec_fid, 3u);
            emit_chunk(root_fid, 0, 1, 1, CHK_TU_END);
            d_tu_chunk_counts[tu]   = nchunks;
            d_states[tu].num_macros = lst.num_macros;
            d_states[tu].epoch      = lst.epoch;
            d_states[tu].err_code   = lst.err_code;
            pp_note_time(d_p1_prof, 16u, t_tu0);
            if (d_p1_prof) {
                uint32_t dt_kclk = (uint32_t)((clock64() - t_tu0) >> 10);
                uint32_t old_mx = atomicMax(d_p1_prof + 0, dt_kclk);
                if (dt_kclk > old_mx) {
                    d_p1_prof[1]  = (uint32_t)root_fid;
                    d_p1_prof[2]  = (uint32_t)(t_gap >> 10);
                    d_p1_prof[3]  = (uint32_t)(t_def >> 10);
                    d_p1_prof[4]  = (uint32_t)(t_inc >> 10);
                    d_p1_prof[5]  = (uint32_t)(t_if >> 10);
                    d_p1_prof[6]  = n_dirs_vis;
                    d_p1_prof[7]  = n_gap_bytes;
                    d_p1_prof[8]  = nchunks;
                    d_p1_prof[9]  = n_if_dir;
                    d_p1_prof[10] = 0u;
                    d_p1_prof[11] = 0u;
                    d_p1_prof[12] = 0u;
                    d_p1_prof[13] = 0u;
                    d_p1_prof[14] = 0u;
                    d_p1_prof[15] = 0u;
                }
            }
        }
        __syncwarp();

        // 100% coalesced uint4 SMEM flush back to global d_states[tu] for Pass 2!
        {
            const uint4* src_b = (const uint4*)s_bloom;
            uint4*       dst_b = (uint4*)g_st.bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
            if (use_sonce) {
                for (uint32_t i = lane; i < once_words; i += 32u) g_st.pragma_once[i] = s_once[i];
            }
        }
        __syncwarp();
    }
}

// Persistent work-stealing Pass 1 kernel (full fallback with computed #include & arbitrary #if expansion)
// 1 warp (32 lanes) per block: all 32 lanes coalesced-uint4 load/flush SMEM in ~0.001ms; lane 0 runs at 20-cycle SMEM latency!
__global__ __launch_bounds__(32, 2) void k_pp_skeleton(
    GpuVfs vfs, PpVfsShared sh,
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    uint32_t* __restrict__ d_next_tu,
    PpTuState* __restrict__ d_states,
    char* __restrict__ d_scratch_all,
    uint32_t scratch_per_worker,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_start,
    const uint32_t* __restrict__ d_fdir_end,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    PpChunk* __restrict__ d_chunks,
    uint32_t* __restrict__ d_tu_chunk_counts,
    uint32_t max_chunks_per_tu,
    uint32_t* d_p1_prof = nullptr,
    PpP1HdrCache p1h = {},
    uint32_t once_words = 0u,
    PpIfFbCache iffb = {},
    const uint32_t* __restrict__ d_tu_list = nullptr,
    const PpFileErr* __restrict__ d_file_err = nullptr,
    const uint32_t* __restrict__ d_gap_sub_cnt = nullptr,
    const uint32_t* __restrict__ d_gap_sub_off = nullptr,
    const VfsSubChunk* __restrict__ d_vfs_subchunks = nullptr)
{
    __shared__ alignas(16) uint16_t s_hash_head[8192];
    __shared__ alignas(16) uint32_t s_bloom[PP_BLOOM_WORDS];
    __shared__ uint32_t             s_once[256];
    __shared__ PpIfStack            s_if_vals;
    __shared__ uint32_t             s_tu;

    uint32_t wid  = blockIdx.x;
    uint32_t lane = threadIdx.x;
    PpScratch scr{d_scratch_all + (size_t)wid * scratch_per_worker, 0, scratch_per_worker};

    while (true) {
        if (lane == 0) s_tu = atomicAdd(d_next_tu, 1u);
        __syncwarp();
        uint32_t idx = s_tu;
        if (idx >= num_tus) break;
        uint32_t tu = d_tu_list ? d_tu_list[idx] : idx;

        PpTuState g_st = d_states[tu];
        bool use_shash = (g_st.hash_cap <= 8192u && (g_st.hash_cap & 7u) == 0u);
        bool use_sonce = (once_words > 0u && once_words <= 256u);

        // 100% coalesced 16-byte uint4 load of hash_head + bloom + pragma_once into on-chip SMEM!
        if (use_shash) {
            uint32_t nh16 = g_st.hash_cap >> 3;
            const uint4* src_h = (const uint4*)g_st.hash_head;
            uint4*       dst_h = (uint4*)s_hash_head;
            for (uint32_t i = lane; i < nh16; i += 32u) dst_h[i] = src_h[i];
        }
        {
            const uint4* src_b = (const uint4*)g_st.bloom;
            uint4*       dst_b = (uint4*)s_bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
        }
        if (use_sonce) {
            for (uint32_t i = lane; i < once_words; i += 32u) s_once[i] = g_st.pragma_once[i];
        }
        __syncwarp();

        if (lane == 0) {
            PpTuState lst = g_st;
            if (use_shash) lst.hash_head = s_hash_head;
            lst.bloom = s_bloom;
            if (use_sonce) lst.pragma_once = s_once;
            scr.pos = 0;
            uint32_t nc = 0;
            const uint64_t t0 = d_p1_prof ? clock64() : 0ULL;
            run_pp_skeleton_one(tu, d_tus[tu].vfs_file_id, false, vfs, sh, lst, scr,
                                d_dirs, total_dirs, d_fdir_start, d_fdir_end, d_fbase_nl, d_file_pure_guard,
                                nullptr, 0,
                                d_chunks + (size_t)tu * max_chunks_per_tu, max_chunks_per_tu, nc,
                                d_file_err, d_gap_sub_cnt, d_gap_sub_off, d_vfs_subchunks, nullptr, d_p1_prof, p1h, &s_if_vals, iffb);
            pp_note_time(d_p1_prof, 24u, t0);
            d_tu_chunk_counts[tu]   = nc;
            d_states[tu].num_macros = lst.num_macros;
            d_states[tu].epoch      = lst.epoch;
            d_states[tu].err_code   = lst.err_code;
        }
        __syncwarp();

        // 100% coalesced 16-byte uint4 flush back to global d_states[tu] for Pass 2!
        if (use_shash) {
            uint32_t nh16 = g_st.hash_cap >> 3;
            const uint4* src_h = (const uint4*)s_hash_head;
            uint4*       dst_h = (uint4*)g_st.hash_head;
            for (uint32_t i = lane; i < nh16; i += 32u) dst_h[i] = src_h[i];
        }
        {
            const uint4* src_b = (const uint4*)s_bloom;
            uint4*       dst_b = (uint4*)g_st.bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
        }
        if (use_sonce) {
            for (uint32_t i = lane; i < once_words; i += 32u) g_st.pragma_once[i] = s_once[i];
        }
        __syncwarp();
    }
}

// ============================================================
// Pass 2: Single-Pass Parallel Macro Expansion + SMEM Bloom + uint4 Gather!
// ============================================================
__global__ void k_pp_compact_chunks(
    const PpChunk* __restrict__ d_raw_chunks,
    const uint32_t* __restrict__ d_tu_counts,
    const uint32_t* __restrict__ d_tu_offsets,
    uint32_t num_tus, uint32_t max_chunks_per_tu,
    PpChunk* __restrict__ d_flat_chunks)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t cnt = d_tu_counts[tu];
    uint32_t dst_base = d_tu_offsets[tu];
    const PpChunk* src = d_raw_chunks + (size_t)tu * max_chunks_per_tu;
    for (uint32_t i = threadIdx.x; i < cnt; i += blockDim.x) {
        d_flat_chunks[dst_base + i] = src[i];
    }
}

// ============================================================
// Pass 0 Static VFS Gap Pre-Splitting + Zero-Scan Pass 1.5!
// ============================================================
__device__ __forceinline__ uint32_t pp_vfs_line_at(
    const char* data, const uint32_t* d_chunk_nl, uint32_t file_base_nl, uint32_t g_off)
{
    uint32_t cid = g_off >> 8;
    uint32_t nl = d_chunk_nl[cid];
    uint32_t base = cid << 8;
    for (uint32_t p = base; p < g_off; p++) if (data[p] == '\n') nl++;
    return (nl - file_base_nl) + 1u;
}

__device__ __forceinline__ bool pp_subchunk_is_raw_safe(
    const char* data, uint32_t s, uint32_t e, const uint32_t* d_gbloom)
{
    uint32_t p = s;
    while (p < e) {
        unsigned char c = (unsigned char)data[p];
        if (c == '/' || c == '\\') return false;
        if (c == '"' || c == '\'') {
            char q = (char)c; p++;
            while (p < e && data[p] != q) {
                if (data[p] == '\\' && p + 1 < e) {
                    if (data[p + 1] == '\n') return false;
                    p += 2;
                } else p++;
            }
            if (p < e) p++;
            continue;
        }
        if (is_ident_start_ch(c)) {
            uint64_t h = 14695981039346656037ULL;
            h ^= c; h *= 1099511628211ULL;
            uint32_t j = p + 1;
            while (j < e && is_ident_cont_ch((unsigned char)data[j])) {
                h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
            }
            if (pp_is_special_builtin(data + p, j - p) ||
                bloom_test_ldg(d_gbloom, PP_GBLOOM_MASK, h)) {
                return false;
            }
            p = j; continue;
        }
        p++;
    }
    return true;
}

__device__ __forceinline__ void vfs_gap_bounds(
    const GpuVfs& vfs, const VfsDirEntry* d_dirs, const int32_t* d_owner_fid,
    const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl,
    uint32_t total_dirs, uint32_t gid,
    int32_t& out_fid, uint32_t& out_gs, uint32_t& out_ge, uint32_t& out_line0, uint8_t& out_gflags)
{
    if (gid < total_dirs) {
        int32_t fid = d_owner_fid[gid];
        out_fid = fid;
        if (fid < 0) { out_gs = out_ge = 0; out_line0 = 1; out_gflags = GAP_WS_ONLY; return; }
        uint32_t ds = d_fdir_s[fid];
        if (gid == ds) {
            out_gs    = vfs.d_files[fid].data_off;
            out_line0 = 1u;
        } else {
            out_gs    = d_dirs[gid - 1u].global_end;
            out_line0 = (d_dirs[gid - 1u].end_global_nl - d_fbase_nl[fid]) + 1u;
        }
        out_ge     = d_dirs[gid].global_start;
        out_gflags = d_dirs[gid].gap_flags;
    } else {
        int32_t fid = (int32_t)(gid - total_dirs);
        out_fid = fid;
        uint32_t ds = d_fdir_s[fid];
        uint32_t de = d_fdir_e[fid];
        if (de > ds) {
            out_gs    = d_dirs[de - 1u].global_end;
            out_line0 = (d_dirs[de - 1u].end_global_nl - d_fbase_nl[fid]) + 1u;
        } else {
            out_gs    = vfs.d_files[fid].data_off;
            out_line0 = 1u;
        }
        out_ge     = vfs.d_files[fid].data_off + vfs.d_files[fid].data_len;
        out_gflags = 0;
    }
}

// May a text be cut behind the line end at p? Not within a line that goes on, and not between the name of a macro and
// its arguments. `last` is the last character of the code in front, or 0 if that isn't known. Anything but these four
// may be the end of a name or of a call that gives one: then the next thing has to be no `(`.
__device__ __forceinline__ bool pp_may_cut(const char* data, uint32_t p, uint32_t begin, uint32_t end, char last) {
    for (uint32_t q = p; q > begin; q--) {
        const char c = data[q - 1u];
        if (c == '\\') return false;
        if (c != ' ' && c != '\t' && c != '\r') break;
    }
    if (last == ';' || last == ',' || last == '{' || last == '}') return true;
    const uint32_t lim = end - p > 1024u ? p + 1024u : end;
    for (uint32_t q = p + 1u; q < lim; q++) {
        const char c = data[q];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f') continue;
        if (c != '/' || q + 1u >= lim) return c != '(' && c != '\\' && c != '?' && c != '/'; // `??/` may join lines
        if (data[q + 1u] != '*') return data[q + 1u] != '/' && data[q + 1u] != '\\' && data[q + 1u] != '?';
        for (q += 2u; q + 1u < lim && !(data[q] == '*' && data[q + 1u] == '/'); q++) {}
        q++; // at the last character of the comment
    }
    return false;
}

__device__ __noinline__ uint32_t pp_vfs_split_small_scan(
    const char* data, const uint32_t* d_hbloom,
    uint32_t gs, uint32_t len, uint32_t line0, uint32_t norm_tgt,
    bool known_heavy, bool init_heavy,
    bool emit, VfsSubChunk* out, uint32_t out_base)
{
    if (len <= 24u) {
        if (emit) out[out_base] = {gs, len, line0, CHK_NORMAL | ((known_heavy && init_heavy) ? CHK_HEAVY : 0u)};
        return 1u;
    }
    const char* s = data + gs;

    bool saw_heavy = known_heavy ? init_heavy : false;
    if (!known_heavy && len <= norm_tgt) {
        uint32_t p = 0;
        while (p < len) {
            unsigned char ch = (unsigned char)s[p];
            if (ch == '/' && p + 1 < len && s[p + 1] == '/') { p += 2; while (p < len && s[p] != '\n') p++; continue; }
            if (ch == '/' && p + 1 < len && s[p + 1] == '*') {
                p += 2; while (p + 1 < len && !(s[p] == '*' && s[p + 1] == '/')) p++;
                if (p + 1 < len) p += 2; continue;
            }
            if (ch == '"' || ch == '\'') {
                char q = (char)ch; p++;
                while (p < len && s[p] != q) { if (s[p] == '\\' && p + 1 < len) p += 2; else p++; }
                if (p < len) p++; continue;
            }
            if (is_ident_start_ch(ch)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= ch; h *= 1099511628211ULL;
                uint32_t j = p + 1;
                while (j < len && is_ident_cont_ch((unsigned char)s[j])) {
                    h ^= (unsigned char)s[j++]; h *= 1099511628211ULL;
                }
                if (bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) { saw_heavy = true; break; }
                p = j; continue;
            }
            p++;
        }
        if (!saw_heavy) {
            if (emit) out[out_base] = {gs, len, line0, CHK_NORMAL};
            return 1u;
        }
    }
    if (known_heavy && !saw_heavy && len <= norm_tgt) {
        if (emit) out[out_base] = {gs, len, line0, CHK_NORMAL};
        return 1u;
    }

    uint32_t cnt = 0;
    uint32_t cur = 0;
    uint32_t cur_line = line0;
    uint32_t lines_since_cur = 0;
    int pdepth = 0;
    bool in_bcom = false, in_lcom = false, in_str = false, in_chr = false;
    bool check_heavy = (!known_heavy || init_heavy);
    bool cur_has_heavy = false;
    char last_non_ws = 0;
    uint32_t p = 0;

    auto emit_piece = [&](uint32_t piece_end) {
        uint32_t plen = piece_end - cur;
        if (plen == 0) return;
        if (emit) out[out_base + cnt] = {gs + cur, plen, cur_line, CHK_NORMAL | (cur_has_heavy ? CHK_HEAVY : 0u)};
        cnt++;
        cur_line += lines_since_cur;
        lines_since_cur = 0;
        cur = piece_end;
        cur_has_heavy = false;
    };

    while (p < len) {
        unsigned char ch = (unsigned char)s[p];
        if (in_lcom) {
            if (ch == '\n') { in_lcom = false; lines_since_cur++; }
            p++; continue;
        }
        if (in_bcom) {
            if (ch == '\n') lines_since_cur++;
            if (ch == '*' && p + 1 < len && s[p + 1] == '/') { in_bcom = false; p += 2; continue; }
            p++; continue;
        }
        if (in_str || in_chr) {
            if (ch == '\\' && p + 1 < len) {
                if (s[p + 1] == '\n') lines_since_cur++;
                p += 2; continue;
            }
            if (ch == '\n') lines_since_cur++;
            if ((in_str && ch == '"') || (in_chr && ch == '\'')) { in_str = false; in_chr = false; }
            p++; continue;
        }
        if (ch == '\\' && p + 1 < len && s[p + 1] == '\n') { lines_since_cur++; p += 2; continue; }
        if (ch == '/' && p + 1 < len && s[p + 1] == '/') { in_lcom = true; p += 2; continue; }
        if (ch == '/' && p + 1 < len && s[p + 1] == '*') { in_bcom = true; p += 2; continue; }
        if (ch == '"') { in_str = true; last_non_ws = '"'; p++; continue; }
        if (ch == '\'') { in_chr = true; last_non_ws = '\''; p++; continue; }
        if (ch == '(') { pdepth++; last_non_ws = '('; p++; continue; }
        if (ch == ')') { if (pdepth > 0) pdepth--; last_non_ws = ')'; p++; continue; }

        if (check_heavy && !cur_has_heavy && is_ident_start_ch(ch)) {
            uint64_t h = 14695981039346656037ULL;
            h ^= ch; h *= 1099511628211ULL;
            uint32_t j = p + 1;
            while (j < len && is_ident_cont_ch((unsigned char)s[j])) {
                h ^= (unsigned char)s[j++]; h *= 1099511628211ULL;
            }
            if (bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) cur_has_heavy = true;
            last_non_ws = s[j - 1];
            p = j; continue;
        }

        if (ch == ',' && cur_has_heavy && pdepth == 0 && last_non_ws == ')' && p + 1 < len) {
            emit_piece(p + 1);
            last_non_ws = ',';
            p++; continue;
        }

        if (ch == '\n') {
            lines_since_cur++;
            bool heavy_end = cur_has_heavy && (last_non_ws == ';' || last_non_ws == ')' || last_non_ws == ',');
            if (pdepth == 0 && (heavy_end || p + 1 - cur >= norm_tgt) && pp_may_cut(s, p, 0u, len, last_non_ws)) {
                emit_piece(p + 1);
            }
            p++; continue;
        }
        if (ch != ' ' && ch != '\t' && ch != '\r') last_non_ws = (char)ch;
        p++;
    }
    if (cur < len) emit_piece(len);
    return (cnt > 0) ? cnt : 1u;
}

__global__ void k_vfs_presplit_small_count(
    GpuVfs vfs,
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint32_t* __restrict__ d_hbloom,
    uint32_t total_dirs, uint32_t num_gaps, uint32_t norm_tgt,
    uint32_t* __restrict__ d_gap_sub_cnt,
    uint32_t* __restrict__ d_giant_gids,
    uint32_t* __restrict__ d_num_giants)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_gaps) return;
    int32_t fid; uint32_t gs, ge, line0; uint8_t gflags;
    vfs_gap_bounds(vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, total_dirs, gid, fid, gs, ge, line0, gflags);
    if (ge <= gs || (gflags & GAP_WS_ONLY)) { d_gap_sub_cnt[gid] = 0; return; }
    if (gflags & GAP_RAW_COPY_SAFE) { d_gap_sub_cnt[gid] = 1u; return; }
    uint32_t glen = ge - gs;
    if (glen > 4096u) {
        d_gap_sub_cnt[gid] = 0;
        d_giant_gids[atomicAdd(d_num_giants, 1u)] = gid;
        return;
    }
    bool known_h = (gid < total_dirs);
    bool is_h    = (gflags & GAP_HAS_HEAVY) != 0;
    if (known_h && !is_h && glen <= norm_tgt) {
        d_gap_sub_cnt[gid] = 1u;
        return;
    }
    d_gap_sub_cnt[gid] = pp_vfs_split_small_scan(vfs.d_data, d_hbloom, gs, glen, line0, norm_tgt, known_h, is_h, false, nullptr, 0);
}

__global__ void k_vfs_presplit_small_emit(
    GpuVfs vfs,
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint32_t* __restrict__ d_hbloom,
    uint32_t total_dirs, uint32_t num_gaps, uint32_t norm_tgt,
    const uint32_t* __restrict__ d_gap_sub_off,
    VfsSubChunk* __restrict__ d_subchunks)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_gaps) return;
    int32_t fid; uint32_t gs, ge, line0; uint8_t gflags;
    vfs_gap_bounds(vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, total_dirs, gid, fid, gs, ge, line0, gflags);
    if (ge <= gs || (gflags & GAP_WS_ONLY)) return;
    uint32_t out_base = d_gap_sub_off[gid];
    if (gflags & GAP_RAW_COPY_SAFE) {
        d_subchunks[out_base] = {gs, ge - gs, line0, CHK_RAW_COPY_SAFE};
        return;
    }
    uint32_t glen = ge - gs;
    if (glen > 4096u) return;
    bool known_h = (gid < total_dirs);
    bool is_h    = (gflags & GAP_HAS_HEAVY) != 0;
    if (known_h && !is_h && glen <= norm_tgt) {
        d_subchunks[out_base] = {gs, glen, line0, CHK_NORMAL};
        return;
    }
    pp_vfs_split_small_scan(vfs.d_data, d_hbloom, gs, glen, line0, norm_tgt, known_h, is_h, true, d_subchunks, out_base);
}

struct GiantTileDesc {
    uint32_t gi;
    uint32_t gid;
    uint32_t tidx;
    uint32_t ts;
    uint32_t te;
};

struct GiantTileScan {
    int      uc;
    int      uo;
    uint32_t flags; // bit0=has_heavy, bit1=not_raw, bit2=dfa_bad
};

struct GiantGapMeta {
    uint32_t gs;
    uint32_t ge;
    uint32_t line0;
    uint32_t fbase;
    uint32_t target;
    uint32_t flags; // bit0=all_raw, bit1=has_heavy, bit2=dfa_bad
};

static constexpr uint32_t PP_GIANT_TILE_BYTES = 32768u;
static constexpr uint32_t PP_MAX_TILE_CUTS    = 512u;

__global__ void k_vfs_giant_count_tiles(
    GpuVfs vfs,
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_chunk_st,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_giant_gids,
    uint32_t num_giants,
    uint32_t* __restrict__ d_gtile_cnt,
    GiantGapMeta* __restrict__ d_ggap_meta)
{
    uint32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= num_giants) return;
    uint32_t gid = d_giant_gids[gi];
    int32_t fid; uint32_t gs, ge, line0; uint8_t gflags;
    vfs_gap_bounds(vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, total_dirs, gid, fid, gs, ge, line0, gflags);
    uint32_t L = (ge > gs) ? (ge - gs) : 0u;
    bool dfa_ok = (L > 0u) && (pp_vfs_dfa_state_at(vfs.d_data, d_chunk_st, gs) == S_CODE);
    uint32_t nt = 1u;
    if (dfa_ok) {
        nt = (L + PP_GIANT_TILE_BYTES - 1u) / PP_GIANT_TILE_BYTES;
        if (nt < 1u) nt = 1u;
        if (nt > 256u) nt = 256u;
    }
    d_gtile_cnt[gi] = nt;
    d_ggap_meta[gi] = {gs, ge, line0, (fid >= 0) ? d_fbase_nl[fid] : 0u, 0u, dfa_ok ? 0u : 4u};
}

__global__ void k_vfs_giant_build_tiles(
    const uint32_t* __restrict__ d_giant_gids,
    const uint32_t* __restrict__ d_gtile_cnt,
    const uint32_t* __restrict__ d_gtile_off,
    const GiantGapMeta* __restrict__ d_ggap_meta,
    uint32_t num_giants,
    GiantTileDesc* __restrict__ d_tiles)
{
    uint32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= num_giants) return;
    uint32_t gid = d_giant_gids[gi];
    uint32_t nt  = d_gtile_cnt[gi];
    uint32_t off = d_gtile_off[gi];
    uint32_t gs  = d_ggap_meta[gi].gs;
    uint32_t ge  = d_ggap_meta[gi].ge;
    uint32_t L   = ge - gs;
    uint32_t step = ((L + nt - 1u) / nt + 255u) & ~255u;
    if (step < 256u) step = 256u;
    for (uint32_t t = 0; t < nt; t++) {
        uint32_t ts = (t == 0u) ? gs : ((gs + t * step) & ~255u);
        if (ts < gs) ts = gs;
        if (ts > ge) ts = ge;
        uint32_t te = (t + 1u == nt) ? ge : ((gs + (t + 1u) * step) & ~255u);
        if (te < ts) te = ts;
        if (te > ge) te = ge;
        d_tiles[off + t] = {gi, gid, t, ts, te};
    }
}

// 1 block of 256 threads per 32KB tile (128 bytes/thread on all cores)
__global__ void k_vfs_giant_tile_scan(
    const char* __restrict__ data,
    const uint8_t* __restrict__ d_chunk_st,
    const uint32_t* __restrict__ d_gbloom,
    const uint32_t* __restrict__ d_hbloom,
    const GiantTileDesc* __restrict__ d_tiles,
    const GiantGapMeta* __restrict__ d_ggap_meta,
    uint32_t num_tiles,
    GiantTileScan* __restrict__ d_scans)
{
    uint32_t ti = blockIdx.x;
    if (ti >= num_tiles) return;
    __shared__ int      s_uc[256];
    __shared__ int      s_uo[256];
    __shared__ uint32_t s_fl;

    GiantTileDesc td = d_tiles[ti];
    GiantGapMeta  gm = d_ggap_meta[td.gi];
    uint32_t tid = threadIdx.x;
    if (gm.flags & 4u) {
        if (tid == 0) d_scans[ti] = {0, 0, 4u};
        return;
    }
    if (tid == 0) s_fl = 0u;
    __syncthreads();

    uint32_t ts = td.ts, te = td.te;
    uint32_t L = (te > ts) ? (te - ts) : 0u;
    uint32_t step = (L + 255u) >> 8;
    if (step < 256u) step = 256u;
    step = (step + 255u) & ~255u;
    uint32_t s_t = (tid == 0u) ? ts : (((ts + tid * step) & ~255u));
    if (s_t < ts) s_t = ts;
    if (s_t > te) s_t = te;
    uint32_t e_t = (tid == 255u) ? te : (((ts + (tid + 1u) * step) & ~255u));
    if (e_t < s_t) e_t = s_t;
    if (e_t > te) e_t = te;

    uint8_t entry_st = (s_t == gm.gs) ? S_CODE : d_chunk_st[s_t >> 8];
    int uc = 0, uo = 0;
    bool my_heavy = false;
    bool my_raw = (s_t >= e_t) || (entry_st == S_CODE);
    uint8_t st = entry_st;
    uint32_t p = s_t;
    while (p < e_t) {
        unsigned char ch = (unsigned char)data[p];
        if (st == S_CODE) {
            if (ch == '/' || ch == '\\') { my_raw = false; st = dfa_apply(dfa_char_trans(ch), st); p++; continue; }
            if (ch == '(') { uo++; p++; continue; }
            if (ch == ')') { if (uo > 0) uo--; else uc++; p++; continue; }
            if (ch == '"' || ch == '\'') { st = dfa_apply(dfa_char_trans(ch), st); p++; continue; }
            if ((my_raw || !my_heavy) && is_ident_start_ch(ch)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= ch; h *= 1099511628211ULL;
                uint32_t j = p + 1u;
                while (j < e_t && is_ident_cont_ch((unsigned char)data[j])) {
                    h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
                }
                if (my_raw && (pp_is_special_builtin(data + p, j - p) ||
                               bloom_test_ldg(d_gbloom, PP_GBLOOM_MASK, h))) {
                    my_raw = false;
                }
                if (!my_heavy && d_hbloom && bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) my_heavy = true;
                p = j; continue;
            }
            p++; continue;
        }
        if (ch == '\\' && p + 1u < e_t && data[p + 1u] == '\n') my_raw = false;
        st = dfa_apply(dfa_char_trans(ch), st);
        p++;
    }
    s_uc[tid] = uc;
    s_uo[tid] = uo;
    uint32_t my_fl = (my_heavy ? 1u : 0u) | (!my_raw ? 2u : 0u);
    if (my_fl) atomicOr(&s_fl, my_fl);
    __syncthreads();

    if (tid == 0) {
        int t_uc = 0, t_uo = 0;
        for (int k = 0; k < 256; k++) {
            int m = (t_uo < s_uc[k]) ? t_uo : s_uc[k];
            t_uc += (s_uc[k] - m);
            t_uo = (t_uo - m) + s_uo[k];
        }
        d_scans[ti] = {t_uc, t_uo, s_fl};
    }
}

__global__ void k_vfs_giant_reduce(
    const uint32_t* __restrict__ d_gtile_cnt,
    const uint32_t* __restrict__ d_gtile_off,
    const GiantTileScan* __restrict__ d_scans,
    uint32_t num_giants, uint32_t norm_tgt,
    GiantGapMeta* __restrict__ d_ggap_meta,
    int* __restrict__ d_tile_pbal,
    const uint32_t* __restrict__ d_giant_gids,
    VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs)
{
    uint32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= num_giants) return;
    GiantGapMeta gm = d_ggap_meta[gi];
    uint32_t nt  = d_gtile_cnt[gi];
    uint32_t off = d_gtile_off[gi];
    if (gm.flags & 4u) {
        d_tile_pbal[off] = 0;
        return;
    }
    int bal = 0;
    uint32_t or_fl = 0;
    for (uint32_t t = 0; t < nt; t++) {
        d_tile_pbal[off + t] = bal;
        GiantTileScan sc = d_scans[off + t];
        or_fl |= sc.flags;
        bal -= sc.uc;
        if (bal < 0) bal = 0;
        bal += sc.uo;
    }
    bool has_heavy = (or_fl & 1u) != 0u;
    bool all_raw   = (or_fl & 2u) == 0u;
    const uint32_t gid = d_giant_gids[gi];
    if (bal > 0 && !all_raw && gid < total_dirs) d_dirs[gid].gap_flags |= (uint8_t)(GAP_UNBAL_OPEN_PAREN | ((bal < 15 ? bal : 15) << 4));
    uint32_t L = gm.ge - gm.gs;
    uint32_t tgt = has_heavy ? 192u : norm_tgt;
    if (L / tgt > 1536u) tgt = (L / 1536u) + 1u;
    if (tgt > 8192u) tgt = 8192u; // a worker reads about 4 MB in a second, and the largest piece decides
    if (tgt < 192u) tgt = 192u;
    gm.target = tgt;
    gm.flags  = (all_raw ? 1u : 0u) | (has_heavy ? 2u : 0u);
    d_ggap_meta[gi] = gm;
}

__global__ void k_vfs_giant_tile_split(
    const char* __restrict__ data,
    const uint8_t* __restrict__ d_chunk_st,
    const uint32_t* __restrict__ d_hbloom,
    const GiantTileDesc* __restrict__ d_tiles,
    const GiantGapMeta* __restrict__ d_ggap_meta,
    const int* __restrict__ d_tile_pbal,
    uint32_t num_tiles,
    uint32_t* __restrict__ d_tile_cut_cnt,
    uint32_t* __restrict__ d_tile_cuts)
{
    uint32_t ti = blockIdx.x;
    if (ti >= num_tiles) return;
    __shared__ int      s_uc[256];
    __shared__ int      s_uo[256];
    __shared__ int      s_pbal[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];

    GiantTileDesc td = d_tiles[ti];
    GiantGapMeta  gm = d_ggap_meta[td.gi];
    uint32_t tid = threadIdx.x;
    uint32_t* my_cuts_out = d_tile_cuts + (size_t)ti * PP_MAX_TILE_CUTS;

    if (gm.flags & 4u) {
        if (tid == 0) d_tile_cut_cnt[ti] = 0u;
        return;
    }
    // Instant O(1) newline cut for all-raw data tables (metasound_data.h, twinvq_data.h, ralfdata.h, crc32.h!)
    if (gm.flags & 1u) {
        if (tid == 0) {
            if (td.tidx == 0u || td.ts >= gm.ge) {
                d_tile_cut_cnt[ti] = 0u;
            } else {
                uint32_t p = td.ts;
                uint32_t lim = p + 1024u;
                if (lim > td.te) lim = td.te;
                while (p < lim && data[p] != '\n') p++;
                if (p < td.te && data[p] == '\n' && p + 1u < gm.ge) {
                    my_cuts_out[0] = p + 1u;
                    d_tile_cut_cnt[ti] = 1u;
                } else {
                    d_tile_cut_cnt[ti] = 0u;
                }
            }
        }
        return;
    }

    uint32_t ts = td.ts, te = td.te;
    uint32_t L = (te > ts) ? (te - ts) : 0u;
    uint32_t target = gm.target;
    uint32_t step = (L + 255u) >> 8;
    if (step < target) step = target;
    step = (step + 255u) & ~255u;
    uint32_t s_t = (tid == 0u) ? ts : (((ts + tid * step) & ~255u));
    if (s_t < ts) s_t = ts;
    if (s_t > te) s_t = te;
    uint32_t e_t = (tid == 255u) ? te : (((ts + (tid + 1u) * step) & ~255u));
    if (e_t < s_t) e_t = s_t;
    if (e_t > te) e_t = te;

    uint8_t entry_st = (s_t == gm.gs) ? S_CODE : d_chunk_st[s_t >> 8];
    int uc = 0, uo = 0;
    {
        uint8_t st = entry_st;
        uint32_t p = s_t;
        while (p < e_t) {
            unsigned char ch = (unsigned char)data[p];
            if (st == S_CODE) {
                if (ch == '(') { uo++; p++; continue; }
                if (ch == ')') { if (uo > 0) uo--; else uc++; p++; continue; }
                if (ch == '/' || ch == '\\' || ch == '"' || ch == '\'') {
                    st = dfa_apply(dfa_char_trans(ch), st);
                }
                p++; continue;
            }
            st = dfa_apply(dfa_char_trans(ch), st);
            p++;
        }
    }
    s_uc[tid] = uc;
    s_uo[tid] = uo;
    __syncthreads();

    if (tid == 0) {
        int bal = d_tile_pbal[ti];
        for (int k = 0; k < 256; k++) {
            s_pbal[k] = bal;
            bal -= s_uc[k];
            if (bal < 0) bal = 0;
            bal += s_uo[k];
        }
    }
    __syncthreads();

    char init_non_ws = 0;
    if (s_t > gm.gs && s_t < gm.ge && entry_st == S_CODE) { // else what is in front is no code
        uint32_t q = s_t;
        uint32_t lim = (s_t > gm.gs + 32u) ? (s_t - 32u) : gm.gs;
        while (q > lim) {
            char pc = data[q - 1u];
            if (pc != ' ' && pc != '\t' && pc != '\r') { init_non_ws = pc; break; }
            q--;
        }
    }

    bool check_h = (gm.flags & 2u) != 0u && d_hbloom != nullptr;
    uint32_t my_sp[16];
    uint32_t my_cnt = 0u;
    if (s_t < e_t) {
        uint8_t st = entry_st;
        int pdepth = s_pbal[tid];
        uint32_t last_cut = s_t;
        bool allow_first = (s_t > gm.gs);
        bool cur_h = false;
        char last_non_ws = init_non_ws;
        uint32_t p = s_t;
        while (p < e_t) {
            unsigned char ch = (unsigned char)data[p];
            if (st == S_CODE) {
                if (ch == '(') { pdepth++; last_non_ws = '('; p++; continue; }
                if (ch == ')') { if (pdepth > 0) pdepth--; last_non_ws = ')'; p++; continue; }
                if (check_h && !cur_h && is_ident_start_ch(ch)) {
                    uint64_t h = 14695981039346656037ULL;
                    h ^= ch; h *= 1099511628211ULL;
                    uint32_t j = p + 1u;
                    while (j < e_t && is_ident_cont_ch((unsigned char)data[j])) {
                        h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
                    }
                    if (bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) cur_h = true;
                    last_non_ws = data[j - 1u];
                    p = j; continue;
                }
                if (ch == '\n') {
                    bool heavy_end = cur_h && (last_non_ws == ';' || last_non_ws == ')' || last_non_ws == ',');
                    if (p + 1u < gm.ge && pdepth == 0 && (heavy_end || allow_first || p + 1u - last_cut >= target) &&
                        pp_may_cut(data, p, gm.gs, gm.ge, last_non_ws)) {
                        if (my_cnt < 16u) my_sp[my_cnt] = (p + 1u) | (cur_h ? 0x80000000u : 0u);
                        my_cnt++;
                        last_cut = p + 1u;
                        allow_first = false;
                        cur_h = false;
                    }
                    p++; continue;
                }
                if (ch == '/' || ch == '\\' || ch == '"' || ch == '\'') {
                    if (ch != '/' && ch != '\\') last_non_ws = (char)ch;
                    st = dfa_apply(dfa_char_trans(ch), st);
                    p++; continue;
                }
                if (ch != ' ' && ch != '\t' && ch != '\r') last_non_ws = (char)ch;
                p++; continue;
            }
            st = dfa_apply(dfa_char_trans(ch), st);
            p++;
        }
    }
    if (my_cnt > 16u) my_cnt = 16u;
    s_cnt[tid] = my_cnt;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        for (int k = 0; k < 256; k++) {
            s_off[k] = acc;
            acc += s_cnt[k];
        }
        if (acc > PP_MAX_TILE_CUTS) acc = PP_MAX_TILE_CUTS;
        d_tile_cut_cnt[ti] = acc;
    }
    __syncthreads();

    uint32_t wbase = s_off[tid];
    for (uint32_t k = 0; k < my_cnt; k++) {
        if (wbase + k < PP_MAX_TILE_CUTS) my_cuts_out[wbase + k] = my_sp[k];
    }
}

__global__ void k_vfs_giant_fill_gap_cnt(
    const uint32_t* __restrict__ d_giant_gids,
    const uint32_t* __restrict__ d_gtile_cnt,
    const uint32_t* __restrict__ d_gtile_off,
    const uint32_t* __restrict__ d_tile_cut_off,
    uint32_t num_giants,
    uint32_t* __restrict__ d_gap_sub_cnt)
{
    uint32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= num_giants) return;
    uint32_t t0 = d_gtile_off[gi];
    uint32_t t1 = t0 + d_gtile_cnt[gi];
    uint32_t ncuts = d_tile_cut_off[t1] - d_tile_cut_off[t0];
    d_gap_sub_cnt[d_giant_gids[gi]] = ncuts + 1u;
}

__global__ void k_vfs_giant_compact_cuts(
    const uint32_t* __restrict__ d_tile_cut_cnt,
    const uint32_t* __restrict__ d_tile_cut_off,
    const uint32_t* __restrict__ d_tile_cuts,
    uint32_t num_tiles,
    uint32_t* __restrict__ d_flat_cuts)
{
    uint32_t ti = blockIdx.x;
    if (ti >= num_tiles) return;
    uint32_t cnt = d_tile_cut_cnt[ti];
    uint32_t dst = d_tile_cut_off[ti];
    const uint32_t* src = d_tile_cuts + (size_t)ti * PP_MAX_TILE_CUTS;
    for (uint32_t i = threadIdx.x; i < cnt; i += blockDim.x) {
        d_flat_cuts[dst + i] = src[i];
    }
}

// 1 block per giant tile -> emits ALL subchunks on all cores
__global__ void k_vfs_giant_tile_emit(
    const char* __restrict__ data,
    const uint32_t* __restrict__ d_chunk_nl,
    const uint32_t* __restrict__ d_gbloom,
    const GiantTileDesc* __restrict__ d_tiles,
    const GiantGapMeta* __restrict__ d_ggap_meta,
    const uint32_t* __restrict__ d_gtile_cnt,
    const uint32_t* __restrict__ d_gtile_off,
    const uint32_t* __restrict__ d_tile_cut_cnt,
    const uint32_t* __restrict__ d_tile_cut_off,
    const uint32_t* __restrict__ d_flat_cuts,
    const uint32_t* __restrict__ d_gap_sub_off,
    uint32_t num_tiles,
    VfsSubChunk* __restrict__ d_subchunks)
{
    uint32_t ti = blockIdx.x;
    if (ti >= num_tiles) return;
    GiantTileDesc td = d_tiles[ti];
    GiantGapMeta  gm = d_ggap_meta[td.gi];
    uint32_t nt       = d_gtile_cnt[td.gi];
    uint32_t gap_t0   = d_gtile_off[td.gi];
    uint32_t gap_c0   = d_tile_cut_off[gap_t0];
    uint32_t gap_c1   = d_tile_cut_off[gap_t0 + nt];
    uint32_t total_c  = gap_c1 - gap_c0;
    uint32_t my_c0    = d_tile_cut_off[ti] - gap_c0;
    uint32_t my_cnt   = d_tile_cut_cnt[ti];
    bool is_last_tile = (td.tidx + 1u == nt);
    uint32_t emit_n   = my_cnt + (is_last_tile ? 1u : 0u);
    uint32_t out_base = d_gap_sub_off[td.gid];
    bool all_raw      = (gm.flags & 1u) != 0u;
    bool gap_heavy    = (gm.flags & 2u) != 0u;

    for (uint32_t j = threadIdx.x; j < emit_n; j += blockDim.x) {
        uint32_t k = my_c0 + j;
        uint32_t ss = (k == 0u) ? gm.gs : (d_flat_cuts[gap_c0 + k - 1u] & 0x7FFFFFFFu);
        uint32_t se = (k == total_c) ? gm.ge : (d_flat_cuts[gap_c0 + k] & 0x7FFFFFFFu);
        bool is_h   = (k == total_c) ? gap_heavy : ((d_flat_cuts[gap_c0 + k] & 0x80000000u) != 0u);
        uint32_t ls = (k == 0u) ? gm.line0 : pp_vfs_line_at(data, d_chunk_nl, gm.fbase, ss);
        bool is_raw = all_raw || pp_subchunk_is_raw_safe(data, ss, se, d_gbloom);
        uint32_t fl = is_raw ? CHK_RAW_COPY_SAFE : (CHK_NORMAL | (is_h ? CHK_HEAVY : 0u));
        d_subchunks[out_base + k] = {ss, (se > ss) ? (se - ss) : 0u, ls, fl};
    }
}

// Zero-scan O(1) Pass 1.5: looks up pre-split VFS sub-chunks per raw gap! (~0.5ms on Linux 695!)
__global__ void k_pp_presplit_count(
    const PpChunk* __restrict__ d_raw_flat,
    uint32_t num_raw,
    const uint32_t* __restrict__ d_gap_sub_cnt,
    uint32_t num_gaps,
    uint32_t* __restrict__ d_split_cnt)
{
    uint32_t rid = blockIdx.x * blockDim.x + threadIdx.x;
    if (rid >= num_raw) return;
    PpChunk c = d_raw_flat[rid];
    bool use_pre = (c.dir_id < num_gaps) &&
                   !(c.flags & (CHK_TU_END | CHK_TMPL_BLOB | CHK_HAS_CONT | CHK_CONT_PREV));
    d_split_cnt[rid] = use_pre ? d_gap_sub_cnt[c.dir_id] - ((c.flags & CHK_DROP_LAST) ? 1u : 0u) : 1u;
}

__global__ void k_pp_presplit_emit(
    const PpChunk* __restrict__ d_raw_flat,
    uint32_t num_raw,
    const uint32_t* __restrict__ d_gap_sub_off,
    const uint32_t* __restrict__ d_gap_sub_cnt,
    const VfsSubChunk* __restrict__ d_vfs_subchunks,
    uint32_t num_gaps,
    const uint32_t* __restrict__ d_split_off,
    PpChunk* __restrict__ d_flat_chunks)
{
    uint32_t rid = blockIdx.x * blockDim.x + threadIdx.x;
    if (rid >= num_raw) return;
    PpChunk c = d_raw_flat[rid];
    uint32_t out_base = d_split_off[rid];
    bool use_pre = (c.dir_id < num_gaps) &&
                   !(c.flags & (CHK_TU_END | CHK_TMPL_BLOB | CHK_HAS_CONT | CHK_CONT_PREV));
    if (!use_pre) {
        d_flat_chunks[out_base] = c;
        return;
    }
    uint32_t soff = d_gap_sub_off[c.dir_id];
    uint32_t scnt = d_gap_sub_cnt[c.dir_id] - ((c.flags & CHK_DROP_LAST) ? 1u : 0u);
    uint32_t inherit_cache = c.flags & (CHK_CACHEABLE | (0xFFu << CHK_LEVEL_SHIFT));
    const uint32_t line_delta = scnt ? c.line_start - d_vfs_subchunks[soff].line_start : 0u; // from #line
    for (uint32_t k = 0; k < scnt; k++) {
        VfsSubChunk sc = d_vfs_subchunks[soff + k];
        PpChunk pc = c;
        pc.src_off    = sc.src_off;
        pc.src_len    = sc.src_len;
        pc.line_start = sc.line_start + line_delta;
        pc.flags      = (sc.flags & CHK_RAW_COPY_SAFE) ? CHK_RAW_COPY_SAFE : (CHK_NORMAL | inherit_cache | (sc.flags & CHK_HEAVY));
        pc.dir_id     = UINT32_MAX;
        d_flat_chunks[out_base + k] = pc;
    }
}

__global__ void k_pp_remap_tu_chunks(
    const uint32_t* __restrict__ d_raw_tu_coff,
    const uint32_t* __restrict__ d_split_off,
    uint32_t num_tus,
    uint32_t* __restrict__ d_final_tu_coff,
    uint32_t* __restrict__ d_final_tu_ccnt)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu > num_tus) return;
    uint32_t ns = d_split_off[d_raw_tu_coff[tu]];
    d_final_tu_coff[tu] = ns;
    if (tu < num_tus) {
        uint32_t ne = d_split_off[d_raw_tu_coff[tu + 1u]];
        d_final_tu_ccnt[tu] = ne - ns;
    }
}

// Source tag in d_chunk_stage_off (upper 32 bits):
//   0x00000000: offset inside d_stage_buf
//   STAGE_TAG_VFS    (0x80000000): raw copy directly from vfs.d_data + lo32
//   STAGE_TAG_HCACHE (0xA0000000): dependency-verified cached header expansion in hc.buf + lo32
//   STAGE_TAG_TMPL   (0xC0000000): cached template blob sh.tmpl_pp_buf + 0
//   STAGE_TAG_COUNTED(0xE0000000): text in which the numbers of __COUNTER__ are filled in, in a buffer of its own + lo32
static constexpr uint32_t STAGE_TAG_VFS    = 0x80000000u;
static constexpr uint32_t STAGE_TAG_HCACHE = 0xA0000000u;
static constexpr uint32_t STAGE_TAG_TMPL   = 0xC0000000u;
static constexpr uint32_t STAGE_TAG_COUNTED = 0xE0000000u;

#include "gpu_text_note.hpp"

struct PpTile {
    uint32_t tu_id;
    uint32_t chunk_start;
    uint32_t chunk_end;
};

__device__ __forceinline__ bool pp_hash_is_active_epoch(
    const PpTuState& st, const PpVfsShared& sh, uint64_t h, uint32_t query_epoch)
{
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return false;
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st.macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= query_epoch && query_epoch < mv.undef_epoch) {
            if (sh.defs[mv.def_id].name_hash == h) return true;
        }
        cur = mv.next;
    }
    return false;
}

__device__ __forceinline__ bool pp_validate_hdr_cache(
    const PpTuState& st, const PpVfsShared& sh, const uint32_t* s_bloom,
    const PpChunk& c, const HdrCacheMeta& m, const HdrCacheDep* all_deps)
{
    if (m.src_off != c.src_off || m.src_len != c.src_len || m.line_start != c.line_start) return false;
    uint32_t d0 = m.dep_off;
    uint32_t dc = m.dep_cnt;
    uint32_t hmask = st.hash_cap - 1u;
    uint32_t ep = c.epoch;
    for (uint32_t k = 0; k < dc; k++) {
        HdrCacheDep dep = all_deps[d0 + k];
        if (dep.def_id == UINT32_MAX) {
            if (bloom_test(s_bloom, PP_BLOOM_MASK, dep.hash)) {
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
                if (cur != PP_HASH_EMPTY) {
                    uint16_t tag = (uint16_t)(dep.hash >> 32);
                    while (cur != PP_HASH_EMPTY) {
                        uint4 raw = *(const uint4*)(st.macros + cur);
                        if ((uint16_t)(raw.w >> 16) == tag && raw.y <= ep && ep < raw.z) {
                            if (sh.defs[raw.x].name_hash == dep.hash) return false;
                        }
                        cur = (uint16_t)(raw.w & 0xFFFFu);
                    }
                }
            }
        } else {
            if (!bloom_test(s_bloom, PP_BLOOM_MASK, dep.hash)) return false;
            uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
            uint16_t tag = (uint16_t)(dep.hash >> 32);
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(st.macros + cur);
                if ((uint16_t)(raw.w >> 16) == tag && raw.y <= ep && ep < raw.z && raw.x == dep.def_id) {
                    found = true;
                    break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
            if (!found) return false;
        }
    }
    return true;
}

// A piece of text that is too much work for one core of the GPU.
struct PpBig {
    uint32_t cid;
    uint32_t slot;        // the place in the header cache that waits for its text, or UINT32_MAX
    uint32_t base, exact; // exact: with the numbers of __COUNTER__ from base on, instead of marks
};
// What the expansion of a batch leaves to do. Counts and lists are per chunk.
struct PpExpandOut {
    unsigned long long* d_err;      // [num_tus]: the first misuse of a macro, (chunk << 32) | (PpErr << 26) | line, or ~0
    uint32_t*           d_num_big;
    PpBig*              d_big;
    uint32_t*           d_num_ctr;  // chunks that use __COUNTER__ and have marks in their text
    uint32_t*           d_ctr;
    uint32_t*           d_num_exact; // chunks that use __COUNTER__ and have to be expanded again with the right numbers
    uint32_t*           d_exact;
    uint32_t*           d_ctr_used; // [chunk]: how many numbers it uses
    const uint32_t*     d_ctr_base; // [work index]: the first number to use, when that is known

    __device__ __forceinline__ void add_counters(uint32_t cid, uint32_t used, bool marks) const {
        if (!used) return;
        d_ctr_used[cid] = used;
        if (marks) d_ctr[atomicAdd(d_num_ctr, 1u)] = cid;
        else       d_exact[atomicAdd(d_num_exact, 1u)] = cid;
    }
};

// Phase 2a: High-throughput 20,480-thread fast-path & 2-way d_dir_cache resolver (ZERO recursion!)
// Resolves 93-98% of all chunks (TMPL, RAW_COPY_SAFE, d_dir_cache hits) using 16KB SMEM Bloom filter;
// appends only the ~2-7% cache misses to d_miss_cids for zero-divergence expansion in Phase 2b!
__global__ void k_pp_fast_resolve(
    PpVfsShared sh, PpHdrCacheDev hc,
    const PpTuState* __restrict__ d_states,
    const PpChunk* __restrict__ d_chunks,
    const PpTile* __restrict__ d_tiles,
    uint32_t num_tiles,
    uint32_t* __restrict__ d_next_tile,
    uint32_t* __restrict__ d_chunk_out_len,
    uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t* __restrict__ d_miss_cids,
    uint32_t* __restrict__ d_num_misses,
    uint32_t* __restrict__ d_hc_stats,
    PpExpandOut eo)
{
    __shared__ alignas(16) uint32_t s_bloom[PP_BLOOM_WORDS]; // 16 KB SMEM per-TU Bloom filter!
    __shared__ uint32_t s_tile_idx;
    uint32_t loaded_tu = UINT32_MAX;

    while (true) {
        if (threadIdx.x == 0) s_tile_idx = atomicAdd(d_next_tile, 1u);
        __syncthreads();
        uint32_t t_idx = s_tile_idx;
        if (t_idx >= num_tiles) break;

        PpTile tile = d_tiles[t_idx];
        if (tile.tu_id != loaded_tu) {
            const uint4* bsrc = (const uint4*)d_states[tile.tu_id].bloom;
            uint4*       bdst = (uint4*)s_bloom;
            for (uint32_t i = threadIdx.x; i < (PP_BLOOM_WORDS >> 2); i += blockDim.x) bdst[i] = bsrc[i];
            loaded_tu = tile.tu_id;
        }
        __syncthreads();

        const PpTuState& st = d_states[tile.tu_id];
        for (uint32_t cid = tile.chunk_start + threadIdx.x; cid < tile.chunk_end; cid += blockDim.x) {
            PpChunk c = d_chunks[cid];
            if (c.flags & CHK_TU_END) {
                d_chunk_out_len[cid] = 1;
                d_chunk_stage_off[cid] = 0;
                continue;
            }
            if (c.flags & CHK_TMPL_BLOB) {
                d_chunk_out_len[cid] = c.src_len;
                d_chunk_stage_off[cid] = (uint64_t)STAGE_TAG_TMPL << 32;
                continue;
            }
            if (c.flags & CHK_CONT_PREV) {
                d_chunk_out_len[cid] = 0;
                d_chunk_stage_off[cid] = 0;
                continue;
            }
            if (c.flags & CHK_RAW_COPY_SAFE) {
                d_chunk_out_len[cid] = c.src_len + 1;
                d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_VFS << 32) | (uint64_t)c.src_off;
                if (d_hc_stats) atomicAdd(d_hc_stats + 6, 1u);
                continue;
            }
            if (hc.state && (c.flags & CHK_CACHEABLE)) {
                uint32_t b0 = hc_bucket_of(c.src_off, c.src_len, hc.bucket_mask);
                bool hit = false;
                for (uint32_t p = 0; p < 4u && !hit; p++) {
                    uint32_t base = ((b0 + p) & hc.bucket_mask) * 2u;
                    for (uint32_t w = 0; w < 2u; w++) {
                        uint32_t slot = base + w;
                        uint32_t stv = ld_acquire_u32(hc.state + slot);
                        if (stv == 2u) {
                            HdrCacheMeta m = hc.meta[slot];
                            if (m.src_off == c.src_off && m.src_len == c.src_len && m.line_start == c.line_start &&
                                pp_validate_hdr_cache(st, sh, s_bloom, c, m, hc.deps)) {
                                eo.add_counters(cid, m.counters, true);
                                d_chunk_out_len[cid]   = m.out_len;
                                d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_HCACHE << 32) | (uint64_t)m.out_off;
                                if (d_hc_stats) atomicAdd(d_hc_stats + 0, 1u);
                                hit = true;
                                break;
                            }
                        } else if (stv == 0u) {
                            p = 4u; break;
                        }
                    }
                }
                if (hit) continue;
            }
            uint32_t mpos = atomicAdd(d_num_misses, 1u);
            d_miss_cids[mpos] = cid;
        }
        __syncthreads();
    }
}


// Phase 2b: Zero-divergence 1-thread-per-warp TU-Sorted L2-Friendly Macro Expander (<<<min(misses, 984), 1>>>)!
// Zero __syncthreads() barrier stalls (100% worker utilization!), 64KB L1/SM, 100% pure LDS/STS SMEM s_stk,
// and TU-grouped d_sorted_cids keeps only ~10 TUs active at once -> bloom + hash_head + macros fit 100% in 6MB L2!
// How many characters one core of the GPU reads and writes for a piece of text before it leaves it to the CPU, which is
// a hundred times as fast at such serial work. Everything waits for the slowest core, and 1 of 1000 pieces needs more.
static constexpr uint32_t PP_GPU_WORK = 8192u;
static constexpr uint32_t PP_WORKER_OUT = 131072u; // room for the text of one piece

// Can the marks in the text of a chunk be replaced by whatever numbers a file has got to?
__host__ __device__ __forceinline__ bool pp_counters_ok(const PpExpCtx& ctx) {
    return ctx.counter_marks && ctx.counter_used <= 0xFFFFu && !ctx.number_matters;
}

__global__ __launch_bounds__(1, 16) void k_pp_expand_misses(
    GpuVfs vfs, PpVfsShared sh, PpHdrCacheDev hc,
    const PpTuState* __restrict__ d_states,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_sorted_cids, // nullptr => expand 0..total_work-1 directly
    uint32_t total_work,
    uint32_t* __restrict__ d_next_miss,
    char* __restrict__ d_scratch_all,
    uint32_t scratch_per_worker,
    char* __restrict__ d_worker_out_all,
    uint32_t worker_out_cap,
    char* __restrict__ d_stage_buf,
    uint64_t* __restrict__ d_stage_bump,
    uint64_t stage_cap,
    uint32_t* __restrict__ d_chunk_out_len,
    uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t* __restrict__ d_hc_stats,
    PpExpandOut eo,
    PpCallCache* __restrict__ d_ccache_all = nullptr,
    char* __restrict__ d_cc_text_all = nullptr)
{
    __shared__ PpIterFrame s_stk[PP_ITER_MAX_STK];
    uint32_t wid = blockIdx.x;
    PpScratch scr{d_scratch_all + (size_t)wid * scratch_per_worker, 0, scratch_per_worker};
    char* w_out = d_worker_out_all + (size_t)wid * worker_out_cap;
    PpCallCache* my_cc = d_ccache_all ? (d_ccache_all + wid) : nullptr;
    char* my_cc_text = d_cc_text_all ? (d_cc_text_all + (size_t)wid * PP_CCACHE_TEXT_CAP) : nullptr;

    while (true) {
        uint32_t m_idx = atomicAdd(d_next_miss, 1u);
        if (m_idx >= total_work) break;

        uint32_t cid = d_sorted_cids ? d_sorted_cids[m_idx] : m_idx;
        PpChunk c = d_chunks[cid];
        if (c.flags & CHK_CONT_PREV) { d_chunk_out_len[cid] = 0; d_chunk_stage_off[cid] = 0; continue; }
        if (!d_sorted_cids) {
            if (c.flags & CHK_TU_END) { d_chunk_out_len[cid] = 1; d_chunk_stage_off[cid] = 0; continue; }
            if (c.flags & CHK_TMPL_BLOB) { d_chunk_out_len[cid] = c.src_len; d_chunk_stage_off[cid] = (uint64_t)STAGE_TAG_TMPL << 32; continue; }
            if (c.flags & CHK_RAW_COPY_SAFE) { d_chunk_out_len[cid] = c.src_len + 1; d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_VFS << 32) | (uint64_t)c.src_off; continue; }
        }
        const PpTuState& st = d_states[c.tu_id];
        const uint32_t* bloom = st.bloom;

        // Re-check content-keyed 2-way open-addressed header cache (caches EVERY header & split sub-chunk!)
        bool claim_fill = false;
        uint32_t fill_slot = UINT32_MAX;
        if (hc.state && (c.flags & CHK_CACHEABLE)) {
            uint32_t b0 = hc_bucket_of(c.src_off, c.src_len, hc.bucket_mask);
            bool hit = false;
            bool saw_busy = false;
            int  same_key_ready = 0;
            uint32_t first_empty = UINT32_MAX;
            for (uint32_t p = 0; p < 4u && !hit; p++) {
                uint32_t base = ((b0 + p) & hc.bucket_mask) * 2u;
                for (uint32_t w = 0; w < 2u; w++) {
                    uint32_t slot = base + w;
                    uint32_t stv = ld_acquire_u32(hc.state + slot);
                    if (stv == 2u) {
                        HdrCacheMeta m = hc.meta[slot];
                        if (m.src_off == c.src_off && m.src_len == c.src_len && m.line_start == c.line_start) {
                            if (pp_validate_hdr_cache(st, sh, bloom, c, m, hc.deps)) {
                                eo.add_counters(cid, m.counters, true);
                                d_chunk_out_len[cid]   = m.out_len;
                                d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_HCACHE << 32) | (uint64_t)m.out_off;
                                if (d_hc_stats) atomicAdd(d_hc_stats + 0, 1u);
                                hit = true;
                                break;
                            }
                            same_key_ready++;
                        }
                    } else if (stv == 1u) {
                        saw_busy = true;
                    } else if (stv == 0u) {
                        if (first_empty == UINT32_MAX) first_empty = slot;
                        p = 4u; break;
                    }
                }
            }
            if (hit) continue;
            if (!saw_busy && same_key_ready < 4 && first_empty != UINT32_MAX) {
                if (atomicCAS(hc.state + first_empty, 0u, 1u) == 0u) {
                    claim_fill = true;
                    fill_slot = first_empty;
                } else if (d_hc_stats) {
                    atomicAdd(d_hc_stats + 7, 1u);
                }
            } else if (d_hc_stats) {
                if (saw_busy) atomicAdd(d_hc_stats + 7, 1u);
                else if (same_key_ready >= 4) atomicAdd(d_hc_stats + 2, 1u);
            }
        } else if (d_hc_stats) {
            atomicAdd(d_hc_stats + 5, 1u);
        }

            uint64_t t_clk0 = d_hc_stats ? clock64() : 0ULL;
        scr.pos = 0;
        PpDepLog* dlog = nullptr;
        if (claim_fill) {
            uint32_t lcap = 0;
            char* lptr = scr.alloc((uint32_t)((sizeof(PpDepLog) + 7u) & ~7u), lcap);
            if (lcap >= sizeof(PpDepLog)) {
                dlog = (PpDepLog*)lptr;
                dlog->reset();
            } else {
                st_release_u32(hc.state + fill_slot, 3u);
                claim_fill = false;
            }
        }
        const char* in_ptr = vfs.d_data + c.src_off;
        uint32_t    in_len = c.src_len;
        if (c.flags & CHK_HAS_CONT) {
            uint32_t tot = c.src_len + 1u;
            uint32_t k = cid + 1u;
            while ((d_chunks[k].flags & CHK_CONT_PREV) && d_chunks[k].tu_id == c.tu_id) {
                tot += d_chunks[k].src_len + 1u;
                k++;
            }
            uint32_t jcap = 0;
            char* jbuf = scr.alloc(tot + 16u, jcap);
            if (jbuf && jcap >= tot) {
                uint32_t wp = 0;
                const char* s0 = vfs.d_data + c.src_off;
                for (uint32_t i = 0; i < c.src_len; i++) jbuf[wp++] = s0[i];
                jbuf[wp++] = '\n';
                for (uint32_t ci = cid + 1u; ci < k; ci++) {
                    const char* sk = vfs.d_data + d_chunks[ci].src_off;
                    uint32_t lk = d_chunks[ci].src_len;
                    for (uint32_t i = 0; i < lk; i++) jbuf[wp++] = sk[i];
                    jbuf[wp++] = '\n';
                }
                in_ptr = jbuf;
                in_len = wp;
            } else in_len = UINT32_MAX; // no room: too big
        }
        if (my_cc) { my_cc->seq++; my_cc->text_pos = 0u; }
        uint64_t soff = 0;
        PpOutBuf out{w_out, worker_out_cap - 1u, 0, false};
        PpExpCtx ectx{&st, &sh, &vfs, bloom, &scr, dlog, hc.global_bloom, c.file_id, c.epoch};
        ectx.ccache       = my_cc;
        ectx.cc_text      = my_cc_text;
        ectx.root_out_buf = w_out;
        ectx.inc_level    = (c.flags >> CHK_LEVEL_SHIFT) & 0xFFu;
        ectx.tu           = c.tu_id;
        ectx.counter_base = eo.d_ctr_base ? eo.d_ctr_base[m_idx] : 0u;
        ectx.counter_marks = !eo.d_ctr_base && sh.digit_names;
        ectx.stk_max      = PP_ITER_MAX_STK;
        ectx.max_work     = PP_GPU_WORK;
        // A piece that is larger than the room for its text most likely has no end in sight, and reading it to find out takes long.
        if (in_len > worker_out_cap) ectx.too_big = true;
        else pp_expand_iter(ectx, c.line_start, in_ptr, in_len, out, s_stk);
        out.putc('\n');
        if (out.overflow) ectx.too_big = true;
        if (!ectx.too_big && !ectx.err) {
            const uint32_t exact = out.len;
            soff = (uint64_t)atomicAdd((unsigned long long*)d_stage_bump, (unsigned long long)(ST_NOTE + ((exact + 15u) & ~15u))) + ST_NOTE;
            if (soff + exact <= stage_cap) {
                char* dst = d_stage_buf + soff;
                ((StNote*)(dst - ST_NOTE))->key = 0u;
                uint32_t n16 = exact >> 4;
                const uint4* s16 = (const uint4*)w_out;
                uint4*       d16 = (uint4*)dst;
                for (uint32_t k = 0; k < n16; k++) d16[k] = s16[k];
                for (uint32_t k = n16 << 4; k < exact; k++) dst[k] = w_out[k];
            } else {
                out.len = 0; // the host makes more room and starts again
            }
        }

        const bool failed = ectx.too_big || ectx.err;
        if (failed) {
            out.len = 0;
            if (!ectx.err) {
                eo.d_big[atomicAdd(eo.d_num_big, 1u)] = {cid, claim_fill ? fill_slot : UINT32_MAX, ectx.counter_base, eo.d_ctr_base ? 1u : 0u};
                claim_fill = false;
            } else {
                atomicMin(eo.d_err + c.tu_id, ((unsigned long long)cid << 32) | ((unsigned long long)ectx.err << 26) | (ectx.err_line & 0x3FFFFFFu));
                soff = ectx.err_def; // this chunk has no text; the host shows the name of the macro
            }
        } else {
            if (ectx.saw_pragma && soff + out.len <= stage_cap) {
                ectx.err = PPE_NONE;
                pp_rewrite_pragmas_ni(ectx, c.line_start, d_stage_buf + soff, out.len);
                if (ectx.err) atomicMin(eo.d_err + c.tu_id, ((unsigned long long)cid << 32) | ((unsigned long long)ectx.err << 26) | (ectx.err_line & 0x3FFFFFFu));
            }
            if (ectx.counter_used && !eo.d_ctr_base) {
                const bool marks = pp_counters_ok(ectx);
                if (!marks && dlog) dlog->overflow = true;
                eo.add_counters(cid, ectx.counter_used, marks);
            }
        }

        if (claim_fill) {
            bool ok = (!failed && dlog && !dlog->overflow && out.len > 0 && out.len <= 1048576u);
            if (ok) {
                uint32_t h_off = atomicAdd(hc.buf_bump, ST_NOTE + ((out.len + 15u) & ~15u)) + ST_NOTE;
                uint32_t d_off = (dlog->cnt > 0) ? atomicAdd(hc.deps_bump, dlog->cnt) : 0u;
                if (h_off + out.len <= hc.buf_cap && d_off + dlog->cnt <= hc.deps_cap) {
                    const char* text = d_stage_buf + soff;
                    char* dp = hc.buf + h_off;
                    ((StNote*)(dp - ST_NOTE))->key = 0u;
                    uint32_t n4 = out.len >> 2;
                    const uint32_t* s4 = (const uint32_t*)text;
                    uint32_t*       d4 = (uint32_t*)dp;
                    for (uint32_t k = 0; k < n4; k++) d4[k] = s4[k];
                    for (uint32_t k = n4 << 2; k < out.len; k++) dp[k] = text[k];
                    for (uint32_t k = 0; k < dlog->cnt; k++) {
                        hc.deps[d_off + k] = {dlog->hash[k], dlog->def_id[k], 0u};
                    }
                    hc.meta[fill_slot] = {h_off, out.len, c.src_off, c.src_len, c.line_start, d_off, (uint16_t)dlog->cnt, (uint16_t)ectx.counter_used};
                    __threadfence();
                    st_release_u32(hc.state + fill_slot, 2u);
                    if (d_hc_stats) atomicAdd(d_hc_stats + 1, 1u);
                } else {
                    st_release_u32(hc.state + fill_slot, 3u);
                }
            } else {
                st_release_u32(hc.state + fill_slot, 3u);
                if (d_hc_stats && dlog && dlog->overflow) atomicAdd(d_hc_stats + 3, 1u);
            }
        }

        d_chunk_out_len[cid]   = out.len;
        d_chunk_stage_off[cid] = soff;
        if (d_hc_stats) {
            uint32_t dt_kclk = (uint32_t)((clock64() - t_clk0) >> 10);
            uint32_t old_mx = atomicMax(d_hc_stats + 8, dt_kclk);
            if (dt_kclk > old_mx) {
                d_hc_stats[9]  = (uint32_t)c.file_id;
                d_hc_stats[10] = c.src_len;
                d_hc_stats[11] = out.len;
                d_hc_stats[12] = c.line_start;
            }
        }
    }
}

// Fast 2-pass GPU TU-grouper: places ALL super-heavy chunks at [0..n_h) (TU-sorted, t=0.00ms LPT!)
// and ALL remaining chunks at [n_h..tot) strictly TU-sorted so only ~10 TUs are active in 6MB L2 at once!
__global__ void k_pp_count_tu_misses(
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_cids_h, uint32_t n_h,
    const uint32_t* __restrict__ d_cids_u, uint32_t n_u,
    const uint32_t* __restrict__ d_cids_e, uint32_t n_e,
    uint32_t* __restrict__ d_tu_hcnt,
    uint32_t* __restrict__ d_tu_ucnt)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tot = n_h + n_u + n_e;
    if (idx >= tot) return;
    bool is_h = (idx < n_h);
    uint32_t cid = is_h ? d_cids_h[idx]
                        : ((idx < n_h + n_u) ? d_cids_u[idx - n_h] : d_cids_e[idx - n_h - n_u]);
    uint32_t tu = d_chunks[cid].tu_id;
    if (is_h) atomicAdd(d_tu_hcnt + tu, 1u);
    else      atomicAdd(d_tu_ucnt + tu, 1u);
}

__global__ void k_pp_scatter_tu_misses(
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_cids_h, uint32_t n_h,
    const uint32_t* __restrict__ d_cids_u, uint32_t n_u,
    const uint32_t* __restrict__ d_cids_e, uint32_t n_e,
    const uint32_t* __restrict__ d_tu_hoff,
    const uint32_t* __restrict__ d_tu_uoff,
    uint32_t* __restrict__ d_tu_hpos,
    uint32_t* __restrict__ d_tu_upos,
    uint32_t* __restrict__ d_sorted_cids)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tot = n_h + n_u + n_e;
    if (idx >= tot) return;
    bool is_h = (idx < n_h);
    uint32_t cid = is_h ? d_cids_h[idx]
                        : ((idx < n_h + n_u) ? d_cids_u[idx - n_h] : d_cids_e[idx - n_h - n_u]);
    uint32_t tu = d_chunks[cid].tu_id;
    uint32_t dst = is_h
        ? (d_tu_hoff[tu] + atomicAdd(d_tu_hpos + tu, 1u))
        : (n_h + d_tu_uoff[tu] + atomicAdd(d_tu_upos + tu, 1u));
    d_sorted_cids[dst] = cid;
}

// Warp-per-chunk coalesced gather into contiguous ts.d_src!
__global__ void k_pp_gather_chunks(
    const char* __restrict__ d_vfs_data,
    const char* __restrict__ d_tmpl_pp,
    const char* __restrict__ d_hcache_buf,
    const char* __restrict__ d_stage_buf,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_chunk_out_len,
    const uint32_t* __restrict__ d_chunk_out_off,
    const uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t total_chunks,
    const char* __restrict__ d_counted,
    char* __restrict__ d_pp_buf)
{
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane    = threadIdx.x & 31;
    uint32_t nwarps  = (gridDim.x * blockDim.x) >> 5;

    for (uint32_t cid = warp_id; cid < total_chunks; cid += nwarps) {
        uint32_t len = d_chunk_out_len[cid];
        uint32_t dst_off = d_chunk_out_off[cid];
        char* dst = d_pp_buf + dst_off;
        if (len == 0) continue;
        if (d_chunks[cid].flags & CHK_TU_END) {
            if (lane == 0) dst[0] = '\0';
            continue;
        }
        uint64_t stag = d_chunk_stage_off[cid];
        uint32_t hi   = (uint32_t)(stag >> 32);
        const char* src = nullptr;
        bool append_nl = false;
        uint32_t copy_len = len;
        if (hi == STAGE_TAG_TMPL) {
            src = d_tmpl_pp;
        } else if (hi == STAGE_TAG_VFS) {
            src = d_vfs_data + (uint32_t)(stag & 0xFFFFFFFFULL);
            copy_len = (len > 0) ? (len - 1) : 0;
            append_nl = true;
        } else if (hi == STAGE_TAG_HCACHE) {
            src = d_hcache_buf + (uint32_t)(stag & 0xFFFFFFFFULL);
        } else if (hi == STAGE_TAG_COUNTED) {
            src = d_counted + (uint32_t)(stag & 0xFFFFFFFFULL);
        } else {
            src = d_stage_buf + stag;
        }

        if (copy_len >= 64u) {
            uint32_t head = (uint32_t)((4u - ((uintptr_t)dst & 3u)) & 3u);
            if (lane < head) dst[lane] = src[lane];
            uint32_t rem = copy_len - head;
            char* d_al = dst + head;
            const char* s_al = src + head;
            uint32_t smis = (uint32_t)((uintptr_t)s_al & 3u);
            if (smis == 0u && rem >= 128u && ((((uintptr_t)d_al | (uintptr_t)s_al) & 15u) == 0u)) {
                uint32_t n16 = rem >> 4;
                const uint4* s16 = (const uint4*)s_al;
                uint4*       d16 = (uint4*)d_al;
                for (uint32_t i = lane; i < n16; i += 32) d16[i] = s16[i];
                for (uint32_t i = (n16 << 4) + lane; i < rem; i += 32) d_al[i] = s_al[i];
            } else if (smis == 0u) {
                uint32_t n4 = rem >> 2;
                const uint32_t* s4 = (const uint32_t*)s_al;
                uint32_t*       d4 = (uint32_t*)d_al;
                for (uint32_t i = lane; i < n4; i += 32) d4[i] = s4[i];
                for (uint32_t i = (n4 << 2) + lane; i < rem; i += 32) d_al[i] = s_al[i];
            } else {
                uint32_t n4 = rem >> 2;
                const uint32_t* sp = (const uint32_t*)((uintptr_t)s_al & ~uintptr_t(3u));
                uint32_t*       d4 = (uint32_t*)d_al;
                uint32_t sh = smis << 3;
                for (uint32_t i = lane; i < n4; i += 32) {
                    d4[i] = __funnelshift_r(__ldg(sp + i), __ldg(sp + i + 1u), sh);
                }
                for (uint32_t i = (n4 << 2) + lane; i < rem; i += 32) d_al[i] = s_al[i];
            }
        } else {
            for (uint32_t i = lane; i < copy_len; i += 32) dst[i] = src[i];
        }
        if (append_nl && lane == 0) dst[copy_len] = '\n';
    }
}

__global__ void k_pp_fill_tu_offsets(
    const uint32_t* __restrict__ d_tu_chunk_off,
    const uint32_t* __restrict__ d_tu_chunk_cnt,
    const uint32_t* __restrict__ d_chunk_out_off,
    uint32_t num_tus,
    TuDesc* __restrict__ d_tus)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    uint32_t c_start = d_tu_chunk_off[tu];
    uint32_t c_end   = c_start + d_tu_chunk_cnt[tu];
    uint32_t b_start = d_chunk_out_off[c_start];
    uint32_t b_end   = d_chunk_out_off[c_end];
    d_tus[tu].pp_off = b_start;
    d_tus[tu].pp_len = (b_end > b_start) ? (b_end - b_start) : 0;
}

// ============================================================
// Persistent VFS Pass-0 Cache + Wave Scratch Pool (Run Pass 0 ONCE!)
// ============================================================
struct PpDevBuf {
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
        }
        return (T*)ptr;
    }
    void release() { if (ptr) { gpu_free(ptr); ptr = nullptr; cap = 0; } }
};

// Two-stage miss deduplication + TRUE super-heavy-first LPT bucketing (top ~1% stragglers launch at t=0.00ms!)
__global__ void k_pp_dedup_misses(
    const char* __restrict__ d_vfs_data,
    const uint32_t* __restrict__ d_sheavy_bloom,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_miss_cids,
    uint32_t num_misses,
    uint32_t* __restrict__ d_dedup_ht, // [65536] initialized to 0
    uint32_t* __restrict__ d_heavy_cids,
    uint32_t* __restrict__ d_heavy_cnt,
    uint32_t* __restrict__ d_uniq_cids,
    uint32_t* __restrict__ d_uniq_cnt,
    uint32_t* __restrict__ d_dup_cids,
    uint32_t* __restrict__ d_dup_cnt)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_misses) return;
    uint32_t cid = d_miss_cids[idx];
    PpChunk c = d_chunks[cid];
    if (c.flags & CHK_CACHEABLE) {
        uint32_t slot = hc_bucket_of(c.src_off, c.src_len, 65535u);
        uint32_t key = (c.src_off ^ (c.src_len * 2654435761u)) | 1u;
        uint32_t prev = atomicCAS(d_dedup_ht + slot, 0u, key);
        if (prev == key) {
            d_dup_cids[atomicAdd(d_dup_cnt, 1u)] = cid;
            return;
        }
    }
    bool is_super_heavy = false;
    if ((c.flags & CHK_HEAVY) && d_sheavy_bloom && d_vfs_data && c.src_len <= 1024u) {
        const char* s = d_vfs_data + c.src_off;
        uint32_t n = c.src_len;
        uint32_t p = 0;
        while (p < n) {
            unsigned char ch = (unsigned char)s[p];
            if (is_ident_start_ch(ch)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= ch; h *= 1099511628211ULL;
                p++;
                while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                    h ^= (unsigned char)s[p++]; h *= 1099511628211ULL;
                }
                if (bloom_test_ldg(d_sheavy_bloom, PP_HBLOOM_MASK, h)) {
                    is_super_heavy = true;
                    break;
                }
                continue;
            }
            p++;
        }
    } else if (c.flags & CHK_HEAVY) {
        is_super_heavy = (c.src_len > 1024u);
    }
    if (is_super_heavy) {
        d_heavy_cids[atomicAdd(d_heavy_cnt, 1u)] = cid;
    } else {
        d_uniq_cids[atomicAdd(d_uniq_cnt, 1u)] = cid;
    }
}

__global__ void k_pp_recheck_dups(
    PpVfsShared sh,
    PpHdrCacheDev hc,
    const PpTuState* __restrict__ d_states,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_dup_cids,
    uint32_t num_dups,
    uint32_t* __restrict__ d_chunk_out_len,
    uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t* __restrict__ d_rem_cids,
    uint32_t* __restrict__ d_rem_cnt,
    uint32_t* __restrict__ d_hc_stats,
    PpExpandOut eo)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_dups) return;
    uint32_t cid = d_dup_cids[idx];
    PpChunk c = d_chunks[cid];
    const PpTuState& st = d_states[c.tu_id];
    uint32_t b0 = hc_bucket_of(c.src_off, c.src_len, hc.bucket_mask);
    for (uint32_t p = 0; p < 4u; p++) {
        uint32_t base = ((b0 + p) & hc.bucket_mask) * 2u;
        for (uint32_t w = 0; w < 2u; w++) {
            uint32_t slot = base + w;
            uint32_t stv = ld_acquire_u32(hc.state + slot);
            if (stv == 2u) {
                HdrCacheMeta m = hc.meta[slot];
                if (m.src_off == c.src_off && m.src_len == c.src_len && m.line_start == c.line_start) {
                    if (pp_validate_hdr_cache(st, sh, st.bloom, c, m, hc.deps)) {
                        eo.add_counters(cid, m.counters, true);
                        d_chunk_out_len[cid]   = m.out_len;
                        d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_HCACHE << 32) | (uint64_t)m.out_off;
                        if (d_hc_stats) atomicAdd(d_hc_stats + 0, 1u);
                        return;
                    }
                }
            } else if (stv == 0u) {
                p = 4u; break;
            }
        }
    }
    d_rem_cids[atomicAdd(d_rem_cnt, 1u)] = cid;
}

#include "pp_host_expand.hpp"

#include "gpu_shared_text.hpp"

// What the first pass over the files of a batch leaves to the second: the macros of each file, and the pieces of text it consists of
struct PpPass1 {
    PpDevBuf hash, macros, bloom, once, seen, states, raw_chunks, tu_ccnt, counters, notes, note_cnt, prof;
    PpVfsShared sh{};
    std::vector<PpNote> found;
    uint32_t max_chunks = 0;
    double   pass0_ms = 0.0, ms = 0.0;
    void release() { for (PpDevBuf* b : {&hash, &macros, &bloom, &once, &seen, &states, &raw_chunks, &tu_ccnt, &counters, &notes, &note_cnt, &prof}) b->release(); }
};

struct GpuPpCache {
    StBufs shared[3]; // see gpu_frontend_use_slot()
    int    slot = 0, pass1_slot = 0;
    // Two batches can be in the front end, one in each pass. What the first pass alone uses, and the caches of what headers do, are
    // only touched by who has this lock.
    PpPass1    pass1[2];
    std::mutex pass1_lock;
    const char* cached_vfs_data = nullptr;
    uint32_t    cached_num_files = 0;
    uint32_t    cached_predefs_len = 0;

    // Pass 0 VFS-wide artifacts (built ONCE per process!)
    uint32_t total_dirs = 0;
    uint32_t num_vfs_gaps = 0;
    uint32_t num_vmd_defs = 0;
    uint32_t tmpl_hash_cap = 0;
    uint32_t tmpl_once_words = 0;
    uint32_t tmpl_pp_len = 0;
    PpDevBuf dirs, fdir_s, fdir_e, fbase_nl, file_pure_guard, chunk_st, chunk_nl;
    PpDevBuf gap_sub_cnt, gap_sub_off, vfs_subchunks;
    PpDevBuf gtile_cnt, gtile_off, gtile_desc, gtile_scan, gtile_pbal, ggap_meta, gtile_ccnt, gtile_coff, gtile_cuts, gflat_cuts;
    PpDevBuf vmd_defs, vmd_params, vmd_text, vmd_nr_segs, global_bloom, undef_bloom, mut_bloom, heavy_bloom, heavy_bloom2, sheavy_bloom, predef_ids, if_bc;
    PpDevBuf tmpl_hash, tmpl_macros, tmpl_bloom, tmpl_once, tmpl_state, tmpl_pp_buf;
    // Persistent ftlc-style Pass-1 per-header macro-batch replay cache
    PpDevBuf p1_hdr_state, p1_hdr_meta, p1_hdr_acts, p1_hdr_deps, p1_hdr_bumps;
    uint32_t p1_hdr_acts_cap = 0;
    uint32_t p1_hdr_deps_cap = 0;
    // Persistent dep-verified per-directive #if fallback cache
    PpDevBuf if_fb_state, if_fb_meta, if_fb_deps, if_fb_bump;
    uint32_t if_fb_deps_cap = 0;
    PpDevBuf fb_tus;
    // Persistent cross-wave content-keyed 2-way header expansion cache
    PpDevBuf hcache_state, hcache_meta, hcache_deps, hcache_buf, hcache_bumps;
    uint32_t hcache_buckets  = 0;
    uint32_t hcache_deps_cap = 0;
    uint32_t hcache_buf_cap  = 0;

    // Reusable per-wave buffers (0 per-wave hipMalloc/hipFree!)
    PpDevBuf skel_scr, tmpl_chunks, tu_coff, raw_flat_chunks, split_cnt, split_off, giant_rids, tu_ccnt_final, tu_coff_final, flat_chunks;
    PpDevBuf tiles, miss_cids, dedup_ht, heavy_cids, uniq_cids, dup_cids, rem_cids, cout_len, cout_off, stage_off, stage_buf, exp_scr, worker_out, exp_ccache, exp_cc_text;
    PpDevBuf tu_mcnt, tu_hcnt, tu_moff, tu_hoff, tu_hpos, tu_upos, sorted_cids;
    PpDevBuf prim_tmp, counters;
    hipEvent_t e0 = nullptr, e1 = nullptr;

    // Sizes that are raised when they turn out too small, and kept.
    uint32_t def_scale = 1;           // of the macro pool
    // Per-file table sizes, raised when a file needs more and kept for the next batches.
    uint32_t macro_cap = 0;
    uint32_t chunk_cap = 0;
    uint32_t skel_scr_sz = 262144u;   // scratch of one k_pp_skeleton worker
    uint32_t notes_cap = 256u;
    uint64_t stage_min = 0;
    // Diagnostics
    uint8_t chars = CHARS_SIGNED; // in #if
    bool batch_unsigned_char = false, assembler = false, short_wchar = false;
    PpDevBuf file_err, notes, note_cnt, text_before, tmpl_seen, exp_err, exp_cnt, big_list, big_jobs, big_done, ctr_list, ctr_exact, ctr_used, ctr_before, ctr_cids, ctr_base, ctr_len, ctr_off, ctr_tu, counted, digit_names;
    PpMirror mirror;                       // for the CPU, of what stays the same until the next Pass 0
    std::vector<PpHostWorker> host_workers;
    bool     has_mark_byte = false;        // a file has PP_CTR_MARK in it
    std::vector<PpNote> tmpl_notes;   // of the -include files
    uint32_t tmpl_counter = 0;        // __COUNTER__ after the -include files, and after each shared header
    struct Report {
        std::vector<PpNote>             notes;    // errors and notes of the directives
        std::vector<unsigned long long> exp_err;  // see PpExpandOut::d_err
        std::vector<uint2>              lex_err;  // offset in the text, PpErr
        uint32_t                        num_tus = 0, total_chunks = 0;
        const char*                     d_text = nullptr;
        SharedText                      shared;
    } report;

    void init_events() {
        if (!e0) {
            HIP_CHECK(hipEventCreate(&e0));
        }
        if (!e1) HIP_CHECK(hipEventCreate(&e1));
    }

    void release_all() {
        cached_vfs_data = nullptr;
        dirs.release(); fdir_s.release(); fdir_e.release(); fbase_nl.release(); file_pure_guard.release();
        chunk_st.release(); chunk_nl.release();
        gap_sub_cnt.release(); gap_sub_off.release(); vfs_subchunks.release();
        gtile_cnt.release(); gtile_off.release(); gtile_desc.release(); gtile_scan.release();
        gtile_pbal.release(); ggap_meta.release(); gtile_ccnt.release(); gtile_coff.release();
        gtile_cuts.release(); gflat_cuts.release();
        vmd_defs.release(); vmd_params.release(); vmd_text.release(); vmd_nr_segs.release();
        global_bloom.release(); undef_bloom.release(); mut_bloom.release(); heavy_bloom.release(); heavy_bloom2.release(); sheavy_bloom.release(); predef_ids.release(); if_bc.release();
        tmpl_hash.release(); tmpl_macros.release(); tmpl_bloom.release();
        tmpl_once.release(); tmpl_state.release(); tmpl_pp_buf.release();
        p1_hdr_state.release(); p1_hdr_meta.release(); p1_hdr_acts.release(); p1_hdr_deps.release(); p1_hdr_bumps.release();
        for (StBufs& b : shared) b.release();
        if_fb_state.release(); if_fb_meta.release(); if_fb_deps.release(); if_fb_bump.release(); fb_tus.release();
        hcache_state.release(); hcache_meta.release(); hcache_deps.release();
        hcache_buf.release(); hcache_bumps.release();
        for (PpPass1& p : pass1) p.release();
        skel_scr.release(); tmpl_chunks.release(); tu_coff.release();
        raw_flat_chunks.release(); split_cnt.release(); split_off.release(); giant_rids.release();
        tu_ccnt_final.release(); tu_coff_final.release(); flat_chunks.release();
        tiles.release(); miss_cids.release(); dedup_ht.release(); heavy_cids.release(); uniq_cids.release(); dup_cids.release(); rem_cids.release(); cout_len.release(); cout_off.release(); stage_off.release(); stage_buf.release(); exp_scr.release(); worker_out.release(); exp_ccache.release(); exp_cc_text.release();
        tu_mcnt.release(); tu_hcnt.release(); tu_moff.release(); tu_hoff.release(); tu_hpos.release(); tu_upos.release(); sorted_cids.release();
        prim_tmp.release(); counters.release();
        file_err.release(); notes.release(); note_cnt.release(); tmpl_seen.release();
        text_before.release(); exp_err.release(); exp_cnt.release(); big_list.release(); big_jobs.release(); big_done.release(); ctr_list.release(); ctr_exact.release(); ctr_used.release();
        ctr_before.release(); ctr_cids.release(); ctr_base.release(); ctr_len.release(); ctr_off.release(); ctr_tu.release(); counted.release(); digit_names.release(); mirror.clear();
        if (e0) { hipEventDestroy(e0); e0 = nullptr; }
        if (e1) { hipEventDestroy(e1); e1 = nullptr; }
    }
};

static GpuPpCache g_pp_cache;

inline uint32_t pp_macros_per_tu(bool linux_hdrs) {
    return std::max(linux_hdrs ? 49152u : 16384u, g_pp_cache.macro_cap);
}

// Notes of a run over num_tus files, none so far.
inline PpNotes pp_start_notes(PpDevBuf& list, PpDevBuf& count, uint32_t num_tus) {
    GpuPpCache& C = g_pp_cache;
    PpNotes n{list.ensure<PpNote>(num_tus + C.notes_cap), count.ensure<uint32_t>(1), num_tus, num_tus + C.notes_cap};
    HIP_CHECK(hipMemset(n.list, 0, sizeof(PpNote) * num_tus));
    HIP_CHECK(hipMemset(n.count, 0, sizeof(uint32_t)));
    return n;
}

// Reads the notes back. Returns false if there was no room for all; there is now.
inline bool pp_read_notes(const PpNotes& n, std::vector<PpNote>& out) {
    uint32_t extra = 0;
    HIP_CHECK(hipMemcpy(&extra, n.count, sizeof(uint32_t), hipMemcpyDeviceToHost));
    if (extra > n.cap - n.num_tus) { g_pp_cache.notes_cap = extra * 2u; return false; }
    std::vector<PpNote> all(n.num_tus + extra);
    if (!all.empty()) HIP_CHECK(hipMemcpy(all.data(), n.list, sizeof(PpNote) * all.size(), hipMemcpyDeviceToHost));
    out.clear();
    for (const PpNote& x : all) if (x.code) out.push_back(x);
    return true;
}

// Everything k_pp_expand_misses works on in one run.
struct PpExpandRun {
    GpuVfs vfs; PpVfsShared sh; PpHdrCacheDev hc;
    const PpTuState* d_states; const PpChunk* d_chunks;
    uint32_t total_chunks, num_tus;
    char* d_stage_buf; uint64_t* d_stage_bump; uint64_t stage_cap;
    uint32_t* d_len; uint64_t* d_soff;
    PpExpandOut eo;
    uint32_t* d_next; // work counter of the extra passes
    uint32_t  num_big = 0;
    double    big_ms = 0;
};

inline void pp_start_expand(PpExpandRun& r) {
    GpuPpCache& C = g_pp_cache;
    r.eo.d_err       = C.exp_err.ensure<unsigned long long>(r.num_tus);
    r.eo.d_num_big   = C.exp_cnt.ensure<uint32_t>(8);
    r.eo.d_num_ctr   = r.eo.d_num_big + 1;
    r.eo.d_num_exact = r.eo.d_num_big + 2;
    r.d_next         = r.eo.d_num_big + 3;
    r.eo.d_big       = C.big_list.ensure<PpBig>(r.total_chunks + 1);
    r.eo.d_ctr       = C.ctr_list.ensure<uint32_t>(r.total_chunks + 1);
    r.eo.d_exact     = C.ctr_exact.ensure<uint32_t>(r.total_chunks + 1);
    r.eo.d_ctr_used  = C.ctr_used.ensure<uint32_t>(r.total_chunks + 1);
    r.eo.d_ctr_base  = nullptr;
    HIP_CHECK(hipMemset(r.eo.d_err, 0xFF, sizeof(unsigned long long) * r.num_tus));
    HIP_CHECK(hipMemset(r.eo.d_num_big, 0, sizeof(uint32_t) * 8));
    HIP_CHECK(hipMemset(r.eo.d_ctr_used, 0, sizeof(uint32_t) * (r.total_chunks + 1)));
}

// Expands the chunks that the GPU has left in the list of big ones, and puts the texts where it would have.
inline void pp_expand_big(PpExpandRun& r) {
    GpuPpCache& C = g_pp_cache;
    uint32_t n = 0;
    HIP_CHECK(hipMemcpy(&n, r.eo.d_num_big, sizeof(n), hipMemcpyDeviceToHost));
    if (!n) return;
    const auto t0 = std::chrono::high_resolution_clock::now();
    PpBigJob* d_jobs = C.big_jobs.ensure<PpBigJob>(n);
    k_pp_describe_big<<<(n + 63u) / 64u, 64>>>(r.eo.d_big, n, r.d_chunks, r.d_states, d_jobs);
    std::vector<PpBigJob> jobs(n);
    HIP_CHECK(hipMemcpy(jobs.data(), d_jobs, sizeof(PpBigJob) * n, hipMemcpyDeviceToHost));

    GpuVfs vfs = r.vfs;
    vfs.d_data = C.mirror.get(vfs.d_data);     vfs.d_paths = C.mirror.get(vfs.d_paths);     vfs.d_files = C.mirror.get(vfs.d_files);
    vfs.d_hash = C.mirror.get(vfs.d_hash);     vfs.d_keys = C.mirror.get(vfs.d_keys);       vfs.d_inc_off = C.mirror.get(vfs.d_inc_off);
    vfs.d_inc_len = C.mirror.get(vfs.d_inc_len);
    PpVfsShared sh = r.sh;
    sh.defs = C.mirror.get(sh.defs);           sh.params = C.mirror.get(sh.params);         sh.text = C.mirror.get(sh.text);
    sh.nr_segs = C.mirror.get(sh.nr_segs);     sh.digit_names = C.mirror.get(sh.digit_names);
    const uint32_t* gbloom = C.mirror.get(r.hc.global_bloom);

    // The macros of the files these chunks are in.
    std::map<uint32_t, PpTuState> states;
    std::vector<std::unique_ptr<char[]>> state_data;
    for (const PpBigJob& j : jobs) states.emplace(j.chunk.tu_id, j.st);
    for (auto& e : states) {
        PpTuState& st = e.second;
        const size_t nh = sizeof(uint16_t) * st.hash_cap, nm = sizeof(PpMacroVer) * st.num_macros, nb = sizeof(uint32_t) * PP_BLOOM_WORDS;
        state_data.emplace_back(new char[nm + nb + nh + 64u]);
        char* p = (char*)(((uintptr_t)state_data.back().get() + 15u) & ~(uintptr_t)15u);
        if (nm) HIP_CHECK(hipMemcpy(p, st.macros, nm, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(p + nm, st.bloom, nb, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(p + nm + nb, st.hash_head, nh, hipMemcpyDeviceToHost));
        st.macros = (PpMacroVer*)p; st.bloom = (uint32_t*)(p + nm); st.hash_head = (uint16_t*)(p + nm + nb);
    }
    std::vector<std::vector<PpChunk>> more(n);
    for (uint32_t i = 0; i < n; i++) {
        jobs[i].st = states[jobs[i].chunk.tu_id];
        if (!jobs[i].more) continue;
        more[i].resize(jobs[i].more);
        HIP_CHECK(hipMemcpy(more[i].data(), r.d_chunks + jobs[i].big.cid + 1u, sizeof(PpChunk) * jobs[i].more, hipMemcpyDeviceToHost));
    }

    // The same text of a header in several files is expanded once if the macros it uses are the same.
    std::map<std::pair<uint64_t, uint64_t>, std::vector<uint32_t>> by_text;
    for (uint32_t i = 0; i < n; i++) {
        const PpChunk& c = jobs[i].chunk;
        const bool shared = (c.flags & CHK_CACHEABLE) && !jobs[i].big.exact;
        by_text[{(uint64_t)c.src_off << 32 | c.src_len, shared ? (uint64_t)c.line_start << 1 : (uint64_t)i << 1 | 1u}].push_back(i);
    }
    std::vector<const std::vector<uint32_t>*> groups;
    for (const auto& g : by_text) groups.push_back(&g.second);
    std::sort(groups.begin(), groups.end(), [&](const std::vector<uint32_t>* a, const std::vector<uint32_t>* b) { return jobs[(*a)[0]].chunk.src_len > jobs[(*b)[0]].chunk.src_len; });
    std::vector<PpHostText> texts(n);
    std::vector<uint32_t> text_of(n);
    const unsigned threads = std::min<unsigned>({std::max(1u, std::thread::hardware_concurrency()), 16u, (unsigned)groups.size()});
    if (C.host_workers.size() < threads) C.host_workers.resize(threads);
    std::atomic<uint32_t> next{0};
    auto work = [&](unsigned t) {
        std::string joined;
        for (uint32_t g; (g = next++) < groups.size();) {
            std::vector<uint32_t> done;
            for (uint32_t i : *groups[g]) {
                uint32_t same = UINT32_MAX;
                for (uint32_t k : done) if (texts[k].cacheable && pp_host_same_deps(jobs[i], sh, texts[k].deps)) { same = k; break; }
                text_of[i] = same != UINT32_MAX ? same : i;
                if (same != UINT32_MAX) continue;
                const PpChunk& c = jobs[i].chunk;
                const char* in = vfs.d_data + c.src_off;
                uint32_t len = c.src_len;
                if (!more[i].empty()) {
                    joined.assign(in, len);
                    joined += '\n';
                    for (const PpChunk& m : more[i]) { joined.append(vfs.d_data + m.src_off, m.src_len); joined += '\n'; }
                    len = (uint32_t)joined.size();
                    joined.append(16, '\0');
                    in = joined.data();
                }
                pp_host_expand(C.host_workers[t], vfs, sh, gbloom, jobs[i], in, len, texts[i]);
                done.push_back(i);
            }
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; t++) pool.emplace_back(work, t);
    work(0);
    for (std::thread& t : pool) t.join();

    // Each text goes to the header cache once if a place there waits for it and it fits, else to the stage buffer.
    uint32_t bumps[2] = {}, bumps0[2];
    uint64_t stage0 = 0, stage = 0;
    if (r.hc.state) HIP_CHECK(hipMemcpy(bumps, r.hc.buf_bump, sizeof(bumps), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(&stage0, r.d_stage_bump, sizeof(stage0), hipMemcpyDeviceToHost));
    bumps0[0] = bumps[0]; bumps0[1] = bumps[1]; stage = stage0;
    std::vector<PpBigDone> done(n);
    std::vector<uint64_t> place(n, ~0ULL);
    std::vector<HdrCacheMeta> metas(n);
    std::vector<uint32_t> to_cache, to_stage;
    for (uint32_t i = 0; i < n; i++) { // which of the jobs with the same text has a place in the cache
        PpHostText& t = texts[text_of[i]];
        const uint32_t k = text_of[i];
        if (place[k] != ~0ULL || t.err || !t.cacheable || jobs[i].big.slot == UINT32_MAX || !r.hc.state) continue;
        const uint64_t e = (uint64_t)bumps[0] + ST_NOTE + ((t.len + 15u) & ~15u), d = (uint64_t)bumps[1] + t.deps.size();
        if (e > r.hc.buf_cap || d > r.hc.deps_cap) continue;
        const PpChunk& c = jobs[i].chunk;
        place[k] = (uint64_t)STAGE_TAG_HCACHE << 32 | (bumps[0] + ST_NOTE);
        metas[k] = {bumps[0] + ST_NOTE, t.len, c.src_off, c.src_len, c.line_start, bumps[1], (uint16_t)t.deps.size(), (uint16_t)t.counters};
        bumps[0] = (uint32_t)e; bumps[1] = (uint32_t)d;
        to_cache.push_back(k);
    }
    for (uint32_t i = 0; i < n; i++) {
        PpHostText& t = texts[i];
        if (text_of[i] != i || t.err || place[i] != ~0ULL) continue;
        place[i] = stage + ST_NOTE;
        stage += ST_NOTE + ((t.len + 15u) & ~15ull);
        to_stage.push_back(i);
    }
    std::vector<bool> stored(n, false);
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t k = text_of[i];
        const PpHostText& t = texts[k];
        PpBigDone& d = done[i];
        d = {jobs[i].big.cid, t.err ? 0u : t.len, jobs[i].big.slot, jobs[i].big.exact ? 0u : t.counters, t.err ? t.err_def : place[k], jobs[i].chunk.tu_id, t.marks, ~0ULL, {}};
        if (t.err) { d.err = (unsigned long long)d.cid << 32 | (unsigned long long)t.err << 26 | (t.err_line & 0x3FFFFFFu); d.counters = 0u; }
        else if (d.slot != UINT32_MAX && metas[k].out_len && !stored[k]) { d.meta = metas[k]; stored[k] = true; }
    }
    auto upload = [&](const std::vector<uint32_t>& list, uint64_t from, uint64_t to, char* d_to) {
        if (to <= from) return;
        std::unique_ptr<char[]> all(new char[to - from]);
        for (uint32_t k : list) {
            char* const to = all.get() + ((place[k] & (place[k] >> 63 ? 0xFFFFFFFFULL : ~0ULL)) - from);
            memcpy(to, texts[k].text.get(), texts[k].len);
            const StNote note{st_note_key(texts[k].len), texts[k].info};
            memcpy(to - ST_NOTE, &note, sizeof(note));
        }
        HIP_CHECK(hipMemcpy(d_to + from, all.get(), to - from, hipMemcpyHostToDevice));
    };
    if (r.hc.state) {
        upload(to_cache, bumps0[0], bumps[0], r.hc.buf);
        std::vector<HdrCacheDep> deps;
        for (uint32_t k : to_cache) deps.insert(deps.end(), texts[k].deps.begin(), texts[k].deps.end());
        if (!deps.empty()) HIP_CHECK(hipMemcpy(r.hc.deps + bumps0[1], deps.data(), sizeof(HdrCacheDep) * deps.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(r.hc.buf_bump, bumps, sizeof(bumps), hipMemcpyHostToDevice));
    }
    if (stage <= r.stage_cap) upload(to_stage, stage0, stage, r.d_stage_buf); // else pp_finish_expand() makes more room
    HIP_CHECK(hipMemcpy(r.d_stage_bump, &stage, sizeof(stage), hipMemcpyHostToDevice));
    PpBigDone* d_done = C.big_done.ensure<PpBigDone>(n);
    HIP_CHECK(hipMemcpy(d_done, done.data(), sizeof(PpBigDone) * n, hipMemcpyHostToDevice));
    k_pp_store_big<<<(n + 63u) / 64u, 64>>>(d_done, n, r.hc, r.eo, r.d_len, r.d_soff);
    HIP_CHECK(hipMemset(r.eo.d_num_big, 0, sizeof(uint32_t)));
    r.num_big += n;
    r.big_ms  += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
}

// Runs what the first pass left: big chunks, and __COUNTER__, whose numbers depend on the chunks before.
// tu_base[t] is the first number of file t, and is moved past those it uses.
// Returns false if the text did not fit; there is more room now.
inline bool pp_finish_expand(PpExpandRun& r, const std::vector<uint32_t>& tu_off, std::vector<uint32_t>& tu_base,
                             std::vector<unsigned long long>& err) {
    GpuPpCache& C = g_pp_cache;
    pp_expand_big(r);
    uint32_t cnt[2] = {};
    HIP_CHECK(hipMemcpy(cnt, r.eo.d_num_ctr, sizeof(cnt), hipMemcpyDeviceToHost));
    if (cnt[0] + cnt[1]) {
        uint32_t* d_before = C.ctr_before.ensure<uint32_t>(r.total_chunks + 1);
        size_t tb = 0;
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tb, r.eo.d_ctr_used, d_before, r.total_chunks + 1));
        void* d_tmp = C.prim_tmp.ensure<uint8_t>(tb + 16);
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_tmp, tb, r.eo.d_ctr_used, d_before, r.total_chunks + 1));
        uint32_t* d_tu = C.ctr_tu.ensure<uint32_t>(r.num_tus * 4u + 2u);
        HIP_CHECK(hipMemcpy(d_tu, tu_off.data(), sizeof(uint32_t) * (r.num_tus + 1), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(d_tu + r.num_tus + 1, tu_base.data(), sizeof(uint32_t) * r.num_tus, hipMemcpyHostToDevice));
        PpCounterRun run{r.eo.d_ctr, cnt[0], d_before, d_tu, d_tu + r.num_tus + 1, r.d_chunks, r.hc.buf, r.d_stage_buf, r.d_len, r.d_soff};
        if (cnt[0]) {
            uint32_t* d_new_len = C.ctr_len.ensure<uint32_t>(cnt[0]);
            uint64_t* d_new_off = C.ctr_off.ensure<uint64_t>(cnt[0] + 1);
            uint64_t* d_bump    = d_new_off + cnt[0];
            HIP_CHECK(hipMemset(d_bump, 0, sizeof(uint64_t)));
            const uint32_t blocks = std::min((cnt[0] + 1u) / 2u, (uint32_t)gpu_dev_info().sm_count * 8u);
            k_pp_measure_counters<<<blocks, 64>>>(run, d_new_len, d_new_off, d_bump);
            uint64_t bytes = 0;
            HIP_CHECK(hipMemcpy(&bytes, d_bump, sizeof(bytes), hipMemcpyDeviceToHost));
            if (bytes >= (4ULL << 30)) { fprintf(stderr, "hip-cc: error: the preprocessed text is too large\n"); exit(1); }
            char* d_text = C.counted.ensure<char>(bytes + bytes / 8u);
            k_pp_write_counters<<<blocks, 64>>>(run, d_new_len, d_new_off, d_text);
        }
        if (cnt[1]) {
            std::vector<uint32_t> cids(cnt[1]), bases(cnt[1]), tus(cnt[1]), before(r.total_chunks + 1);
            HIP_CHECK(hipMemcpy(cids.data(), r.eo.d_exact, sizeof(uint32_t) * cnt[1], hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(before.data(), d_before, sizeof(uint32_t) * (r.total_chunks + 1), hipMemcpyDeviceToHost));
            for (uint32_t k = 0; k < cnt[1]; k++) {
                const uint32_t t = (uint32_t)(std::upper_bound(tu_off.begin(), tu_off.end(), cids[k]) - tu_off.begin()) - 1u;
                bases[k] = tu_base[t] + before[cids[k]] - before[tu_off[t]];
            }
            const uint32_t n = cnt[1], workers = std::min(n, 256u), scratch = 524288u;
            uint32_t* d_cids = C.ctr_cids.ensure<uint32_t>(n);
            uint32_t* d_base = C.ctr_base.ensure<uint32_t>(n);
            HIP_CHECK(hipMemcpy(d_cids, cids.data(), sizeof(uint32_t) * n, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(d_base, bases.data(), sizeof(uint32_t) * n, hipMemcpyHostToDevice));
            HIP_CHECK(hipMemset(r.d_next, 0, sizeof(uint32_t)));
            r.eo.d_ctr_base = d_base;
            k_pp_expand_misses<<<workers, 1>>>(
                r.vfs, r.sh, r.hc, r.d_states, r.d_chunks, d_cids, n, r.d_next,
                C.exp_scr.ensure<char>((size_t)workers * scratch), scratch, C.worker_out.ensure<char>((size_t)workers * PP_WORKER_OUT), PP_WORKER_OUT,
                r.d_stage_buf, r.d_stage_bump, r.stage_cap, r.d_len, r.d_soff, nullptr, r.eo);
            pp_expand_big(r);
        }
        // The last chunk of a file has the numbers of all before it, and none of its own.
        uint32_t* d_last = d_tu + r.num_tus * 2u + 1u;
        k_pp_counters_of_tus<<<(r.num_tus + 63u) / 64u, 64>>>(d_before, d_tu, r.num_tus, d_last);
        std::vector<uint32_t> used(r.num_tus);
        HIP_CHECK(hipMemcpy(used.data(), d_last, sizeof(uint32_t) * r.num_tus, hipMemcpyDeviceToHost));
        for (uint32_t t = 0; t < r.num_tus; t++) tu_base[t] += used[t];
    }
    if (getenv("HIP_CC_TRACE")) fprintf(stderr, "[TRACE] preprocessor: the CPU expanded %u big pieces in %.2f ms; %u pieces with marks for __COUNTER__, %u expanded again\n", r.num_big, r.big_ms, cnt[0], cnt[1]);
    uint64_t used = 0;
    HIP_CHECK(hipMemcpy(&used, r.d_stage_bump, sizeof(used), hipMemcpyDeviceToHost));
    if (getenv("HIP_CC_TRACE")) fprintf(stderr, "[TRACE] room: preprocessor %.1f of %.1f MB\n", used / 1e6, r.stage_cap / 1e6);
    if (used > r.stage_cap) {
        if (used >= (4ULL << 30)) { fprintf(stderr, "hip-cc: error: the preprocessed text is too large\n"); exit(1); }
        C.stage_min = used + used / 4u;
        return false;
    }
    err.resize(r.num_tus);
    HIP_CHECK(hipMemcpy(err.data(), r.eo.d_err, sizeof(unsigned long long) * r.num_tus, hipMemcpyDeviceToHost));
    return true;
}

// Empties the caches that record what a header does while it is preprocessed.
inline void pp_reset_header_caches(const GpuVfs& vfs) {
    GpuPpCache& C = g_pp_cache;
    HIP_CHECK(hipMemset(C.p1_hdr_state.ptr, 0, sizeof(uint32_t) * (vfs.num_files + 1)));
    HIP_CHECK(hipMemset(C.p1_hdr_bumps.ptr, 0, sizeof(uint32_t) * 8));
    HIP_CHECK(hipMemset(C.if_fb_state.ptr, 0, sizeof(uint32_t) * ((size_t)C.total_dirs + 1u) * 2u));
    HIP_CHECK(hipMemset(C.if_fb_bump.ptr, 0, sizeof(uint32_t) * 4));
}

// Raises the tables that were too small for a file. Returns true if the pass has to be
// rerun: definitions or text past the limit are missing from its result.
inline bool pp_grow_tables(const GpuVfs& vfs, const PpTuState* d_states, uint32_t num_tus, uint32_t max_macros, uint32_t max_chunks) {
    std::vector<PpTuState> st(num_tus);
    HIP_CHECK(hipMemcpy(st.data(), d_states, sizeof(PpTuState) * num_tus, hipMemcpyDeviceToHost));
    bool macros = false, chunks = false, scratch = false;
    for (const PpTuState& s : st) {
        scratch |= (s.err_code == PP_ERR_SCRATCH);
        macros |= (s.err_code == PP_ERR_MACROS);
        chunks |= (s.err_code == PP_ERR_CHUNKS);
    }
    if (!macros && !chunks && !scratch) return false;
    if (scratch && g_pp_cache.skel_scr_sz >= (256u << 20)) { fprintf(stderr, "hip-cc: error: the macros of a directive are too large\n"); exit(1); }
    if (scratch) g_pp_cache.skel_scr_sz *= 8u;
    if ((macros && max_macros >= PP_MACRO_LIMIT) || (chunks && max_chunks >= (1u << 22))) {
        fprintf(stderr, "hip-cc: error: a file has too many %s\n", macros ? "macro definitions" : "preprocessor directives");
        exit(1);
    }
    if (macros) g_pp_cache.macro_cap = std::min(max_macros * 4u, 65536u);
    if (chunks) g_pp_cache.chunk_cap = max_chunks * 8u;
    if (getenv("HIP_CC_TRACE")) fprintf(stderr, "[TRACE] preprocessor: table of %s was full, retrying\n", macros ? "macros" : chunks ? "text chunks" : "directive macros");
    if (g_pp_cache.cached_vfs_data) pp_reset_header_caches(vfs); // else Pass 0 is still running and empties them
    return true;
}

inline void pp_invalidate_cache() {
    g_pp_cache.cached_vfs_data = nullptr;
    g_pp_cache.cached_num_files = 0;
    g_pp_cache.cached_predefs_len = 0;
}

inline void pp_release_cache() {
    g_pp_cache.release_all();
}

inline void pp_ensure_vfs_pass0(const GpuVfs& vfs, bool heavy_hdrs, bool linux_hdrs) {
    GpuPpCache& C = g_pp_cache;
    uint32_t want_hash_cap = linux_hdrs ? 8192u : 4096u;
    if (C.cached_vfs_data == vfs.d_data && C.cached_num_files == vfs.num_files &&
        C.cached_predefs_len == vfs.predefs_len && C.tmpl_hash_cap == want_hash_cap) {
        return; // Pass 0 + Template ALREADY CACHED!
    }
    C.cached_vfs_data = nullptr;
    bool tr0 = (getenv("HIP_CC_TRACE") != nullptr);
    hipEvent_t p0e[8], p0c[5];
    if (tr0) {
        for (int i = 0; i < 8; i++) hipEventCreate(&p0e[i]);
        for (int i = 0; i < 5; i++) hipEventCreate(&p0c[i]);
        hipEventRecord(p0e[0]);
    }

    uint32_t vn = vfs.data_size;
    uint32_t vchunks = (vn + VFS_DFA_CHUNK - 1) / VFS_DFA_CHUNK;
    if (vchunks < 1) vchunks = 1;

    uint64_t *d_vdfa = nullptr, *d_vdfa_pre = nullptr;
    uint32_t *d_vnl = nullptr, *d_vdcnt = nullptr, *d_vdoff = nullptr;
    uint32_t *d_vnl_pre = C.chunk_nl.ensure<uint32_t>(vchunks + 1);
    uint8_t  *d_chunk_st = C.chunk_st.ensure<uint8_t>(vchunks + 1);
    HIP_CHECK(gpu_malloc(&d_vdfa,     sizeof(uint64_t) * vchunks));
    HIP_CHECK(gpu_malloc(&d_vdfa_pre, sizeof(uint64_t) * vchunks));
    HIP_CHECK(gpu_malloc(&d_vnl,      sizeof(uint32_t) * (vchunks + 1)));
    HIP_CHECK(gpu_malloc(&d_vdcnt,    sizeof(uint32_t) * (vchunks + 1)));
    HIP_CHECK(gpu_malloc(&d_vdoff,    sizeof(uint32_t) * (vchunks + 1)));
    HIP_CHECK(hipMemset(d_vnl + vchunks, 0, sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_vdcnt + vchunks, 0, sizeof(uint32_t)));

    uint32_t vgrid64 = (vchunks + 63u) / 64u;
    uint32_t vgrid   = (vchunks + 255u) / 256u;
    k_vfs_dfa_reduce<<<vgrid64, 64>>>(vfs.d_data, vn, d_vdfa, d_vnl, vchunks);

    DfaComposeOp dfa_op;
    size_t tb1 = 0, tb2 = 0;
    HIP_CHECK(hipcub::DeviceScan::ExclusiveScan(nullptr, tb1, d_vdfa, d_vdfa_pre, dfa_op, DFA_IDENTITY, vchunks));
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tb2, d_vnl, d_vnl_pre, vchunks + 1));
    void* d_vtmp = C.prim_tmp.ensure<uint8_t>((tb1 > tb2 ? tb1 : tb2) + 16);
    HIP_CHECK(hipcub::DeviceScan::ExclusiveScan(d_vtmp, tb1, d_vdfa, d_vdfa_pre, dfa_op, DFA_IDENTITY, vchunks));
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_vtmp, tb2, d_vnl, d_vnl_pre, vchunks + 1));

    k_vfs_dir_count<<<vgrid64, 64>>>(vfs.d_data, vn, d_vdfa_pre, d_vnl_pre, d_vdcnt, d_chunk_st, vchunks);
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_vtmp, tb2, d_vdcnt, d_vdoff, vchunks + 1));
    uint32_t total_dirs = 0;
    HIP_CHECK(hipMemcpy(&total_dirs, d_vdoff + vchunks, sizeof(uint32_t), hipMemcpyDeviceToHost));
    C.total_dirs = total_dirs;

    VfsDirEntry* d_dirs = C.dirs.ensure<VfsDirEntry>(total_dirs + 1);
    uint32_t* d_fdir_s  = C.fdir_s.ensure<uint32_t>(vfs.num_files + 1);
    uint32_t* d_fdir_e  = C.fdir_e.ensure<uint32_t>(vfs.num_files + 1);
    uint32_t* d_fbase_nl = C.fbase_nl.ensure<uint32_t>(vfs.num_files + 1);
    uint8_t*  d_pure_g  = C.file_pure_guard.ensure<uint8_t>(vfs.num_files + 1);

    uint32_t* d_dir_keys = nullptr;
    int32_t*  d_owner_fid = nullptr;
    HIP_CHECK(gpu_malloc(&d_dir_keys,  sizeof(uint32_t) * (total_dirs + 1)));
    HIP_CHECK(gpu_malloc(&d_owner_fid, sizeof(int32_t)  * (total_dirs + 1)));
    HIP_CHECK(hipMemset(d_owner_fid, 0xFF, sizeof(int32_t) * (total_dirs + 1)));

    k_vfs_dir_emit<<<vgrid, 256>>>(vfs.d_data, vn, d_vdfa_pre, d_vnl_pre, d_vdcnt, d_vdoff, vchunks, d_dirs, d_dir_keys);
    k_vfs_map_file_dirs<<<(vfs.num_files + 255) / 256, 256>>>(
        vfs.d_files, vfs.num_files, d_dir_keys, total_dirs, d_vnl_pre, vfs.d_data,
        d_fdir_s, d_fdir_e, d_fbase_nl);
    if (total_dirs > 0) {
        k_vfs_dir_owner<<<(total_dirs + 255) / 256, 256>>>(
            vfs.d_files, vfs.num_files, d_dir_keys, total_dirs, d_owner_fid);
    }
    if (tr0) hipEventRecord(p0e[1]);

    gpu_free(d_vdfa); gpu_free(d_vdfa_pre); gpu_free(d_vnl);
    gpu_free(d_vdcnt); gpu_free(d_vdoff); gpu_free(d_dir_keys);

    uint32_t num_predefs = 0;
    VfsMacroDef*   d_defs   = nullptr;
    VfsMacroParam* d_params = nullptr;
    char*          d_text   = nullptr;
    uint32_t *d_gbloom = nullptr, *d_ubloom = nullptr, *d_hbloom = nullptr, *d_shbloom = nullptr, *d_pids = nullptr, *d_cnts = nullptr;
    for (bool fits = false; !fits;) { // again with a larger pool if this one is too small
    // Build shared immutable VfsMacroDef pool + global Bloom filters!
    uint32_t max_defs   = total_dirs + 2048u;
    uint32_t max_params = (max_defs * 2u + 4096u) * C.def_scale;
    uint32_t max_text   = (vfs.data_size + vfs.predefs_len + 65536u) * C.def_scale;
    if (max_text < 4 * 1024 * 1024u) max_text = 4 * 1024 * 1024u;

    d_defs   = C.vmd_defs.ensure<VfsMacroDef>(max_defs);
    d_params = C.vmd_params.ensure<VfsMacroParam>(max_params);
    d_text   = C.vmd_text.ensure<char>(max_text + 16u);
    d_gbloom = C.global_bloom.ensure<uint32_t>(PP_GBLOOM_WORDS);
    d_ubloom = C.undef_bloom.ensure<uint32_t>(PP_UBLOOM_WORDS);
    d_hbloom  = C.heavy_bloom.ensure<uint32_t>(PP_HBLOOM_WORDS);
    d_shbloom = C.sheavy_bloom.ensure<uint32_t>(PP_HBLOOM_WORDS);
    const uint32_t max_predefs = vfs.predefs_len / 10u + 16u; // "#define A \n"
    d_pids    = C.predef_ids.ensure<uint32_t>(max_predefs);
    d_cnts    = C.counters.ensure<uint32_t>(20); // [0]=ndefs,[1]=nparams,[2]=txt,[3]=npdefs,[4]=tmpl_nc
    HIP_CHECK(hipMemset(d_gbloom,  0, PP_GBLOOM_WORDS * sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_ubloom,  0, PP_UBLOOM_WORDS * sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_hbloom,  0, PP_HBLOOM_WORDS * sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_shbloom, 0, PP_HBLOOM_WORDS * sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_cnts,    0, 16 * sizeof(uint32_t)));

    if (total_dirs > 0) {
        k_vfs_predecode_dirs<<<(total_dirs + 255) / 256, 256>>>(
            vfs, d_dirs, d_owner_fid, total_dirs,
            d_defs, d_cnts + 0, max_defs,
            d_params, d_cnts + 1, max_params,
            d_text, d_cnts + 2, max_text,
            d_gbloom, d_ubloom);
    }

    k_vfs_parse_predefs<<<1, 1>>>(
        vfs.d_predefs, vfs.predefs_len,
        d_defs, d_cnts + 0, max_defs,
        d_params, d_cnts + 1, max_params,
        d_text, d_cnts + 2, max_text,
        d_gbloom, d_pids, d_cnts + 3, max_predefs);

    uint32_t h_cnts[4] = {};
    HIP_CHECK(hipMemcpy(h_cnts, d_cnts, sizeof(uint32_t) * 4, hipMemcpyDeviceToHost));
    C.num_vmd_defs = h_cnts[0];
    num_predefs = h_cnts[3];
    fits = h_cnts[0] <= max_defs && h_cnts[1] <= max_params && h_cnts[2] <= max_text;
    if (!fits) C.def_scale *= 2u;
    }
    if (tr0) hipEventRecord(p0e[2]);

    if (C.num_vmd_defs > 0) {
        uint32_t mgrid = (C.num_vmd_defs + 255) / 256;
        uint32_t max_nr_segs = C.num_vmd_defs * 4u + 4096u;
        VfsNrSeg* d_nr_segs = C.vmd_nr_segs.ensure<VfsNrSeg>(max_nr_segs);
        HIP_CHECK(hipMemset(d_cnts + 5, 0, sizeof(uint32_t)));
        k_vfs_classify_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_params, d_text, d_gbloom, d_hbloom,
                                              d_nr_segs, d_cnts + 5, max_nr_segs, d_shbloom);
        // Propagate heavy-macro Bloom 4 hops + super-heavy Bloom 4 hops (catches percpu_add_op -> __IP6_ADD_STATS & ALTERNATIVE_2 -> cpu_feature_enabled!)
        uint32_t* d_hbloom2 = C.heavy_bloom2.ensure<uint32_t>(PP_HBLOOM_WORDS);
        HIP_CHECK(hipMemcpy(d_hbloom2, d_shbloom, PP_HBLOOM_WORDS * sizeof(uint32_t), hipMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_shbloom, d_hbloom2);
        HIP_CHECK(hipMemcpy(d_shbloom, d_hbloom2, PP_HBLOOM_WORDS * sizeof(uint32_t), hipMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom2, d_shbloom);
        HIP_CHECK(hipMemcpy(d_hbloom2, d_shbloom, PP_HBLOOM_WORDS * sizeof(uint32_t), hipMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_shbloom, d_hbloom2);
        HIP_CHECK(hipMemcpy(d_shbloom, d_hbloom2, PP_HBLOOM_WORDS * sizeof(uint32_t), hipMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom2, d_shbloom);

        HIP_CHECK(hipMemcpy(d_hbloom2, d_hbloom, PP_HBLOOM_WORDS * sizeof(uint32_t), hipMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom, d_hbloom2);
        HIP_CHECK(hipMemcpy(d_hbloom, d_hbloom2, PP_HBLOOM_WORDS * sizeof(uint32_t), hipMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom2, d_hbloom);
        HIP_CHECK(hipMemcpy(d_hbloom2, d_hbloom, PP_HBLOOM_WORDS * sizeof(uint32_t), hipMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom, d_hbloom2);
        HIP_CHECK(hipMemcpy(d_hbloom, d_hbloom2, PP_HBLOOM_WORDS * sizeof(uint32_t), hipMemcpyDeviceToDevice));
        k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, C.num_vmd_defs, d_text, d_hbloom2, d_hbloom);
    }
    uint32_t* d_digits = C.digit_names.ensure<uint32_t>(PP_DIGIT_WORDS);
    HIP_CHECK(hipMemset(d_digits, 0, PP_DIGIT_WORDS * sizeof(uint32_t)));
    if (C.num_vmd_defs) k_vfs_digit_names<<<(C.num_vmd_defs + 255u) / 256u, 256>>>(d_defs, C.num_vmd_defs, d_text, d_digits);
    HIP_CHECK(hipMemset(d_cnts + 5, 0, sizeof(uint32_t)));
    if (vfs.data_size) k_vfs_find_mark_byte<<<512, 128>>>(vfs.d_data, vfs.data_size, d_cnts + 5);
    if (vfs.predefs_len) k_vfs_find_mark_byte<<<1, 128>>>(vfs.d_predefs, vfs.predefs_len, d_cnts + 5);
    uint32_t marked = 0;
    HIP_CHECK(hipMemcpy(&marked, d_cnts + 5, sizeof(marked), hipMemcpyDeviceToHost));
    C.has_mark_byte = marked != 0u;
    C.mirror.clear();
    if (tr0) hipEventRecord(p0c[0]);
    if (total_dirs > 0) {
        k_vfs_classify_gaps<<<(total_dirs + 255) / 256, 256>>>(
            vfs, d_dirs, d_owner_fid, d_fdir_s, total_dirs, d_gbloom, d_hbloom);
    }
    if (tr0) hipEventRecord(p0c[1]);
    // Pre-split ALL static VFS gaps ONCE on all cores (makes Pass 1.5 an O(1) zero-scan table lookup!)
    uint32_t num_vfs_gaps = total_dirs + vfs.num_files;
    C.num_vfs_gaps = num_vfs_gaps;
    if (num_vfs_gaps > 0) {
        uint32_t norm_tgt = heavy_hdrs ? 1024u : 512u;
        uint32_t* d_gcnt = C.gap_sub_cnt.ensure<uint32_t>(num_vfs_gaps + 1);
        uint32_t* d_goff = C.gap_sub_off.ensure<uint32_t>(num_vfs_gaps + 1);
        uint32_t* d_ggid = C.giant_rids.ensure<uint32_t>(num_vfs_gaps + 1);
        HIP_CHECK(hipMemset(d_gcnt + num_vfs_gaps, 0, sizeof(uint32_t)));
        HIP_CHECK(hipMemset(d_cnts + 6, 0, sizeof(uint32_t)));
        uint32_t ggrid = (num_vfs_gaps + 255u) / 256u;
        k_vfs_presplit_small_count<<<ggrid, 256u>>>(
            vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_hbloom,
            total_dirs, num_vfs_gaps, norm_tgt, d_gcnt, d_ggid, d_cnts + 6);
        uint32_t num_vfs_giants = 0;
        HIP_CHECK(hipMemcpy(&num_vfs_giants, d_cnts + 6, sizeof(uint32_t), hipMemcpyDeviceToHost));
        if (tr0) hipEventRecord(p0c[2]);
        uint32_t total_gtiles = 0;
        uint32_t*      d_gt_cnt  = nullptr;
        uint32_t*      d_gt_off  = nullptr;
        GiantGapMeta*  d_gg_meta = nullptr;
        GiantTileDesc* d_gt_desc = nullptr;
        uint32_t*      d_gt_ccnt = nullptr;
        uint32_t*      d_gt_coff = nullptr;
        uint32_t*      d_gflat   = nullptr;
        if (num_vfs_giants > 0) {
            d_gt_cnt  = C.gtile_cnt.ensure<uint32_t>(num_vfs_giants + 1);
            d_gt_off  = C.gtile_off.ensure<uint32_t>(num_vfs_giants + 1);
            d_gg_meta = C.ggap_meta.ensure<GiantGapMeta>(num_vfs_giants);
            HIP_CHECK(hipMemset(d_gt_cnt + num_vfs_giants, 0, sizeof(uint32_t)));
            uint32_t gng = (num_vfs_giants + 63u) / 64u;
            k_vfs_giant_count_tiles<<<gng, 64u>>>(
                vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_chunk_st,
                total_dirs, d_ggid, num_vfs_giants, d_gt_cnt, d_gg_meta);
            size_t tbt = 0;
            HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tbt, d_gt_cnt, d_gt_off, num_vfs_giants + 1));
            void* d_ttmp = C.prim_tmp.ensure<uint8_t>(tbt + 16);
            HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_ttmp, tbt, d_gt_cnt, d_gt_off, num_vfs_giants + 1));
            HIP_CHECK(hipMemcpy(&total_gtiles, d_gt_off + num_vfs_giants, sizeof(uint32_t), hipMemcpyDeviceToHost));

            d_gt_desc = C.gtile_desc.ensure<GiantTileDesc>(total_gtiles + 1);
            GiantTileScan* d_gt_scan = C.gtile_scan.ensure<GiantTileScan>(total_gtiles + 1);
            int*           d_gt_pbal = C.gtile_pbal.ensure<int>(total_gtiles + 1);
            d_gt_ccnt = C.gtile_ccnt.ensure<uint32_t>(total_gtiles + 1);
            d_gt_coff = C.gtile_coff.ensure<uint32_t>(total_gtiles + 1);
            uint32_t* d_gt_cuts = C.gtile_cuts.ensure<uint32_t>((size_t)total_gtiles * PP_MAX_TILE_CUTS + 16);
            HIP_CHECK(hipMemset(d_gt_ccnt + total_gtiles, 0, sizeof(uint32_t)));

            k_vfs_giant_build_tiles<<<gng, 64u>>>(d_ggid, d_gt_cnt, d_gt_off, d_gg_meta, num_vfs_giants, d_gt_desc);
            k_vfs_giant_tile_scan<<<total_gtiles, 256u>>>(
                vfs.d_data, d_chunk_st, d_gbloom, d_hbloom, d_gt_desc, d_gg_meta, total_gtiles, d_gt_scan);
            k_vfs_giant_reduce<<<gng, 64u>>>(
                d_gt_cnt, d_gt_off, d_gt_scan, num_vfs_giants, norm_tgt, d_gg_meta, d_gt_pbal, d_ggid, d_dirs, total_dirs);
            k_vfs_giant_tile_split<<<total_gtiles, 256u>>>(
                vfs.d_data, d_chunk_st, d_hbloom, d_gt_desc, d_gg_meta, d_gt_pbal, total_gtiles, d_gt_ccnt, d_gt_cuts);

            size_t tbc = 0;
            HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tbc, d_gt_ccnt, d_gt_coff, total_gtiles + 1));
            void* d_ctmp = C.prim_tmp.ensure<uint8_t>(tbc + 16);
            HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_ctmp, tbc, d_gt_ccnt, d_gt_coff, total_gtiles + 1));
            uint32_t total_gcuts = 0;
            HIP_CHECK(hipMemcpy(&total_gcuts, d_gt_coff + total_gtiles, sizeof(uint32_t), hipMemcpyDeviceToHost));
            d_gflat = C.gflat_cuts.ensure<uint32_t>(total_gcuts + 1);
            k_vfs_giant_compact_cuts<<<total_gtiles, 128u>>>(d_gt_ccnt, d_gt_coff, d_gt_cuts, total_gtiles, d_gflat);
            k_vfs_giant_fill_gap_cnt<<<gng, 64u>>>(d_ggid, d_gt_cnt, d_gt_off, d_gt_coff, num_vfs_giants, d_gcnt);
        }
        if (tr0) hipEventRecord(p0c[3]);
        size_t tbg = 0;
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tbg, d_gcnt, d_goff, num_vfs_gaps + 1));
        void* d_gtmp = C.prim_tmp.ensure<uint8_t>(tbg + 16);
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_gtmp, tbg, d_gcnt, d_goff, num_vfs_gaps + 1));
        uint32_t total_vfs_sub = 0;
        HIP_CHECK(hipMemcpy(&total_vfs_sub, d_goff + num_vfs_gaps, sizeof(uint32_t), hipMemcpyDeviceToHost));
        VfsSubChunk* d_vsub = C.vfs_subchunks.ensure<VfsSubChunk>(total_vfs_sub + 1);
        k_vfs_presplit_small_emit<<<ggrid, 256u>>>(
            vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_hbloom,
            total_dirs, num_vfs_gaps, norm_tgt, d_goff, d_vsub);
        if (tr0) hipEventRecord(p0c[4]);
        if (total_gtiles > 0) {
            k_vfs_giant_tile_emit<<<total_gtiles, 128u>>>(
                vfs.d_data, d_vnl_pre, d_gbloom, d_gt_desc, d_gg_meta, d_gt_cnt, d_gt_off,
                d_gt_ccnt, d_gt_coff, d_gflat, d_goff, total_gtiles, d_vsub);
        }
    } else if (tr0) {
        hipEventRecord(p0c[2]); hipEventRecord(p0c[3]); hipEventRecord(p0c[4]);
    }
    if (tr0) hipEventRecord(p0e[3]);
    PpFileErr* d_file_err = C.file_err.ensure<PpFileErr>(vfs.num_files + 1);
    k_vfs_link_if_and_guards<<<(vfs.num_files + 255) / 256, 256>>>(
        vfs, d_dirs, d_fdir_s, d_fdir_e, d_ubloom, d_pure_g, d_fbase_nl, d_chunk_st, d_file_err);
    if (tr0) hipEventRecord(p0e[4]);

    // Build Template Snapshot (CLI -D predefs + -include forced headers ONCE!)
    uint32_t once_words = (vfs.num_files + 31) / 32 + 1;
    uint32_t* d_tmpl_fids = nullptr;
    PpVfsShared sh{d_defs, d_params, d_text, nullptr, 0, nullptr, (const VfsNrSeg*)C.vmd_nr_segs.ptr, C.chars, {}, C.assembler, C.has_mark_byte ? nullptr : d_digits};
    PpTuState*  d_tstate  = C.tmpl_state.ensure<PpTuState>(1);
    PpChunk*    d_tchunks = nullptr;
    HIP_CHECK(gpu_malloc(&d_tmpl_fids,  once_words * sizeof(uint32_t)));
    while (true) { // again with larger tables if one was full
    uint32_t tmpl_max_macros = pp_macros_per_tu(linux_hdrs);
    C.tmpl_hash_cap   = want_hash_cap;
    C.tmpl_once_words = once_words;

    uint16_t*   d_thash   = C.tmpl_hash.ensure<uint16_t>(want_hash_cap);
    PpMacroVer* d_tmacros = C.tmpl_macros.ensure<PpMacroVer>(tmpl_max_macros);
    uint32_t*   d_tbloom  = C.tmpl_bloom.ensure<uint32_t>(PP_BLOOM_WORDS);
    uint32_t*   d_tonce   = C.tmpl_once.ensure<uint32_t>(once_words);
    uint32_t*   d_tseen   = C.tmpl_seen.ensure<uint32_t>(once_words);
    HIP_CHECK(hipMemset(d_tseen,  0,    once_words * sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_thash,  0xFF, want_hash_cap * sizeof(uint16_t)));
    HIP_CHECK(hipMemset(d_tbloom, 0,    PP_BLOOM_WORDS * sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_tonce,  0,    once_words * sizeof(uint32_t)));

    PpTuState h_ts{};
    h_ts.hash_head   = d_thash;
    h_ts.hash_cap    = want_hash_cap;
    h_ts.macros      = d_tmacros;
    h_ts.max_macros  = tmpl_max_macros;
    h_ts.bloom       = d_tbloom;
    h_ts.pragma_once = d_tonce;
    h_ts.seen        = d_tseen;
    h_ts.base_fid    = -1;
    HIP_CHECK(hipMemcpy(d_tstate, &h_ts, sizeof(PpTuState), hipMemcpyHostToDevice));

    HIP_CHECK(hipMemset(d_tmpl_fids,  0, once_words * sizeof(uint32_t)));
    const uint32_t max_tchunks = std::max(4096u, C.chunk_cap);
    char* d_tscr = C.skel_scr.ensure<char>(C.skel_scr_sz);
    d_tchunks = C.tmpl_chunks.ensure<PpChunk>(max_tchunks);
    sh.notes = pp_start_notes(C.notes, C.note_cnt, 1);
    k_pp_build_template<<<1, 1>>>(
        vfs, sh, d_tstate, d_tscr, C.skel_scr_sz,
        d_dirs, total_dirs, d_fdir_s, d_fdir_e, d_fbase_nl, d_pure_g,
        d_pids, num_predefs, d_tchunks, max_tchunks, d_cnts + 4, d_tmpl_fids, d_file_err);
    if (pp_grow_tables(vfs, d_tstate, 1, tmpl_max_macros, max_tchunks)) continue;
    if (pp_read_notes(sh.notes, C.tmpl_notes)) break;
    }
    sh.notes = {}; // the #ifs that are folded next report nothing
    uint32_t* d_reinc_tmpl = nullptr;
    HIP_CHECK(gpu_malloc(&d_reinc_tmpl, once_words * sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_reinc_tmpl, 0, once_words * sizeof(uint32_t)));
    if (tr0) hipEventRecord(p0e[5]);

    // Pass 0.5: Fold ALL template-constant #ifdef/#ifndef/#if/#elif (e.g. Linux IS_ENABLED(CONFIG_*)) ONCE in parallel!
    uint32_t h_folded = 0, h_num_ifs = 0;
    if (total_dirs > 0) {
        uint32_t* d_mbloom = C.mut_bloom.ensure<uint32_t>(PP_GBLOOM_WORDS);
        HIP_CHECK(hipMemset(d_mbloom, 0, PP_GBLOOM_WORDS * sizeof(uint32_t)));
        uint32_t dgrid = (total_dirs + 255) / 256;
        k_vfs_mark_mutable_macros<<<dgrid, 256>>>(d_dirs, d_owner_fid, total_dirs, d_defs, d_tmpl_fids, d_tstate, d_mbloom, d_reinc_tmpl);
        k_vfs_mark_reinc_tmpl_macros<<<dgrid, 256>>>(d_dirs, d_owner_fid, total_dirs, d_defs, d_reinc_tmpl, d_mbloom);

        uint32_t* d_if_list = C.miss_cids.ensure<uint32_t>(total_dirs + 1);
        // d_cnts[12]=num_ifs, d_cnts[13]=next_if, d_cnts[14]=folded_cnt
        HIP_CHECK(hipMemset(d_cnts + 12, 0, 4 * sizeof(uint32_t)));
        k_vfs_fold_tmpl_ifdefs<<<dgrid, 256>>>(
            vfs, sh, d_tstate, d_dirs, d_owner_fid, total_dirs, d_tmpl_fids, d_mbloom,
            d_if_list, d_cnts + 12, d_cnts + 14);
        HIP_CHECK(hipMemcpy(&h_num_ifs, d_cnts + 12, sizeof(uint32_t), hipMemcpyDeviceToHost));
        if (h_num_ifs > 0) {
            uint32_t max_fw = (uint32_t)gpu_dev_info().sm_count * 16u;
            uint32_t fw = (h_num_ifs < max_fw) ? h_num_ifs : max_fw;
            const uint32_t fscr_sz = 16384u;
            char* d_fscr = C.skel_scr.ensure<char>((size_t)fw * fscr_sz);
            k_vfs_fold_tmpl_ifs<<<fw, 1>>>(
                vfs, sh, d_tstate, d_dirs, d_owner_fid, d_fbase_nl, d_gbloom, d_mbloom,
                d_if_list, h_num_ifs, d_cnts + 13, d_fscr, fscr_sz, d_cnts + 14);
            // Pass 0.5d: Pre-compile remaining unfolded #if/#elif into 16B bytecode!
            uint32_t max_if_bc = h_num_ifs * 16u + C.num_vmd_defs * 6u + 4096u;
            IfBcInst* d_if_bc = C.if_bc.ensure<IfBcInst>(max_if_bc);
            HIP_CHECK(hipMemset(d_cnts + 15, 0, sizeof(uint32_t)));
            k_vfs_compile_ifs<<<(h_num_ifs + 127u) / 128u, 128u>>>(
                vfs, d_dirs, d_if_list, h_num_ifs, d_if_bc, d_cnts + 15, max_if_bc, d_owner_fid, C.chars);
            if (C.num_vmd_defs) k_vfs_compile_macros<<<std::min((C.num_vmd_defs + 127u) / 128u, (uint32_t)gpu_dev_info().sm_count * 2u), 128u>>>(vfs, d_defs, C.num_vmd_defs, d_params, d_text, d_if_bc, d_cnts + 15, max_if_bc, C.chars);
        }
        if (getenv("HIP_CC_TRACE")) {
            HIP_CHECK(hipMemcpy(&h_folded, d_cnts + 14, sizeof(uint32_t), hipMemcpyDeviceToHost));
        }
    }
    gpu_free(d_owner_fid);
    gpu_free(d_tmpl_fids);
    gpu_free(d_reinc_tmpl);

    uint32_t tmpl_nc = 0;
    HIP_CHECK(hipMemcpy(&tmpl_nc, d_cnts + 4, sizeof(uint32_t), hipMemcpyDeviceToHost));
    C.tmpl_pp_len = 0;
    C.tmpl_counter = 0;
    for (bool fits = tmpl_nc == 0; !fits;) {
        // Expand template forced-header chunks ONCE into C.tmpl_pp_buf!
        PpTile h_tile{0, 0, tmpl_nc};
        PpTile* d_tile = C.tiles.ensure<PpTile>(1);
        HIP_CHECK(hipMemcpy(d_tile, &h_tile, sizeof(PpTile), hipMemcpyHostToDevice));
        uint32_t* d_clen = C.cout_len.ensure<uint32_t>(tmpl_nc + 1);
        uint32_t* d_coff = C.cout_off.ensure<uint32_t>(tmpl_nc + 1);
        uint64_t* d_soff = C.stage_off.ensure<uint64_t>(tmpl_nc + 1);
        const uint64_t tstage = std::max<uint64_t>(8u << 20, C.stage_min);
        char* d_sbuf = C.stage_buf.ensure<char>(tstage);
        PpHdrCacheDev no_hc{};
        uint32_t tw = (tmpl_nc < 64u) ? tmpl_nc : 64u;
        char* d_escr = C.exp_scr.ensure<char>((size_t)tw * 262144u);
        char* d_wout = C.worker_out.ensure<char>((size_t)tw * PP_WORKER_OUT);
        uint64_t* d_sbump = (uint64_t*)(d_cnts + 8);
        HIP_CHECK(hipMemset(d_cnts + 5, 0, 11 * sizeof(uint32_t)));
        HIP_CHECK(hipMemset(d_clen, 0, (tmpl_nc + 1) * sizeof(uint32_t)));

        PpExpandRun run{vfs, sh, no_hc, d_tstate, d_tchunks, tmpl_nc, 1u, d_sbuf, d_sbump, tstage, d_clen, d_soff, {}, nullptr};
        pp_start_expand(run);
        k_pp_expand_misses<<<tw, 1>>>(
            vfs, sh, no_hc, d_tstate, d_tchunks, nullptr, tmpl_nc, d_cnts + 5,
            d_escr, 262144u, d_wout, PP_WORKER_OUT, d_sbuf, d_sbump, tstage, d_clen, d_soff, nullptr, run.eo);
        std::vector<uint32_t> base(1, 0u);
        std::vector<unsigned long long> terr;
        fits = pp_finish_expand(run, {0u, tmpl_nc}, base, terr);
        if (!fits) continue;
        C.tmpl_counter = base[0];
        if (terr[0] != ~0ULL && C.tmpl_notes.empty()) {
            PpNote n{};
            n.code = (int32_t)((terr[0] >> 26) & 63u);
            n.line = (uint32_t)(terr[0] & 0x3FFFFFFu);
            n.file_id = -1;
            C.tmpl_notes.push_back(n);
        }

        size_t tb = 0;
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tb, d_clen, d_coff, tmpl_nc + 1));
        void* dt = C.prim_tmp.ensure<uint8_t>(tb + 16);
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(dt, tb, d_clen, d_coff, tmpl_nc + 1));
        uint32_t tbytes = 0;
        HIP_CHECK(hipMemcpy(&tbytes, d_coff + tmpl_nc, sizeof(uint32_t), hipMemcpyDeviceToHost));
        C.tmpl_pp_len = tbytes;
        if (tbytes > 0) {
            char* d_tpp = C.tmpl_pp_buf.ensure<char>(tbytes + 16);
            k_pp_gather_chunks<<<16, 128>>>(vfs.d_data, nullptr, nullptr, d_sbuf, d_tchunks, d_clen, d_coff, d_soff, tmpl_nc, (const char*)C.counted.ptr, d_tpp);
        }
    }

    // Initialize persistent cross-wave content-keyed 2-way open-addressed header cache!
    C.hcache_buckets  = heavy_hdrs ? 131072u : 16384u;
    C.hcache_deps_cap = heavy_hdrs ? 6000000u : 500000u;
    C.hcache_buf_cap  = heavy_hdrs ? (192u * 1024 * 1024) : (16u * 1024 * 1024);
    size_t hc_slots = (size_t)C.hcache_buckets * 2u;
    uint32_t* d_hcs = C.hcache_state.ensure<uint32_t>(hc_slots);
    C.hcache_meta.ensure<HdrCacheMeta>(hc_slots);
    C.hcache_deps.ensure<HdrCacheDep>(C.hcache_deps_cap);
    C.hcache_buf.ensure<char>(C.hcache_buf_cap);
    uint32_t* d_hcb = C.hcache_bumps.ensure<uint32_t>(16);
    HIP_CHECK(hipMemset(d_hcs, 0, sizeof(uint32_t) * hc_slots));
    HIP_CHECK(hipMemset(d_hcb, 0, sizeof(uint32_t) * 16));

    // Initialize persistent ftlc-style Pass-1 per-header macro-batch replay cache!
    C.p1_hdr_acts_cap = heavy_hdrs ? 1572864u : 262144u;
    C.p1_hdr_deps_cap = heavy_hdrs ? 262144u  : 32768u;
    C.p1_hdr_state.ensure<uint32_t>(vfs.num_files + 1);
    C.p1_hdr_meta.ensure<PpP1HdrMeta>(vfs.num_files + 1);
    C.p1_hdr_acts.ensure<PpP1Act>(C.p1_hdr_acts_cap);
    C.p1_hdr_deps.ensure<HdrCacheDep>(C.p1_hdr_deps_cap);
    C.p1_hdr_bumps.ensure<uint32_t>(8);

    // Initialize persistent 2-way dep-verified per-directive #if fallback cache!
    C.if_fb_deps_cap = heavy_hdrs ? 32768u : 8192u;
    size_t iffb_slots = ((size_t)total_dirs + 1u) * 2u;
    C.if_fb_state.ensure<uint32_t>(iffb_slots);
    C.if_fb_meta.ensure<PpIfFbMeta>(iffb_slots);
    C.if_fb_deps.ensure<HdrCacheDep>(C.if_fb_deps_cap);
    C.if_fb_bump.ensure<uint32_t>(4);
    pp_reset_header_caches(vfs);

    if (tr0) {
        hipEventRecord(p0e[6]);
        HIP_CHECK(hipDeviceSynchronize());
        float dfa_ms=0, pre_ms=0, cls_ms=0, lnk_ms=0, tmp_ms=0, fld_ms=0;
        float cm_ms=0, cg_ms=0, psc_ms=0, pgc_ms=0, pse_ms=0, pge_ms=0;
        hipEventElapsedTime(&dfa_ms, p0e[0], p0e[1]);
        hipEventElapsedTime(&pre_ms, p0e[1], p0e[2]);
        hipEventElapsedTime(&cls_ms, p0e[2], p0e[3]);
        hipEventElapsedTime(&lnk_ms, p0e[3], p0e[4]);
        hipEventElapsedTime(&tmp_ms, p0e[4], p0e[5]);
        hipEventElapsedTime(&fld_ms, p0e[5], p0e[6]);
        hipEventElapsedTime(&cm_ms,  p0e[2], p0c[0]);
        hipEventElapsedTime(&cg_ms,  p0c[0], p0c[1]);
        hipEventElapsedTime(&psc_ms, p0c[1], p0c[2]);
        hipEventElapsedTime(&pgc_ms, p0c[2], p0c[3]);
        hipEventElapsedTime(&pse_ms, p0c[3], p0c[4]);
        hipEventElapsedTime(&pge_ms, p0c[4], p0e[3]);
        fprintf(stderr, "[TRACE-PP] Pass0+Template cached ONCE (vfs_files=%u dirs=%u vmd_defs=%u folded_ifs=%u/%u tmpl_nc=%u tmpl_pp=%uB) [dfa=%.2f pre=%.2f cls=%.2f(cm=%.2f cg=%.2f psc=%.2f pgc=%.2f pse=%.2f pge=%.2f) lnk=%.2f tmpl=%.2f fold=%.2f]\n",
                vfs.num_files, total_dirs, C.num_vmd_defs, h_folded, h_num_ifs, tmpl_nc, C.tmpl_pp_len,
                dfa_ms, pre_ms, cls_ms, cm_ms, cg_ms, psc_ms, pgc_ms, pse_ms, pge_ms, lnk_ms, tmp_ms, fld_ms);
        fflush(stderr);
        for (int i = 0; i < 8; i++) hipEventDestroy(p0e[i]);
        for (int i = 0; i < 5; i++) hipEventDestroy(p0c[i]);
    }

    C.cached_vfs_data    = vfs.d_data;
    C.cached_num_files   = vfs.num_files;
    C.cached_predefs_len = vfs.predefs_len;
}

// ============================================================
// Main Entry Point: run_gpu_preprocessor
// ============================================================
// The first pass: follows #include and #if, and notes the macros and pieces of text of each file.
// Returns false if a table was too small; it has been raised and the call must be repeated.
inline bool pp_pass1_once(const GpuVfs& vfs, TuDesc* d_tus, uint32_t num_tus, PpPass1& P) {
    GpuPpCache& C = g_pp_cache;
    bool linux_hdrs = (vfs.num_force_inc > 0);
    bool heavy_hdrs = (vfs.num_files > 400 || linux_hdrs);
    bool tr = (getenv("HIP_CC_TRACE") != nullptr);
    const auto t0 = std::chrono::high_resolution_clock::now();

    // Pass 0 (cached across all waves!)
    pp_ensure_vfs_pass0(vfs, heavy_hdrs, linux_hdrs);
    const auto tp0 = std::chrono::high_resolution_clock::now();

    const uint32_t hash_cap_per_tu   = C.tmpl_hash_cap;
    const uint32_t max_macros_per_tu = pp_macros_per_tu(linux_hdrs);
    const uint32_t once_words        = C.tmpl_once_words;
    const uint32_t max_chunks_per_tu = std::max((num_tus <= 16u) ? 65536u : (linux_hdrs ? 16384u : 8192u), g_pp_cache.chunk_cap);
    const uint32_t sm_cnt            = (uint32_t)gpu_dev_info().sm_count;
    const uint32_t max_w2            = sm_cnt * 2u;
    const uint32_t skel_workers      = std::min(num_tus, sm_cnt * 6u); // as many as have room for their shared memory
    const uint32_t skel_scratch_sz   = std::min(C.skel_scr_sz, 1u << 20);

    uint16_t*   d_all_hash   = P.hash.ensure<uint16_t>((size_t)num_tus * hash_cap_per_tu);
    PpMacroVer* d_all_macros = P.macros.ensure<PpMacroVer>((size_t)num_tus * max_macros_per_tu);
    uint32_t*   d_all_bloom  = P.bloom.ensure<uint32_t>((size_t)num_tus * PP_BLOOM_WORDS);
    uint32_t*   d_all_once   = P.once.ensure<uint32_t>((size_t)num_tus * once_words);
    uint32_t*   d_all_seen   = P.seen.ensure<uint32_t>((size_t)num_tus * once_words);
    PpTuState*  d_states     = P.states.ensure<PpTuState>(num_tus);
    std::vector<TuDesc> h_tus(num_tus);
    HIP_CHECK(hipMemcpy(h_tus.data(), d_tus, sizeof(TuDesc) * num_tus, hipMemcpyDeviceToHost));
    char*       d_skel_scr   = C.skel_scr.ensure<char>((size_t)skel_workers * skel_scratch_sz);
    PpChunk*    d_raw_chunks = P.raw_chunks.ensure<PpChunk>((size_t)num_tus * max_chunks_per_tu);
    uint32_t*   d_tu_ccnt    = P.tu_ccnt.ensure<uint32_t>(num_tus + 1);
    uint32_t*   d_cnts       = P.counters.ensure<uint32_t>(20);

    HIP_CHECK(hipMemset(d_tu_ccnt, 0, (num_tus + 1) * sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_cnts + 5, 0, 15 * sizeof(uint32_t)));

    std::vector<PpTuState> h_states(num_tus);
    for (uint32_t t = 0; t < num_tus; t++) {
        PpTuState& s = h_states[t];
        memset(&s, 0, sizeof(s));
        s.hash_head   = d_all_hash   + (size_t)t * hash_cap_per_tu;
        s.hash_cap    = hash_cap_per_tu;
        s.macros      = d_all_macros + (size_t)t * max_macros_per_tu;
        s.max_macros  = max_macros_per_tu;
        s.bloom       = d_all_bloom  + (size_t)t * PP_BLOOM_WORDS;
        s.pragma_once = d_all_once   + (size_t)t * once_words;
        s.seen        = d_all_seen   + (size_t)t * once_words;
        s.base_fid    = h_tus[t].vfs_file_id;
    }
    HIP_CHECK(hipMemcpy(d_states, h_states.data(), sizeof(PpTuState) * num_tus, hipMemcpyHostToDevice));

    // Clone pre-expanded -D + -include template into all TUs in wave (~0.3ms!)
    k_pp_clone_template<<<num_tus, 256>>>(
        (const PpTuState*)C.tmpl_state.ptr,
        d_states, num_tus, once_words);

    PpVfsShared sh{
        (const VfsMacroDef*)C.vmd_defs.ptr,
        (const VfsMacroParam*)C.vmd_params.ptr,
        (const char*)C.vmd_text.ptr,
        (const char*)C.tmpl_pp_buf.ptr,
        C.tmpl_pp_len,
        (const IfBcInst*)C.if_bc.ptr,
        (const VfsNrSeg*)C.vmd_nr_segs.ptr,
        C.chars,
        {},
        C.assembler,
        C.has_mark_byte ? nullptr : (const uint32_t*)C.digit_names.ptr
    };

    sh.notes = pp_start_notes(P.notes, P.note_cnt, num_tus);
    PpP1HdrCache p1h{
        (uint32_t*)C.p1_hdr_state.ptr,
        (PpP1HdrMeta*)C.p1_hdr_meta.ptr,
        (PpP1Act*)C.p1_hdr_acts.ptr,
        (HdrCacheDep*)C.p1_hdr_deps.ptr,
        (uint32_t*)C.p1_hdr_bumps.ptr,
        C.p1_hdr_acts_cap,
        C.p1_hdr_deps_cap
    };

    PpIfFbCache iffb{
        (uint32_t*)C.if_fb_state.ptr,
        (PpIfFbMeta*)C.if_fb_meta.ptr,
        (HdrCacheDep*)C.if_fb_deps.ptr,
        (uint32_t*)C.if_fb_bump.ptr,
        C.if_fb_deps_cap,
        (const uint32_t*)C.global_bloom.ptr
    };
    uint32_t* d_fb_tus = C.fb_tus.ensure<uint32_t>(num_tus + 1);

    // Pass 1: Lean k_pp_skeleton_fast (32-lane warp-parallel p1hdr replay) + exact fallback for rare TUs!
    uint32_t* d_p1_prof = nullptr;
    uint32_t* d_fb_diag = nullptr;
    if (tr) {
        d_p1_prof = P.prof.ensure<uint32_t>(40);
        HIP_CHECK(hipMemset(d_p1_prof, 0, 40 * sizeof(uint32_t)));
        HIP_CHECK(gpu_malloc(&d_fb_diag, 4 * sizeof(uint32_t)));
        HIP_CHECK(hipMemset(d_fb_diag, 0, 4 * sizeof(uint32_t)));
        HIP_CHECK(hipMemset((uint32_t*)C.p1_hdr_bumps.ptr + 2, 0, 2 * sizeof(uint32_t)));
    }
    if (tr) HIP_CHECK(hipStreamSynchronize(nullptr));
    const auto tp1 = std::chrono::high_resolution_clock::now();
    // d_cnts[5]=next_tu_fast, d_cnts[16]=num_fb, d_cnts[17]=next_tu_slow
    k_pp_skeleton_fast<<<skel_workers, 32>>>(
        vfs, sh, d_tus, num_tus, d_cnts + 5, d_states, d_skel_scr, skel_scratch_sz,
        (const VfsDirEntry*)C.dirs.ptr, C.total_dirs, (const uint32_t*)C.fdir_s.ptr,
        (const uint32_t*)C.fdir_e.ptr, (const uint32_t*)C.fbase_nl.ptr,
        (const uint8_t*)C.file_pure_guard.ptr,
        d_raw_chunks, d_tu_ccnt, max_chunks_per_tu,
        d_p1_prof, p1h, iffb, once_words, d_fb_tus, d_cnts + 16,
        (const PpFileErr*)C.file_err.ptr, (const uint32_t*)C.gap_sub_cnt.ptr, (const uint32_t*)C.gap_sub_off.ptr, (const VfsSubChunk*)C.vfs_subchunks.ptr, d_fb_diag);
    uint32_t h_num_fb = 0;
    HIP_CHECK(hipMemcpy(&h_num_fb, d_cnts + 16, sizeof(uint32_t), hipMemcpyDeviceToHost));
    const auto tp2 = std::chrono::high_resolution_clock::now();
    if (tr && d_fb_diag) {
        if (h_num_fb > 0) {
            uint32_t fd[4] = {};
            HIP_CHECK(hipMemcpy(fd, d_fb_diag, sizeof(fd), hipMemcpyDeviceToHost));
            char dtxt[96] = "";
            if (fd[2] < C.total_dirs) {
                VfsDirEntry de{};
                HIP_CHECK(hipMemcpy(&de, (const VfsDirEntry*)C.dirs.ptr + fd[2], sizeof(de), hipMemcpyDeviceToHost));
                uint32_t dl = (de.global_end > de.global_start) ? (de.global_end - de.global_start) : 0;
                if (dl > 95) dl = 95;
                if (de.global_start + dl <= vfs.data_size) {
                    HIP_CHECK(hipMemcpy(dtxt, vfs.d_data + de.global_start, dl, hipMemcpyDeviceToHost));
                    for (uint32_t q = 0; q < dl; q++) if (dtxt[q] == '\n' || dtxt[q] == '\r') dtxt[q] = ' ';
                    dtxt[dl] = '\0';
                }
            }
            fprintf(stderr, "[TRACE-PP-P1-FB] h_num_fb=%u/%u first(fid=%u reason=%u dir=%u iffb_st=%u txt=\"%s\")\n",
                    h_num_fb, num_tus, fd[0], fd[1], fd[2], fd[3], dtxt);
        }
        gpu_free(d_fb_diag);
    }
    if (h_num_fb > 0) {
        k_pp_clone_template<<<h_num_fb, 256>>>(
            (const PpTuState*)C.tmpl_state.ptr,
            d_states, h_num_fb, once_words, d_fb_tus);
        uint32_t fb_workers = std::max(1u, std::min({h_num_fb, max_w2, (512u << 20) / C.skel_scr_sz}));
        d_skel_scr = C.skel_scr.ensure<char>((size_t)fb_workers * C.skel_scr_sz);
        k_pp_skeleton<<<fb_workers, 32>>>(
            vfs, sh, d_tus, h_num_fb, d_cnts + 17, d_states, d_skel_scr, C.skel_scr_sz,
            (const VfsDirEntry*)C.dirs.ptr, C.total_dirs, (const uint32_t*)C.fdir_s.ptr,
            (const uint32_t*)C.fdir_e.ptr, (const uint32_t*)C.fbase_nl.ptr,
            (const uint8_t*)C.file_pure_guard.ptr,
            d_raw_chunks, d_tu_ccnt, max_chunks_per_tu,
            d_p1_prof, p1h, once_words, iffb, d_fb_tus,
            (const PpFileErr*)C.file_err.ptr, (const uint32_t*)C.gap_sub_cnt.ptr, (const uint32_t*)C.gap_sub_off.ptr, (const VfsSubChunk*)C.vfs_subchunks.ptr);
    }
    if (tr) {
        uint32_t t[18];
        HIP_CHECK(hipMemcpy(t, d_p1_prof + 16, sizeof(t), hipMemcpyDeviceToHost));
        const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        fprintf(stderr, "[TRACE-PP-P1-TIME] %u workers: %.1f ms, then %.1f ms for files given up. Kclk per file, average and most: done %u %u (%u files), given up %u %u (%u: #include with macros %u, #if %u, others %u, missing %u, too deep %u), done again %u %u (%u)\n",
                skel_workers, ms(tp1, tp2), ms(tp2, std::chrono::high_resolution_clock::now()), t[1] / std::max(t[2], 1u), t[0], t[2], t[5] / std::max(t[6], 1u), t[4], t[6], t[13], t[14], t[15], t[16], t[17], t[9] / std::max(t[10], 1u), t[8], t[10]);
    }
    if (pp_grow_tables(vfs, d_states, num_tus, max_macros_per_tu, max_chunks_per_tu)) return false;
    if (!pp_read_notes(sh.notes, P.found)) { pp_reset_header_caches(vfs); return false; }
    P.sh = sh;
    P.max_chunks = max_chunks_per_tu;
    P.pass0_ms = std::chrono::duration<double, std::milli>(tp0 - t0).count();
    P.ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tp0).count();
    return true;
}

inline void pp_run_pass1(const GpuVfs& vfs, TuDesc* d_tus, uint32_t num_tus, int slot) {
    std::lock_guard<std::mutex> lk(g_pp_cache.pass1_lock);
    while (!pp_pass1_once(vfs, d_tus, num_tus, g_pp_cache.pass1[slot])) {}
    HIP_CHECK(hipStreamSynchronize(nullptr)); // the next pass may be in another thread, which has a stream of its own
}

// The second pass: expands the macros in the text, and puts the text of the batch together.
// Returns false if a table was too small; it has been raised, and both passes must be repeated.
inline bool pp_pass2_once(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    double& out_ms,
    bool whole) // the text of each file by itself, instead of what they share
{
    GpuPpCache& C = g_pp_cache;
    PpPass1& P = C.pass1[C.pass1_slot];
    C.init_events();
    HIP_CHECK(hipEventRecord(C.e0));
    bool tr = (getenv("HIP_CC_TRACE") != nullptr);
    hipEvent_t et2, et3;
    if (tr) { hipEventCreate(&et2); hipEventCreate(&et3); }

    const uint32_t max_chunks_per_tu = P.max_chunks;
    const uint32_t sm_cnt            = (uint32_t)gpu_dev_info().sm_count;
    const uint32_t max_w16           = sm_cnt * 16u;
    // Expanding is serial and mostly waits for memory, so many workers fit on a core. Each one takes 0.45 MB; use at most 1/40 of all memory.
    const uint32_t max_exp_w         = std::max(sm_cnt, std::min(sm_cnt * 24u, (uint32_t)(gpu_dev_info().vram_bytes / 40u / 460000u)));
    C.report = {};
    C.report.num_tus = num_tus;
    C.report.notes = std::move(P.found);

    PpVfsShared sh = P.sh;
    const PpTuState* d_states = (const PpTuState*)P.states.ptr;
    const PpChunk* d_raw_chunks = (const PpChunk*)P.raw_chunks.ptr;
    uint32_t*   d_tu_ccnt    = (uint32_t*)P.tu_ccnt.ptr;
    uint32_t*   d_tu_coff    = C.tu_coff.ensure<uint32_t>(num_tus + 1);
    uint32_t*   d_cnts       = C.counters.ensure<uint32_t>(20);
    uint32_t*   d_p1_prof    = tr ? (uint32_t*)P.prof.ptr : nullptr;

    size_t tb = 0;
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tb, d_tu_ccnt, d_tu_coff, num_tus + 1));
    void* d_tmp = C.prim_tmp.ensure<uint8_t>(tb + 16);
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_tmp, tb, d_tu_ccnt, d_tu_coff, num_tus + 1));

    uint32_t raw_total = 0;
    HIP_CHECK(hipMemcpy(&raw_total, d_tu_coff + num_tus, sizeof(uint32_t), hipMemcpyDeviceToHost));

    PpChunk*  d_raw_flat  = C.raw_flat_chunks.ensure<PpChunk>(raw_total + 1);
    uint32_t* d_split_cnt = C.split_cnt.ensure<uint32_t>(raw_total + 1);
    uint32_t* d_split_off = C.split_off.ensure<uint32_t>(raw_total + 1);
    uint32_t* d_tu_ccnt_f = C.tu_ccnt_final.ensure<uint32_t>(num_tus + 1);
    uint32_t* d_tu_coff_f = C.tu_coff_final.ensure<uint32_t>(num_tus + 1);
    HIP_CHECK(hipMemset(d_split_cnt + raw_total, 0, sizeof(uint32_t)));

    k_pp_compact_chunks<<<num_tus, 128>>>(d_raw_chunks, d_tu_ccnt, d_tu_coff, num_tus, max_chunks_per_tu, d_raw_flat);

    // Zero-scan O(1) Pass 1.5: expand raw gaps via Pass 0's pre-split VfsSubChunk table! (<0.6ms on Linux 695!)
    if (raw_total > 0) {
        uint32_t rgrid = (raw_total + 255u) / 256u;
        k_pp_presplit_count<<<rgrid, 256u>>>(
            d_raw_flat, raw_total, (const uint32_t*)C.gap_sub_cnt.ptr, C.num_vfs_gaps, d_split_cnt);
        size_t tbs = 0;
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tbs, d_split_cnt, d_split_off, raw_total + 1));
        d_tmp = C.prim_tmp.ensure<uint8_t>(tbs + 16);
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_tmp, tbs, d_split_cnt, d_split_off, raw_total + 1));

        uint32_t total_chunks_tmp = 0;
        HIP_CHECK(hipMemcpy(&total_chunks_tmp, d_split_off + raw_total, sizeof(uint32_t), hipMemcpyDeviceToHost));
        PpChunk* d_fc_tmp = C.flat_chunks.ensure<PpChunk>(total_chunks_tmp + 1);
        k_pp_presplit_emit<<<rgrid, 256u>>>(
            d_raw_flat, raw_total, (const uint32_t*)C.gap_sub_off.ptr, (const uint32_t*)C.gap_sub_cnt.ptr,
            (const VfsSubChunk*)C.vfs_subchunks.ptr, C.num_vfs_gaps, d_split_off, d_fc_tmp);
        k_pp_remap_tu_chunks<<<(num_tus + 64u) / 64u, 64u>>>(d_tu_coff, d_split_off, num_tus, d_tu_coff_f, d_tu_ccnt_f);
    } else {
        HIP_CHECK(hipMemset(d_tu_coff_f, 0, sizeof(uint32_t) * (num_tus + 1)));
        HIP_CHECK(hipMemset(d_tu_ccnt_f, 0, sizeof(uint32_t) * (num_tus + 1)));
    }
    if (tr) hipEventRecord(et3);

    std::vector<uint32_t> h_tu_coff(num_tus + 1);
    HIP_CHECK(hipMemcpy(h_tu_coff.data(), d_tu_coff_f, sizeof(uint32_t) * (num_tus + 1), hipMemcpyDeviceToHost));
    uint32_t total_chunks = h_tu_coff[num_tus];

    PpChunk*  d_flat_chunks = C.flat_chunks.ensure<PpChunk>(total_chunks + 1);
    uint32_t* d_cout_len    = C.cout_len.ensure<uint32_t>(total_chunks + 1);
    uint32_t* d_cout_off    = C.cout_off.ensure<uint32_t>(total_chunks + 1);
    uint64_t* d_stage_off   = C.stage_off.ensure<uint64_t>(total_chunks + 1);
    HIP_CHECK(hipMemset(d_cout_len, 0, sizeof(uint32_t) * (total_chunks + 1)));
    d_tu_coff = d_tu_coff_f;
    d_tu_ccnt = d_tu_ccnt_f;

    // Build TU-grouped tiles (128 chunks/tile -> each block loads 16KB SMEM Bloom filter ONCE per tile!)
    std::vector<PpTile> h_tiles;
    h_tiles.reserve(total_chunks / 64 + num_tus);
    const uint32_t TILE_CHUNKS = 128;
    for (uint32_t t = 0; t < num_tus; t++) {
        uint32_t cs = h_tu_coff[t], ce = h_tu_coff[t + 1];
        for (uint32_t p = cs; p < ce; p += TILE_CHUNKS) {
            h_tiles.push_back({t, p, (p + TILE_CHUNKS < ce) ? (p + TILE_CHUNKS) : ce});
        }
    }
    uint32_t num_tiles = (uint32_t)h_tiles.size();
    PpTile* d_tiles = C.tiles.ensure<PpTile>(num_tiles ? num_tiles : 1);
    if (num_tiles > 0) HIP_CHECK(hipMemcpy(d_tiles, h_tiles.data(), sizeof(PpTile) * num_tiles, hipMemcpyHostToDevice));

    // Pass 2: 2-Phase Expansion!
    //   2a: 20,480-thread fast-path & 2-way d_dir_cache resolver (16KB SMEM Bloom, 0 recursion!)
    //   2b: Zero-divergence <<<min(misses, 640), 1>>> persistent expander (16 warps/SM, 64KB scratch/warp!)
    uint32_t max_wb  = sm_cnt * 6u;
    uint32_t wblocks = (num_tiles < max_wb) ? num_tiles : max_wb;
    if (wblocks < 1) wblocks = 1;
    uint32_t* d_miss_cids = C.miss_cids.ensure<uint32_t>(total_chunks + 1);
    uint64_t* d_stage_bump = (uint64_t*)(d_cnts + 8);
    // d_cnts[6]=next_tile, d_cnts[7]=num_misses, d_cnts[8..9]=stage_bump, d_cnts[10]=next_miss
    HIP_CHECK(hipMemset(d_cnts + 6, 0, 10 * sizeof(uint32_t)));

    uint32_t* d_hcb = (uint32_t*)C.hcache_bumps.ptr;
    PpHdrCacheDev hc{
        (uint32_t*)C.hcache_state.ptr,
        (HdrCacheMeta*)C.hcache_meta.ptr,
        (HdrCacheDep*)C.hcache_deps.ptr,
        d_hcb + 1,
        C.hcache_deps_cap,
        (char*)C.hcache_buf.ptr,
        d_hcb + 0,
        C.hcache_buf_cap,
        (const uint32_t*)C.global_bloom.ptr,
        C.hcache_buckets - 1u
    };
    if (tr) HIP_CHECK(hipMemset(d_hcb + 2, 0, sizeof(uint32_t) * 14));

    uint32_t num_misses = 0;
    uint32_t tr_nh = 0, tr_nu = 0, tr_nd = 0, tr_nr = 0;
    hipEvent_t et_fr = nullptr, et_exp1 = nullptr;
    if (tr) { hipEventCreate(&et_fr); hipEventCreate(&et_exp1); }
    char* d_stage_buf = (char*)C.stage_buf.ptr;
    PpExpandRun run{vfs, sh, hc, d_states, d_flat_chunks, total_chunks, num_tus, d_stage_buf, d_stage_bump, 0, d_cout_len, d_stage_off, {}, nullptr};
    if (num_tiles > 0) {
        pp_start_expand(run);
        k_pp_fast_resolve<<<wblocks, 128>>>(
            sh, hc, d_states, d_flat_chunks, d_tiles, num_tiles, d_cnts + 6,
            d_cout_len, d_stage_off, d_miss_cids, d_cnts + 7, tr ? (d_hcb + 2) : nullptr, run.eo);
        if (tr) hipEventRecord(et_fr);
        HIP_CHECK(hipMemcpy(&num_misses, d_cnts + 7, sizeof(uint32_t), hipMemcpyDeviceToHost));
        if (num_misses > 0) {
            uint64_t stage_cap = std::min((uint64_t)num_misses * 512ULL + (32ULL << 20), 128ULL << 20); // Linux needs 21 MB at most
            if (stage_cap < C.stage_min) stage_cap = C.stage_min;
            d_stage_buf = C.stage_buf.ensure<char>(stage_cap);
            uint32_t exp_scratch_sz = 262144u; // a piece that needs more is left to the CPU
            if (const char* e = getenv("HIP_CC_MACRO_MEMORY")) exp_scratch_sz = std::max(32768u, (uint32_t)atoi(e)); // to test that
            run.d_stage_buf = d_stage_buf;
            run.stage_cap   = stage_cap;

            auto launch_expand_tu_sorted = [&](const uint32_t* d_h, uint32_t n_h,
                                               const uint32_t* d_u, uint32_t n_u,
                                               const uint32_t* d_e, uint32_t n_e,
                                               uint32_t* d_next_m) {
                uint32_t tot_m = n_h + n_u + n_e;
                if (tot_m == 0u) return;
                const uint32_t* d_feed = d_u;
                if (num_tus > 1u && tot_m > 256u) {
                    // 100% GPU-resident 2-pass TU sort (ZERO host sync!):
                    // [0..n_h) = TU-sorted super-heavy stragglers (launch at t=0.00ms!)
                    // [n_h..tot_m) = TU-sorted bulk chunks (~10 active TUs in 6MB L2 at any instant!)
                    uint32_t* d_hcnt = C.tu_hcnt.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_ucnt = C.tu_mcnt.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_hoff = C.tu_hoff.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_uoff = C.tu_moff.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_hpos = C.tu_hpos.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_upos = C.tu_upos.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_scid = C.sorted_cids.ensure<uint32_t>(tot_m + 1);
                    HIP_CHECK(hipMemset(d_hcnt, 0, sizeof(uint32_t) * (num_tus + 1)));
                    HIP_CHECK(hipMemset(d_ucnt, 0, sizeof(uint32_t) * (num_tus + 1)));
                    HIP_CHECK(hipMemset(d_hpos, 0, sizeof(uint32_t) * (num_tus + 1)));
                    HIP_CHECK(hipMemset(d_upos, 0, sizeof(uint32_t) * (num_tus + 1)));

                    uint32_t mgrid = (tot_m + 127u) / 128u;
                    k_pp_count_tu_misses<<<mgrid, 128u>>>(d_flat_chunks, d_h, n_h, d_u, n_u, d_e, n_e, d_hcnt, d_ucnt);
                    size_t tbm = 0;
                    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tbm, d_ucnt, d_uoff, num_tus + 1));
                    void* d_tmpm = C.prim_tmp.ensure<uint8_t>(tbm + 16);
                    if (n_h > 0u) HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_tmpm, tbm, d_hcnt, d_hoff, num_tus + 1));
                    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_tmpm, tbm, d_ucnt, d_uoff, num_tus + 1));
                    k_pp_scatter_tu_misses<<<mgrid, 128u>>>(d_flat_chunks, d_h, n_h, d_u, n_u, d_e, n_e, d_hoff, d_uoff, d_hpos, d_upos, d_scid);
                    d_feed = d_scid;
                } else if (n_h > 0u || n_e > 0u) {
                    // Small single-TU merge into sorted_cids without CUB
                    uint32_t* d_scid = C.sorted_cids.ensure<uint32_t>(tot_m + 1);
                    if (n_h > 0u) HIP_CHECK(hipMemcpy(d_scid, d_h, sizeof(uint32_t) * n_h, hipMemcpyDeviceToDevice));
                    if (n_u > 0u) HIP_CHECK(hipMemcpy(d_scid + n_h, d_u, sizeof(uint32_t) * n_u, hipMemcpyDeviceToDevice));
                    if (n_e > 0u) HIP_CHECK(hipMemcpy(d_scid + n_h + n_u, d_e, sizeof(uint32_t) * n_e, hipMemcpyDeviceToDevice));
                    d_feed = d_scid;
                }

                uint32_t ew = (tot_m < max_exp_w) ? tot_m : max_exp_w;
                char* d_exp_scr   = C.exp_scr.ensure<char>((size_t)ew * exp_scratch_sz);
                char* d_wout      = C.worker_out.ensure<char>((size_t)ew * PP_WORKER_OUT);
                PpCallCache* d_cc = C.exp_ccache.ensure<PpCallCache>(ew);
                char* d_cct       = C.exp_cc_text.ensure<char>((size_t)ew * PP_CCACHE_TEXT_CAP);
                HIP_CHECK(hipMemset(d_cc, 0, sizeof(PpCallCache) * ew));
                k_pp_expand_misses<<<ew, 1>>>(
                    vfs, sh, hc, d_states, d_flat_chunks, d_feed, tot_m, d_next_m,
                    d_exp_scr, exp_scratch_sz, d_wout, PP_WORKER_OUT, d_stage_buf, d_stage_bump, stage_cap,
                    d_cout_len, d_stage_off, tr ? (d_hcb + 2) : nullptr, run.eo, d_cc, d_cct);
            };

            if (num_misses > 256u) {
                uint32_t* d_dht   = C.dedup_ht.ensure<uint32_t>(65536u);
                uint32_t* d_heavy = C.heavy_cids.ensure<uint32_t>(num_misses);
                uint32_t* d_uniq  = C.uniq_cids.ensure<uint32_t>(num_misses);
                uint32_t* d_dup   = C.dup_cids.ensure<uint32_t>(num_misses);
                uint32_t* d_rem   = C.rem_cids.ensure<uint32_t>(num_misses);
                HIP_CHECK(hipMemset(d_dht, 0, 65536u * sizeof(uint32_t)));
                HIP_CHECK(hipMemset(d_cnts + 11, 0, 6 * sizeof(uint32_t))); // [11]=uniq,[12]=dup,[13]=rem,[14]=next2,[15]=heavy

                k_pp_dedup_misses<<<(num_misses + 127u) / 128u, 128u>>>(
                    vfs.d_data, (const uint32_t*)C.sheavy_bloom.ptr,
                    d_flat_chunks, d_miss_cids, num_misses, d_dht,
                    d_heavy, d_cnts + 15, d_uniq, d_cnts + 11, d_dup, d_cnts + 12);
                uint32_t h_ud[5] = {};
                HIP_CHECK(hipMemcpy(h_ud, d_cnts + 11, sizeof(uint32_t) * 5, hipMemcpyDeviceToHost));
                uint32_t n_uniq = h_ud[0], n_dup = h_ud[1], n_heavy = h_ud[4];
                tr_nh = n_heavy; tr_nu = n_uniq; tr_nd = n_dup;

                bool two_stage_dup = (n_dup >= 2048u);
                uint32_t n_extra1 = two_stage_dup ? 0u : n_dup;
                launch_expand_tu_sorted(d_heavy, n_heavy, d_uniq, n_uniq, n_extra1 ? d_dup : nullptr, n_extra1, d_cnts + 10);
                if (tr) hipEventRecord(et_exp1);
                if (two_stage_dup) {
                    pp_expand_big(run); // for the duplicates
                    k_pp_recheck_dups<<<(n_dup + 127u) / 128u, 128u>>>(
                        sh, hc, d_states, d_flat_chunks, d_dup, n_dup,
                        d_cout_len, d_stage_off, d_rem, d_cnts + 13, tr ? (d_hcb + 2) : nullptr, run.eo);
                    uint32_t n_rem = 0;
                    HIP_CHECK(hipMemcpy(&n_rem, d_cnts + 13, sizeof(uint32_t), hipMemcpyDeviceToHost));
                    tr_nr = n_rem;
                    if (n_rem > 0) {
                        launch_expand_tu_sorted(nullptr, 0u, d_rem, n_rem, nullptr, 0u, d_cnts + 14);
                    }
                }
            } else {
                launch_expand_tu_sorted(nullptr, 0u, d_miss_cids, num_misses, nullptr, 0u, d_cnts + 10);
                if (tr) hipEventRecord(et_exp1);
            }

        } else {
            if (tr) hipEventRecord(et_exp1);
        }
        std::vector<uint32_t> base(num_tus, C.tmpl_counter);
        if (!num_misses) run.stage_cap = C.stage_buf.cap;
        if (!pp_finish_expand(run, h_tu_coff, base, C.report.exp_err)) {
            { std::lock_guard<std::mutex> lk(C.pass1_lock); pp_reset_header_caches(vfs); }
            HIP_CHECK(hipMemset(C.hcache_state.ptr, 0, sizeof(uint32_t) * (size_t)C.hcache_buckets * 2u));
            HIP_CHECK(hipMemset(C.hcache_bumps.ptr, 0, sizeof(uint32_t) * 16));
            return false;
        }
    } else {
        if (tr) { hipEventRecord(et_fr); hipEventRecord(et_exp1); }
    }
    if (tr) hipEventRecord(et2);

    uint32_t total_pp_bytes = 0;
    const StSources sources{vfs.d_data, sh.tmpl_pp_buf, hc.buf, d_stage_buf, (const char*)C.counted.ptr};
    if (whole) {
        size_t tb2 = 0;
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tb2, d_cout_len, d_cout_off, total_chunks + 1));
        d_tmp = C.prim_tmp.ensure<uint8_t>(tb2 + 16);
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_tmp, tb2, d_cout_len, d_cout_off, total_chunks + 1));
        HIP_CHECK(hipMemcpy(&total_pp_bytes, d_cout_off + total_chunks, sizeof(uint32_t), hipMemcpyDeviceToHost));
        ts.shared = SharedText{};
    } else total_pp_bytes = share_text(C.shared[C.slot], C.prim_tmp, sources, d_flat_chunks, total_chunks, d_cout_len, d_cout_off, d_stage_off, d_tu_coff, num_tus, ts.shared);

    if (total_pp_bytes + 64u > ts.src_cap) {
        if (ts.d_src) gpu_free(ts.d_src);
        ts.src_cap = total_pp_bytes + (total_pp_bytes >> 3) + 65536u;
        HIP_CHECK(gpu_malloc(&ts.d_src, ts.src_cap));
    }
    ts.src_size = total_pp_bytes;
    C.report.total_chunks = total_chunks;
    C.report.d_text = ts.d_src;
    C.report.shared = ts.shared;

    // Coalesced warp-per-chunk gather into contiguous ts.d_src!
    if (total_chunks > 0) {
        k_pp_gather_chunks<<<sm_cnt * 4u, 128>>>(
            vfs.d_data, sh.tmpl_pp_buf, hc.buf, d_stage_buf,
            d_flat_chunks, d_cout_len, d_cout_off, d_stage_off, total_chunks, (const char*)C.counted.ptr, ts.d_src);
    }
    if (whole) k_pp_fill_tu_offsets<<<(num_tus + 63) / 64, 64>>>(d_tu_coff, d_tu_ccnt, d_cout_off, num_tus, d_tus);
    else finish_shared_text(C.shared[C.slot], ts.d_src, total_pp_bytes, num_tus, ts.shared);

    HIP_CHECK(hipEventRecord(C.e1));
    HIP_CHECK(hipEventSynchronize(C.e1));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, C.e0, C.e1));
    if (tr) {
        float m15 = 0, m2 = 0, m3 = 0, m2_fr = 0, m2_e1 = 0, m2_e2 = 0;
        hipEventElapsedTime(&m15, C.e0, et3);
        hipEventElapsedTime(&m2, et3, et2);
        hipEventElapsedTime(&m2_fr, et3, et_fr);
        hipEventElapsedTime(&m2_e1, et_fr, et_exp1);
        hipEventElapsedTime(&m2_e2, et_exp1, et2);
        hipEventElapsedTime(&m3, et2, C.e1);
        hipEventDestroy(et_fr); hipEventDestroy(et_exp1);
        uint32_t hcs[16] = {};
        HIP_CHECK(hipMemcpy(hcs, d_hcb, sizeof(uint32_t) * 16, hipMemcpyDeviceToHost));
        char slow_path[256] = "?";
        if (hcs[11] < vfs.num_files) {
            VfsFileEntry fe{};
            HIP_CHECK(hipMemcpy(&fe, vfs.d_files + hcs[11], sizeof(fe), hipMemcpyDeviceToHost));
            uint32_t pl = fe.path_len < 255 ? fe.path_len : 255;
            HIP_CHECK(hipMemcpy(slow_path, vfs.d_paths + fe.path_off, pl, hipMemcpyDeviceToHost));
            slow_path[pl] = '\0';
        }
        fprintf(stderr, "[TRACE-PP-SPLIT] Pass0=%.2fms | Pass1=%.2fms | Pass1.5=%.2fms | Pass2=%.2fms[fr=%.2f e1=%.2f e2=%.2f H=%u U=%u D=%u R=%u] | Gather=%.2fms (chunks=%u pp=%uB hit=%u fill=%u raw=%u vfail=%u dovf=%u st3=%u nhdr=%u busy=%u slow=%uKclk@fid=%u:%u(%u->%uB)[%s] buf=%.1fMB deps=%u)\n",
                P.pass0_ms, P.ms, m15, m2, m2_fr, m2_e1, m2_e2, tr_nh, tr_nu, tr_nd, tr_nr, m3, total_chunks, total_pp_bytes,
                hcs[2], hcs[3], hcs[8], hcs[4], hcs[5], hcs[6], hcs[7], hcs[9],
                hcs[10], hcs[11], hcs[14], hcs[12], hcs[13], slow_path,
                hcs[0] / 1048576.0, hcs[1]);
        if (d_p1_prof) {
            uint32_t p1[16] = {};
            HIP_CHECK(hipMemcpy(p1, d_p1_prof, sizeof(p1), hipMemcpyDeviceToHost));
            char p1_path[256] = "?";
            if (p1[1] < vfs.num_files) {
                VfsFileEntry fe{};
                HIP_CHECK(hipMemcpy(&fe, vfs.d_files + p1[1], sizeof(fe), hipMemcpyDeviceToHost));
                uint32_t pl = fe.path_len < 255 ? fe.path_len : 255;
                HIP_CHECK(hipMemcpy(p1_path, vfs.d_paths + fe.path_off, pl, hipMemcpyDeviceToHost));
                p1_path[pl] = '\0';
            }
            char fb_txt[96] = "";
            if (p1[12] > 0 && p1[13] < vfs.data_size && p1[14] > 0) {
                uint32_t fl = p1[14] < 95 ? p1[14] : 95;
                if (p1[13] + fl > vfs.data_size) fl = vfs.data_size - p1[13];
                HIP_CHECK(hipMemcpy(fb_txt, vfs.d_data + p1[13], fl, hipMemcpyDeviceToHost));
                for (uint32_t k = 0; k < fl; k++) if (fb_txt[k] == '\n' || fb_txt[k] == '\r') fb_txt[k] = ' ';
                fb_txt[fl] = '\0';
            }
            uint32_t p1b[4] = {};
            if (C.p1_hdr_bumps.ptr) HIP_CHECK(hipMemcpy(p1b, C.p1_hdr_bumps.ptr, sizeof(p1b), hipMemcpyDeviceToHost));
            fprintf(stderr, "[TRACE-PP-P1] slow_tu=%uKclk@fid=%u[%s] (gap=%uKclk def=%uKclk inc=%uKclk if=%uKclk[dir=%u fb=%u fbKclk=%u maxFb=%uKclk:\"%s\"] dirs=%u gapB=%u chunks=%u p1hdr[hit=%u fill=%u acts=%u])\n",
                    p1[0], p1[1], p1_path, p1[2], p1[3], p1[4], p1[5], p1[9], p1[10], p1[11], p1[12], fb_txt, p1[6], p1[7], p1[8], p1b[2], p1b[3], p1b[0]);
        }
        fflush(stderr);
        hipEventDestroy(et2); hipEventDestroy(et3);
    }
    out_ms = ms + P.pass0_ms + P.ms;
    return true;
}

inline void run_gpu_preprocessor(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    double& out_ms,
    bool whole = false,
    bool pass1_done = false)
{
    if (!pass1_done) pp_run_pass1(vfs, d_tus, num_tus, g_pp_cache.pass1_slot);
    while (!pp_pass2_once(vfs, d_tus, num_tus, ts, out_ms, whole)) pp_run_pass1(vfs, d_tus, num_tus, g_pp_cache.pass1_slot);
}

#undef is_ident_start_ch
#undef is_ident_cont_ch
