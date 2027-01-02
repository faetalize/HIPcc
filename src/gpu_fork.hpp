#pragma once
// Large functions are compiled by many workers at once.
//
// One worker needs about 20,000 clocks for a token, so a function with thousands of them would keep the whole batch
// waiting. Instead, a worker that finds enough statements in a block hands them out as a task: it notes what it knows at
// that point (the variables, open loops and so on), leaves a hole in its code and goes on behind them. Whoever takes the
// task can do the same again with what is inside. In the end, k_fork_join() puts the code of all tasks into the holes.
//
// The value of a large expression can be a task, too, where its type is known without looking at it: an argument, what is
// assigned to a variable, or the operand of a cast. The code of the task leaves the value where all others do.
//
// So can some cases of a `switch`. The jumps to them are elsewhere, behind the whole switch. Their task makes these, too, and
// the worker with the switch leaves one more hole there, FORK_CASES, for them.
//
// This works because the rest of a function hardly depends on what is inside a statement: it can't declare anything for
// the code after it, and the places that it jumps to are filled in later anyway. What does depend on it stays with the
// worker that found it, see find_fork().
#include "gpu_ir.hpp"

static constexpr uint32_t FORK_FUNCTION = 400u; // tokens of a function that is worth it
static constexpr uint32_t FORK_TOKENS   = 220u; // a task gets statements until it has that many
static constexpr uint32_t FORK_LEAST    = 90u;  // and at least that many, or its worker would spend more time on getting started
static constexpr uint32_t FORK_PARTS    = 8u;   // a block that is much larger is first split into about that many parts, which then split themselves
static constexpr uint32_t FORK_VALUE    = 150u; // tokens of a value
static constexpr uint32_t FORK_NONE     = UINT32_MAX;
// How a task ends: as statements, or as a value that is converted to ForkTask::value_tid, by an assignment or a cast
enum : uint8_t { FORK_STATEMENTS = 0, FORK_ASSIGNED, FORK_CAST,
    FORK_CHAIN,                // some `if (cond) statement else` of a chain: see fork_chain()
    FORK_ARMS,                 // statements with cases of the switch around them
    FORK_ROWS,                 // `{ }, { }, ...` of the value of a static array: no code, only data. value_tid is the type of a row
    FORK_CASES, FORK_DEFAULT }; // nothing to do: only a hole for what the task ForkTask::value_tid has made behind its code: the jumps to its cases, or to its `default:`
// A hole is an IR_HOLE, which has the number of the task, and four jumps. They show where a `break`, a `continue`, a
// `return` and the jump to the end of a chain in the task go to: their targets are filled in like those of all others.
static constexpr uint32_t HOLE_OPS = 5u;
// The target of a jump out of a task, to where the jumps of its hole go
enum : uint32_t { FORK_BREAK = 0xFFFFFFF0u, FORK_CONTINUE = 0xFFFFFFF1u, FORK_RETURN = 0xFFFFFFF2u, FORK_END = 0xFFFFFFF3u };

enum : uint32_t { FORK_WAITING = 0u, FORK_DONE = 1u, FORK_FAILED = 2u };

// The code of a task, or of the function itself without its tasks
struct ForkCode {
    uint32_t ir_off, ir_len;
    int32_t  frame_used;
    uint32_t status;            // FORK_*
    uint32_t labels, num_labels; // LabelRec in ForkQueue::mem, and the gotos whose label is somewhere else
    uint32_t gotos, num_gotos;
    int32_t  error;             // why it failed
    uint32_t cases_len, has_default; // behind the ir_len ops: the jumps of a FORK_ARMS to its cases, and then the one to its `default:`
};
struct ForkTask {
    ForkCode code;
    uint32_t root;   // the function: index in ForkQueue::roots
    uint32_t parent; // the task that this one is a part of, FORK_NONE for the function itself
    uint32_t hole;   // where in its code
    uint32_t tok_s, tok_e;
    uint32_t state;  // ForkState in ForkQueue::mem
    uint32_t next;   // the one before it of the same function, FORK_NONE at the end
    uint32_t kind, value_tid;
    uint32_t data_off, data_sec; // of FORK_ROWS: where the first row goes
    uint32_t ready;  // all of the above is written
    uint32_t node;   // for k_fork_join()
    uint32_t made, began, ended; // for HIP_CC_TRACE, in units of 1024 clocks
};
struct ForkRoot {
    ForkCode code;
    uint32_t jid;
    uint32_t last; // task
    uint32_t frame_imm_at;
    uint32_t began, ended;
};
// What a worker knows before the statements that it hands out. Behind it are the tables.
struct ForkState {
    uint32_t ret_tid, fn_tok_s, fn_tok_e;
    int32_t  sret_rbp_off, rsa_rbp_off, va_overflow_off, frame_used, branch_depth;
    uint32_t va_gp_start, va_fp_start;
    uint32_t num_locals, num_ltypedefs, num_tags, block_tags, num_const_locals, num_local_labels, scope_depth;
    uint32_t taken_s, taken_e;
    uint32_t break_base, continue_base; // LoopFrame::local_base of the loop or switch that a `break` or `continue` leaves, or FORK_NONE
    uint8_t  in_switch, has_const_local, has_cleanup, in_value; // in_value: the code around it may have something on the stack, and the IR may be dropped
    uint32_t switch_tid;
    int32_t  switch_slot; // of the value of the switch, for FORK_ARMS
    int32_t  goto_slot;   // FuncCompiler::shared_goto_slot
    uint64_t addr_taken[4];
};
struct ForkQueue {
    ForkTask* tasks;
    ForkRoot* roots;
    uint4*    mem;
    uint32_t* ctl;
    uint32_t  max_tasks, max_roots, max_mem;
    uint32_t  function = FORK_FUNCTION, tokens = FORK_TOKENS, least = FORK_LEAST, value = FORK_VALUE; // HIP_CC_TASK_TOKENS makes them small, to test this with small programs
};
enum : uint32_t { FQ_TASKS = 0u, FQ_TAKEN, FQ_ROOTS, FQ_MEM, FQ_BUSY, FQ_FAILED, FQ_SIZE = 16u }; // FQ_BUSY: workers that may still hand out tasks

struct LabelRec {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t code_pos;
    uint32_t inline_id;
};

struct GotoPatch {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t jmp_disp_at;
    uint32_t inline_id;
};

// Room in ForkQueue::mem, or FORK_NONE.
__device__ __forceinline__ uint32_t fork_alloc(const ForkQueue& q, uint32_t bytes) {
    const uint32_t n = (bytes + 15u) / 16u, at = atomicAdd(q.ctl + FQ_MEM, n);
    return at + n <= q.max_mem && at + n >= at ? at : FORK_NONE;
}
// Copies n bytes, a multiple of 8, four words at a time so that the loads don't wait for each other.
__device__ __forceinline__ void fork_copy(void* dst, const void* src, uint32_t n) {
    uint2* d = (uint2*)dst;
    const uint2* s = (const uint2*)src;
    n /= 8u;
    uint32_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        const uint2 a = s[i], b = s[i + 1u], c = s[i + 2u], e = s[i + 3u], f = s[i + 4u], g = s[i + 5u], h = s[i + 6u], j = s[i + 7u];
        d[i] = a; d[i + 1u] = b; d[i + 2u] = c; d[i + 3u] = e; d[i + 4u] = f; d[i + 5u] = g; d[i + 6u] = h; d[i + 7u] = j;
    }
    for (; i < n; i++) d[i] = s[i];
}
__device__ __forceinline__ uint32_t fork_round(uint32_t bytes) { return (bytes + 7u) & ~7u; }

// Reads the kinds of tokens, 16 at once, and keeps them. One worker walks over all of a large function before others can
// help, and each read takes hundreds of clocks, however much it gets.
struct TokenWalk {
    const uint8_t* kinds;
    uintptr_t at = 0u; // where `low` and `high` are from
    uint64_t low = 0ull, high = 0ull;
    __device__ __forceinline__ explicit TokenWalk(const uint8_t* k) : kinds(k) {}
    __device__ __forceinline__ uint32_t load(uint32_t p) { // returns the place of token p in the 16
        const uintptr_t a = (uintptr_t)(kinds + p), from = a & ~(uintptr_t)15u;
        if (from != at) {
            const ulonglong2 x = __ldg((const ulonglong2*)from);
            at = from; low = x.x; high = x.y;
        }
        return (uint32_t)(a - from);
    }
    __device__ __forceinline__ uint8_t operator[](uint32_t p) {
        const uint32_t i = load(p);
        return (uint8_t)((i < 8u ? low : high) >> (8u * (i & 7u)));
    }
    // The first token of one of these kinds in [p, e), or e
    template <class... Kinds>
    __device__ __forceinline__ uint32_t find(uint32_t p, uint32_t e, Kinds... wanted) {
        constexpr uint64_t ONES = 0x0101010101010101ull, HIGH = ONES << 7;
        while (p < e) {
            const uint32_t i = load(p), skip = i & 7u;
            const uint64_t eight = i < 8u ? low : high, before = (1ull << (8u * skip)) - 1ull;
            uint64_t hits = 0ull; // the lowest bit is right, the ones above it may not be
            ((hits |= [&](uint64_t x) { x |= before; return (x - ONES) & ~x & HIGH; }(eight ^ ONES * (uint8_t)wanted)), ...);
            if (hits) { p += ((uint32_t)__ffsll((long long)hits) - 1u) / 8u - skip; return p < e ? p : e; }
            p += 8u - skip;
        }
        return e;
    }
};

__device__ __forceinline__ bool fork_maybe_declaration(
    TokenWalk& kinds, uint32_t p, uint32_t be)
{
    uint8_t k = kinds[p];
    switch (k) {
        case TK_AUTO: case TK_BOOL: case TK_CHAR_KW: case TK_COMPLEX:
        case TK_CONST: case TK_DOUBLE: case TK_ENUM: case TK_EXTERN:
        case TK_FLOAT_KW: case TK_INLINE: case TK_INT_KW: case TK_LONG:
        case TK_REGISTER: case TK_RESTRICT: case TK_SHORT: case TK_SIGNED:
        case TK_STATIC: case TK_STRUCT: case TK_TYPEDEF: case TK_UNION:
        case TK_UNSIGNED: case TK_VOID: case TK_VOLATILE:
        case TK_ATTRIBUTE: case TK_EXTENSION: case TK_TYPEOF:
        case TK_ALIGNAS: case TK_NORETURN: case TK_THREAD:
        case TK_BUILTIN_VA_LIST: case TK_AUTO_TYPE:
            return true;
        case TK_IDENT:
            if (p + 1u < be) {
                uint8_t k1 = kinds[p + 1u];
                if (k1 == TK_IDENT || k1 == TK_STAR || k1 == TK_CONST ||
                    k1 == TK_VOLATILE || k1 == TK_RESTRICT || k1 == TK_ATTRIBUTE) {
                    return true;
                }
            }
            return false;
        default:
            return false;
    }
}

// Moves p behind the statement that starts there. False if that isn't clear. A loop, not a function that calls itself: a call
// saves registers in slow memory, which took 6,000 clocks for each statement of a large function.
__device__ __forceinline__ bool fork_skip_statement(
    TokenWalk& kinds,
    const uint32_t* __restrict__ match,
    uint32_t& p, uint32_t be)
{
    uint32_t open = 0u, depth = 0u; // the `if` (0) and `do` (1) around the statement, the innermost in the lowest bit
    auto skip_parens = [&]() {
        if (p >= be || kinds[p] != TK_LPAREN) return false;
        const uint32_t m = __ldg(match + p);
        if (m == UINT32_MAX || m >= be) return false;
        p = m + 1u;
        return true;
    };
    for (;;) {
        while (p + 1u < be && kinds[p] == TK_IDENT && kinds[p + 1u] == TK_COLON) p += 2u; // labels
        if (p >= be) return false;
        const uint8_t k = kinds[p];
        if (k == TK_IF || k == TK_DO) {
            p++;
            if (depth == 32u || (k == TK_IF && !skip_parens())) return false;
            open = open << 1 | (k == TK_DO ? 1u : 0u);
            depth++;
            continue;
        }
        if (k == TK_WHILE || k == TK_FOR || k == TK_SWITCH) {
            p++;
            if (!skip_parens()) return false;
            continue;
        }
        if (k == TK_LBRACE) {
            const uint32_t m = __ldg(match + p);
            if (m == UINT32_MAX || m >= be) return false;
            p = m + 1u;
        } else for (;;) { // up to the `;`
            p = kinds.find(p, be, TK_SEMI, TK_LPAREN, TK_LBRACE, TK_LBRACK, TK_RBRACE);
            if (p >= be) return false;
            const uint8_t t = kinds[p];
            if (t == TK_RBRACE) return false;
            if (t == TK_SEMI) { p++; break; }
            const uint32_t m = __ldg(match + p);
            if (m == UINT32_MAX || m >= be) return false;
            p = m + 1u;
        }
        // It may end the statements around it, too.
        bool has_else = false;
        while (depth > 0u && !has_else) {
            const bool is_do = (open & 1u) != 0u;
            open >>= 1;
            depth--;
            if (!is_do) { has_else = p < be && kinds[p] == TK_ELSE; continue; }
            if (p >= be || kinds[p] != TK_WHILE) return false;
            p++;
            if (!skip_parens()) return false;
            if (p < be && kinds[p] == TK_SEMI) p++;
        }
        if (!has_else) return true;
        p++;
    }
}
