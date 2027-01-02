#pragma once
#define IR_FLOW_HELPERS_ONLY
#include "gpu_ir_flow.hpp"

// ============================================================
// The optimizer for -O1: all ops of several functions at once
// ============================================================
// It copies functions into their callers, finds out which code can never run, and removes that and what nobody needs. Linux only links after
// that. A group of 256 lanes takes a bundle of small functions, or a large one, and does one step after the other for all of its ops.
// Every step is a question that each op answers alone, so a function with thousands of ops takes little longer than a small one. The
// steps, see FX_STEPS and k_ir_flat:
//
//   1. fx_size, fx_calls, fx_copy: calls become copies of what they call. A sum over all ops tells where each one goes.
//   2. fx_targets, fx_blocks, fx_reach_*: what can run at all. fx_live: which registers are still read.
//   3. fx_defs: for each operand, the op that made it, within a block and through labels that only one place goes to.
//   4. fx_values: the value of each op, if it is a number or the address of a part of the frame, from those of its operands, until nothing
//      changes. fx_enter to fx_link: a variable has a value if all stores to it store the same.
//   5. fx_escapes: which parts of the frame can be used through an address that got out of sight. If there are new ones, the
//      values are found again without them. The result holds because it does not contradict itself.
//   6. fx_decide, and fx_question to fx_answer: conditional jumps that always or never jump. If there are any, back to 2.
//   7. fx_need: what is needed for what a function does. fx_pack leaves out the rest.
//
// A part of the frame can be used for something new later, above all by the next copied function. IR_FRESH marks where: a
// variable is known by the last such op in front of it that covers it, and its place there.

// The value of an op: any, a constant, an address of the frame (the IR_LEA that made it << 32 | the distance from it), an address that is
// not 0, or of a comparison: which conditions are known << 16 | which of them hold
enum : uint32_t { FXV_ANY, FXV_CONST, FXV_FRAME, FXV_NOT_0, FXV_FLAGS };
struct alignas(16) FxV { uint64_t v; uint32_t k, unused; };
// The ops that made the operands r1, r2, and the third one or the flags. src: of a load or pop, the op that made what it gets
struct alignas(16) FxRef { uint32_t a, b, c, src; };
// Ops find values at the same time. The value comes first, but it can be seen last: FX_NOT_YET stands there until then.
static constexpr uint64_t FX_NOT_YET = 0x9D5BC1E7A3F2684Dull;
static constexpr uint32_t FX_NO = UINT32_MAX, FX_LABEL = UINT32_MAX - 1u, FX_FAR = UINT32_MAX - 2u; // instead of an op: none, at a label with several ways to it, too far
static constexpr uint32_t FX_LOOK = 2048u;   // how far to look for an op
struct FxFacts { uint32_t no, has_asm, copies, args, works, returns; }; // of a function, for its callers
enum : uint32_t { FXF_KEEP = 1u, FXF_FRAME = 2u, FXF_FAR = 4u, FXF_NO_COPY = 8u, FXF_EDGE = 16u, FXF_NO_ROOM = 32u }; // of a function: stays as it is; its frame pointer gets out of sight; an op was too far; gets no copies; has an IR_ASM_EDGE; the arena is full

struct FxFunc { uint32_t job, from, n, start, end, extra, copies, flags, env, gives; }; // from: its ops in the arena. gives: registers that its caller reads. start, end: here. extra: of the frame, for copies
struct FxCall { uint32_t op, code, to, end, args_at, args, copy, first, begins, ends; };

struct Fx {
    IrOp* ops; uint32_t* func; uint32_t n; FxFunc* funcs; uint32_t num_funcs;
    uint8_t *target, *need;             // is jumped to; is needed
    uint32_t *ways, *only;              // how many ways lead to a label, and the earliest jump
    FxRef* ref; FxV* val;               // both have an entry more at n, for an operand that is not known
    uint32_t *touch, *sure, *reads;     // registers that an op may write, writes for sure, and reads; bit 31 of `reads`: it does nothing else than to write registers
    uint32_t *inst;                     // of ops that use the frame: which IR_FRESH it belongs to
    uint32_t *block, *block_at, *live;  // number of the block of each op; first op of each block; registers read after its start
    uint32_t *writes, *link; uint32_t blocks; // registers that a block may write; see fx_reach_link
    uint32_t *fresh; uint32_t num_fresh; struct FxRange* range; // see fx_instance
    uint8_t* escaped; uint32_t* same;   // of IR_LEA. The second one: see fx_meet
    // the variables: a table by IR_FRESH and place
    uint64_t* key; uint32_t *state, *vote, *wanted; uint32_t mask;
    uint32_t *cell, *entry;             // where each op is in there
    uint32_t *changed, *full, *entered;
};

__device__ __forceinline__ bool fx_ends(uint8_t op) { return op == IR_JMP || op == IR_RET || op == IR_UD2 || op == IR_NORETURN; }
__device__ __forceinline__ uint32_t fx_to(const Fx& x, uint32_t p) { const FxFunc& f = x.funcs[x.func[p]]; return f.start + std::min((uint32_t)x.ops[p].imm, f.end - f.start - 1u); } // of a branch

__device__ __forceinline__ void fx_becomes(const Fx& x, uint32_t p, const IrOp& o) { x.ops[p] = o; x.touch[p] = x.sure[p] = x.reads[p] = 0u; } // a jump that always jumps, or nothing

// ---- 1. Copies of what is called
__device__ __forceinline__ void fx_list(const uint32_t* d_order, uint32_t num, const FuncJob* d_jobs, const TuEnv* d_envs, const IrFuncMeta* d_meta, const IrOp* arena, FxFunc* funcs, uint32_t* len, uint32_t p) {
    const uint32_t f = p;
    if (f >= num) return;
    const uint32_t j = d_order[f];
    const bool none = (d_jobs[j].func_flags & 512u) || d_jobs[j].error_code != 0; // a copy has no IR of its own
    FxFunc x{};
    x.job = j; x.from = d_meta[j].ir_off; x.n = none ? 0u : d_meta[j].ir_len; x.env = d_jobs[j].tu_id;
    if (x.n < 5u || arena[x.from + 2u].op != IR_PROLOGUE_SUB_RSP) x.flags = FXF_NO_COPY;
    // An address that is left in one of the other registers does not get out.
    x.gives = 1u << RAX | 1u << RDX | 1u << RSI | 1u << RDI; // the last two for ms_abi. See also fx_touch
    const TuEnv& env = d_envs[x.env];
    if (d_jobs[j].sym_id < env.num_syms) {
        const TypeRec& t = env.types[env.syms[d_jobs[j].sym_id].type_id];
        if (t.kind == TY_FUNC && !ty_is_ms_abi(t)) { const TypeRec& r = env.types[t.base]; x.gives = r.kind == TY_VOID ? 0u : r.size <= 8u ? 1u << RAX : 1u << RAX | 1u << RDX; }
    }
    funcs[f] = x; len[f] = x.n;
}
__device__ __forceinline__ uint32_t fx_search(const uint32_t* start, uint32_t n, uint32_t p) { // the last one that starts at or before p
    uint32_t lo = 0u, hi = n;
    while (hi - lo > 1u) { const uint32_t m = (lo + hi) >> 1; if (start[m] <= p) lo = m; else hi = m; }
    return lo;
}
struct FxCopyArgs {
    const char* d_src; FuncJob* d_jobs; const TuEnv* d_envs; const IrOp* arena; const IrFuncMeta* d_meta; const uint32_t* d_icf_canon; const IrInfo* d_info;
    uint32_t total_funcs; bool copy_calls;
};
// A kernel that never ends takes the whole desktop with it, so every loop that waits for something ends after this time, and the host
// reports an error. One batch takes a hundredth of it.
static constexpr uint32_t FX_PATIENCE = 200000000u; // of wall_clock64(), 100 MHz: 2 s
__device__ __forceinline__ bool fx_too_long(uint64_t start) { return wall_clock64() - start > FX_PATIENCE; }
// Waits until all functions that op p could copy are done. They come earlier in the order, so they are in work.
__device__ __forceinline__ void fx_wait(const FxCopyArgs& c, const FxFunc* funcs, uint32_t num, const uint32_t* start, uint64_t since, uint32_t p) {
    const uint32_t f = fx_search(start, num, p);
    const FxFunc& x = funcs[f];
    const IrOp& o = c.arena[x.from + p - start[f]];
    if (o.op != IR_CALL_SYM || !c.copy_calls) return;
    const IrCallees callees{c.d_jobs, c.d_envs[x.env], c.d_info, c.d_meta, c.arena, c.d_icf_canon, c.total_funcs, x.job};
    uint32_t code;
    if (!callees.candidate(o.imm, code) || c.d_info[code].level >= c.d_info[x.job].level) return;
    while (!*(volatile uint32_t*)&c.d_info[code].done && !fx_too_long(since)) __nanosleep(1024u);
}
// size: how many ops each op becomes. what: the job to copy; bit 31: the call only goes
__device__ __forceinline__ void fx_size(const FxCopyArgs& c, FxFunc* funcs, uint32_t num, const uint32_t* start, uint32_t total, uint32_t* func, uint32_t* size, uint32_t* what, uint32_t* copies, uint32_t p) {
    if (p > total) return;
    if (p == total) { size[p] = 0u; copies[p] = 0u; return; }
    const uint32_t f = fx_search(start, num, p), i = p - start[f];
    FxFunc& x = funcs[f];
    const IrOp* ops = c.arena + x.from;
    const uint8_t op = ops[i].op;
    func[p] = f; size[p] = 1u; what[p] = FX_NO; copies[p] = 0u;
    if (op == IR_CLABEL || op == IR_INLINE_ASM) atomicMax(&x.copies, 1u + ir_copy(ops[i]));
    if (op != IR_CALL_SYM || !c.copy_calls || (x.flags & FXF_NO_COPY)) return;
    const IrCallees callees{c.d_jobs, c.d_envs[x.env], c.d_info, c.d_meta, c.arena, c.d_icf_canon, c.total_funcs, x.job};
    bool idle; IrCallSite site;
    const uint32_t code = callees.at(ops, x.n, i, idle, site);
    if (code == UINT32_MAX) return;
    what[p] = code | (idle ? 0x80000000u : 0u);
    if (idle) return;
    size[p] = c.d_meta[code].ir_len; copies[p] = c.d_info[code].copies;
    atomicMax(&x.extra, ir_frame_size(c.arena + c.d_meta[code].ir_off) + site.args);
}
// Functions that would become too large get no copies.
__device__ __forceinline__ void fx_check(FxFunc* funcs, uint32_t num, const uint32_t* start, const uint32_t* at, const uint32_t* copies_at, uint32_t* again, uint32_t p) {
    const uint32_t f = p;
    if (f >= num) return;
    FxFunc& x = funcs[f];
    x.start = at[start[f]]; x.end = at[start[f + 1u]];
    const uint32_t copies = copies_at[start[f + 1u]] - copies_at[start[f]];
    if (x.end - x.start > x.n && (x.end - x.start > INLINE_MAX_CALLER || std::max(x.copies, 1u) + copies > IR_MAX_COPIES)) { x.flags |= FXF_NO_COPY; x.extra = 0u; *again = 1u; }
}
__device__ __forceinline__ void fx_calls(const FxCopyArgs& c, const FxFunc* funcs, const uint32_t* start, uint32_t total, const uint32_t* func, const uint32_t* what, const uint32_t* at, const uint32_t* copies_at, FxCall* calls, uint32_t* num_calls, uint32_t* which, uint32_t p) {
    if (p >= total || what[p] == FX_NO) return;
    const FxFunc& x = funcs[func[p]];
    const uint32_t s = start[func[p]];
    const IrOp* ops = c.arena + x.from;
    const IrCallees callees{c.d_jobs, c.d_envs[x.env], c.d_info, c.d_meta, c.arena, c.d_icf_canon, c.total_funcs, x.job};
    bool idle; IrCallSite site;
    callees.at(ops, x.n, p - s, idle, site);
    const uint32_t code = what[p] & 0x7FFFFFFFu, k = atomicAdd(num_calls, 1u);
    const int32_t args_at = idle ? 0 : -((int32_t)ir_frame_size(ops) + (int32_t)ir_frame_size(c.arena + c.d_meta[code].ir_off) + (int32_t)site.args);
    calls[k] = {p, what[p], at[p], at[p + 1u], (uint32_t)args_at, site.args, std::max(x.copies, 1u) + copies_at[p] - copies_at[s], s + site.first, site.begins, site.ends};
    which[p] = k;
}
// Writes op p of the result.
__device__ __forceinline__ void fx_copy(const FxCopyArgs& c, const Fx& x, const uint32_t* start, uint32_t total, const uint32_t* func, const uint32_t* what, const uint32_t* at, const FxCall* calls, const uint32_t* which, uint32_t p) {
    if (p >= x.n) return;
    const uint32_t from = fx_search(at, total, p), f = func[from], i = from - start[f];
    const FxFunc& fn = x.funcs[f];
    const IrOp* ops = c.arena + fn.from;
    x.func[p] = f;
    if (what[from] == FX_NO || (what[from] >> 31)) {
        IrOp o = ops[i];
        if (ir_is_branch(o.op)) o.imm = at[start[f] + std::min((uint32_t)o.imm, fn.n - 1u)] - fn.start;
        if (i == 2u && fn.end - fn.start != fn.n) o.imm = (uint64_t)ir_frame_size(ops) + fn.extra;
        x.ops[p] = o;
        return;
    }
    const FxCall& call = calls[which[from]];
    const uint32_t k = p - call.to, code = call.code;
    const int32_t below = (int32_t)ir_frame_size(ops), args_at = (int32_t)call.args_at;
    IrOp o = c.arena[c.d_meta[code].ir_off + k];
    if (k == 2u) o = {IR_FRESH, 0, 0, 0, (uint32_t)o.imm, (uint64_t)(-(int64_t)below - (int64_t)o.imm)};
    else if (k < 2u || o.op == IR_LEAVE) o = {IR_NOP, 0, 0, 0, 0, 0};
    else if (o.op == IR_RET) o = {IR_JMP, 0, 0, 0, 0, call.end - fn.start};
    else if (ir_is_branch(o.op)) o.imm += call.to - fn.start;
    else if (ir_is_frame_load(o) || ir_is_frame_store(o) || o.op == IR_FRESH || (o.op == IR_LEA && o.r2 == RBP)) {
        const int64_t d = (int64_t)o.imm;
        o.imm = (uint64_t)(d >= 16 ? args_at + d - 16 : d - below); // 16: behind the saved RBP and the return address
    }
    if (o.op == IR_CLABEL || o.op == IR_INLINE_ASM) ir_set_copy(o, call.copy + ir_copy(o));
    if (c.d_jobs[code].tu_id != fn.env && ir_refs_sym(o.op, o.r2)) { // shared with another file
        const int32_t s = icf_remap_sym(c.d_envs[c.d_jobs[code].tu_id], c.d_envs[fn.env], c.d_src, (uint32_t)o.imm);
        if (s >= 0) o.imm = (uint32_t)s;
    }
    x.ops[p] = o;
}
// What was around the calls: the arguments on the stack now go to the frame.
__device__ __forceinline__ void fx_around(const Fx& x, const FxCall* calls, uint32_t num, const uint32_t* at, uint8_t* d_icf_ok, uint32_t p) {
    const uint32_t k = p;
    if (k >= num) return;
    const FxCall& c = calls[k];
    const IrOp none = {IR_NOP, 0, 0, 0, 0, 0};
    for (uint32_t i = 0; i < c.begins; i++) x.ops[at[c.first + i]] = none;
    for (uint32_t i = 0; i < c.ends; i++) x.ops[c.end + i] = none;
    if (c.code >> 31) { x.ops[c.to] = none; return; }
    if (d_icf_ok) { uint8_t& ok = d_icf_ok[x.funcs[x.func[c.to]].job]; if (ok == 1u) ok = 2u; } // the copies can refer to symbols that differ between the files
    if (!c.args) return;
    const int32_t args_at = (int32_t)c.args_at;
    x.ops[at[c.first]] = {IR_FRESH, 0, 0, 0, c.args, (uint64_t)(int64_t)args_at};
    for (uint32_t i = c.first + c.begins; i < c.op; i++) {
        IrOp& o = x.ops[at[i]];
        if (o.op == IR_MOV_MR64 && o.r1 == RSP) { o.r1 = RBP; o.imm = (uint64_t)((int64_t)o.imm + args_at); }
        if (o.op == IR_LEA && o.r2 == RSP) { o.r2 = RBP; o.aux = c.args - (uint32_t)o.imm; o.imm = (uint64_t)((int64_t)o.imm + args_at); }
    }
}

// ---- 2. What can run
__device__ __forceinline__ void fx_clear(const Fx& x, uint32_t p) { if (p < x.n) { x.target[p] = 0u; x.ways[p] = 0u; x.only[p] = FX_NO; } }
__device__ __forceinline__ void fx_targets(const Fx& x, uint32_t p) {
    if (p < x.n && ir_is_branch(x.ops[p].op)) { const uint32_t to = fx_to(x, p); x.target[to] = 1u; atomicAdd(&x.ways[to], 1u); atomicMin(&x.only[to], p); }
}
// Does a block start here? None is longer than 64 ops, so that no lane has much more to do than the others.
__device__ __forceinline__ void fx_blocks(const Fx& x, uint32_t* starts, uint32_t p) {
    if (p > x.n) return;
    if (p == x.n) { starts[p] = 0u; return; }
    const FxFunc& f = x.funcs[x.func[p]];
    const uint8_t before = p > f.start ? x.ops[p - 1u].op : (uint8_t)IR_RET;
    if (x.target[p] && !fx_ends(before)) { atomicAdd(&x.ways[p], 1u); }
    starts[p] = p == f.start || (p & 63u) == 0u || x.target[p] || fx_ends(before) || ir_is_branch(before);
}
__device__ __forceinline__ void fx_block_at(const Fx& x, const uint32_t* starts, uint32_t p) { // x.block: the sums of `starts`
    if (p < x.n && starts[p]) x.block_at[x.block[p]] = p;
}
__device__ __forceinline__ uint32_t fx_block_of(const Fx& x, uint32_t p) { return x.block[p + 1u] - 1u; } // x.block has one more
// Which blocks can run: 1 in `live`, until fx_live_first. A block can run if one that leads to it can. Most ways lead forward, so each
// block first looks at the earliest one that leads to it, then at that one's, and so on, twice as far each time: fx_reach_link.
__device__ __forceinline__ bool fx_goes_on(const Fx& x, uint32_t b) { // to the next block
    const uint32_t next = b + 1u < x.blocks ? x.block_at[b + 1u] : x.n;
    return next < x.n && !fx_ends(x.ops[next - 1u].op) && x.func[next] == x.func[next - 1u];
}
__device__ __forceinline__ void fx_reach_first(const Fx& x, uint32_t b) {
    const uint32_t at = x.block_at[b];
    if (at == x.funcs[x.func[at]].start) { x.link[b] = b; x.live[b] = 1u; return; }
    x.live[b] = 0u;
    x.link[b] = fx_goes_on(x, b - 1u) ? b - 1u : b;
}
__device__ __forceinline__ void fx_reach_jumps(const Fx& x, uint32_t b) { // of blocks that nothing goes on to
    const uint32_t e = (b + 1u < x.blocks ? x.block_at[b + 1u] : x.n) - 1u;
    if (!ir_is_branch(x.ops[e].op)) return;
    const uint32_t to = fx_block_of(x, fx_to(x, e));
    if (!x.live[to] && (to == 0u || !fx_goes_on(x, to - 1u))) atomicMin(&x.link[to], b); // a link to itself counts as none: the only way there can come from behind
}
__device__ __forceinline__ void fx_reach_link(const Fx& x, uint32_t b) {
    const uint32_t l = *(volatile uint32_t*)&x.link[b];
    if (*(volatile uint32_t*)&x.live[b]) return;
    if (*(volatile uint32_t*)&x.live[l]) { x.live[b] = 1u; *x.changed = 1u; return; }
    const uint32_t m = *(volatile uint32_t*)&x.link[l];
    if (m != l) { x.link[b] = m; *x.changed = 1u; }
}
__device__ __forceinline__ void fx_reach_on(const Fx& x, uint32_t b) {
    if (!*(volatile uint32_t*)&x.live[b]) return;
    const uint32_t e = (b + 1u < x.blocks ? x.block_at[b + 1u] : x.n) - 1u;
    if (fx_goes_on(x, b) && !*(volatile uint32_t*)&x.live[b + 1u]) { x.live[b + 1u] = 1u; *x.changed = 1u; }
    if (ir_is_branch(x.ops[e].op)) { const uint32_t to = fx_block_of(x, fx_to(x, e)); if (!*(volatile uint32_t*)&x.live[to]) { x.live[to] = 1u; *x.changed = 1u; } }
}
__device__ __forceinline__ void fx_unreached(const Fx& x, uint32_t p) {
    if (p >= x.n || x.ops[p].op == IR_NOP || x.live[fx_block_of(x, p)] || (x.funcs[x.func[p]].flags & FXF_KEEP)) return;
    if (x.ops[p].op == IR_NORETURN && x.ops[p].aux) return;
    fx_becomes(x, p, {IR_NORETURN, 0, 0, 0, 1u, 0}); // so that nothing seems to go on from here. fx_gap removes it
    *x.changed = 1u;
}

// ---- 3. Where operands come from
// What an op reads and writes for sure. fx_touched: what it may write
__device__ __forceinline__ FlowPass::Effect fx_effect(const IrOp& o) {
    switch (o.op) {
        case IR_JMP: case IR_ASM_EDGE: case IR_UD2: case IR_NORETURN: case IR_LEAVE: return {0u, 0u, false};
        case IR_JCC: return {FlowPass::FLAGS, 0u, false};
        case IR_RET: return {0u, 0u, false}; // see fx_returns()
        default: break;
    }
    FlowPass::Effect e = FlowPass::effect(o);
    if (o.op >= IR_SHL_CL64 && o.op <= IR_SAR_I64) e.writes &= ~FlowPass::FLAGS; // by 0 it keeps the flags
    if (o.op == IR_CALL_SYM || (o.op == IR_CALL_R64 && o.r1 != R10)) e.reads &= ~(1u << R10); // only nested functions get something there. To look for it takes long
    return e;
}
static constexpr uint32_t FX_REGS = FlowPass::EVERY & ~(1u << RSP | 1u << RBP), FX_DROP = 1u << 31; // the registers that are followed, and the flags
// The last op before p that may write to one of these registers
__device__ __forceinline__ uint32_t fx_def(const Fx& x, uint32_t p, uint32_t regs) {
    const uint32_t start = x.funcs[x.func[p]].start;
    for (uint32_t looked = 0u, b = fx_block_of(x, p); looked < FX_LOOK; looked++) {
        const uint32_t first = x.block_at[b];
        if (x.writes[b] & regs) while (p > first && looked < FX_LOOK) { p--; if (x.touch[p] & regs) return p; if (x.ops[p].op != IR_NOP) looked++; }
        if (p > first && looked >= FX_LOOK) break;
        p = first;
        if (x.target[p]) {
            if (x.ways[p] != 1u) return FX_LABEL;
            if (p == start || fx_ends(x.ops[p - 1u].op)) { // comes from the only jump to it, which writes nothing
                p = x.only[p];
                if (p == FX_NO) return FX_NO;
                b = fx_block_of(x, p);
                continue;
            }
        }
        if (p == start) return FX_NO;
        if (fx_ends(x.ops[p - 1u].op)) return FX_NO; // nothing gets here
        b--;
        if (x.touch[p - 1u] & regs) return p - 1u;
        p--;
    }
    return FX_FAR;
}
// Calls `what` for each op that register `r` can come from, of what op p reads, or behind op p if `after`. False if that is too far.
template <class F> __device__ __forceinline__ bool fx_each_def(const Fx& x, uint32_t p, uint32_t r, bool after, F what) {
    uint32_t d;
    if (after) d = x.touch[p] & r ? p : fx_def(x, p, r);
    else d = r == 1u << (x.ops[p].r1 & 15u) ? x.ref[p].a : r == 1u << (x.ops[p].r2 & 15u) ? x.ref[p].b : r == FlowPass::FLAGS || (r == 1u << RCX && x.ops[p].op >= IR_SHL_CL64 && x.ops[p].op <= IR_SAR_CL32) ? x.ref[p].c : fx_def(x, p, r); // see fx_defs
    for (uint32_t k = 0; d < FX_FAR; k++) {
        if (k == 64u) return false;
        what(d, k);
        if (x.sure[d] & r) return true;
        d = fx_def(x, d, r); // asm may have left it alone
    }
    return d != FX_FAR;
}
__device__ __forceinline__ bool fx_moves_rsp(const IrOp& o) { return o.r1 == RSP && (o.op == IR_MOV_RM64 || o.op == IR_MOV_RR64 || o.op == IR_AND_RI64 || o.op == IR_ADD_RI64 || o.op == IR_SUB_RI64 || o.op == IR_SUB_RR64); }
// The push that belongs to the pop at p. All ways to an op have the same things on the stack, so one of them is enough: the code in front of it,
// or if nothing goes on from there, as behind the first half of `a ? b : c`, the earliest jump to it.
__device__ __forceinline__ uint32_t fx_push_of(const Fx& x, uint32_t p) {
    const uint32_t start = x.funcs[x.func[p]].start;
    uint32_t inner = 0u, sites = 0u;
    for (uint32_t looked = 0u; p > start && looked < 4096u; looked++) {
        if (x.target[p] && x.only[p] < p && fx_ends(x.ops[p - 1u].op)) p = x.only[p];
        const IrOp& o = x.ops[--p];
        if (o.op == IR_NOP) continue;
        if (o.op == IR_MOV_RM64 && o.r1 == RSP) { if (o.r2 != RSP) return FX_NO; sites++; continue; } // the end of a call
        if (sites) { if (o.op == IR_MOV_RR64 && o.r1 == R11 && o.r2 == RSP) sites--; continue; }
        if (fx_moves_rsp(o)) return FX_NO;
        if (o.op == IR_POP) inner++;
        else if (o.op == IR_PUSH) { if (!inner) return p; inner--; }
    }
    return FX_NO;
}
__device__ __forceinline__ void fx_too_far(const Fx& x, uint32_t p) { // the function stays as it is
    FxFunc& f = x.funcs[x.func[p]];
    if (!(f.flags & FXF_FAR)) { atomicOr(&f.flags, FXF_FAR); *x.changed = 1u; }
}
// A load of what was pushed last, which stays there
__device__ __forceinline__ bool fx_peeks(const IrOp& o) { return ir_is_load(o.op) && o.r2 == RSP && o.r1 != RSP && o.op != IR_MOVSD_XM && o.op != IR_MOVSS_XM; }
__device__ __forceinline__ bool fx_loads(const IrOp& o) { return ir_is_load(o.op) && !(o.flags & 0x30u); }
__device__ __forceinline__ bool fx_stores(const IrOp& o) { return ir_is_store(o.op) && !(o.flags & 0x30u); }
__device__ __forceinline__ void fx_touch(const Fx& x, const TuEnv* d_envs, uint32_t p) { // and what is special about a function
    if (p >= x.n) return;
    const IrOp o = x.ops[p];
    const FlowPass::Effect e = fx_effect(o);
    const bool any = o.op == IR_INLINE_ASM || o.op == IR_RAW_BYTES || o.op == IR_CODE_BYTES || o.op == IR_TLS_ADDR || e.reads == FlowPass::EVERY;
    x.touch[p] = any ? FX_REGS : o.op >= IR_SHL_CL64 && o.op <= IR_SAR_I64 ? e.writes | FlowPass::FLAGS : e.writes;
    x.sure[p] = e.writes;
    x.reads[p] = (e.reads & FX_REGS) | (e.drop ? FX_DROP : 0u);
    x.inst[p] = FX_NO;
    FxFunc& f = x.funcs[x.func[p]];
    uint32_t flags = 0u;
    if (o.op == IR_CALL_SYM && o.imm < d_envs[f.env].num_syms && ir_returns_twice(d_envs[f.env].syms[o.imm].name_hash)) flags |= FXF_KEEP; // setjmp() returns with the registers and slots of another time
    // __builtin_return_address() only reads behind the frame.
    const IrOp& next = x.ops[std::min(p + 1u, x.n - 1u)];
    const bool reads_return = o.op == IR_MOV_RR64 && o.r2 == RBP && next.op == IR_MOV_RM64 && next.r1 == o.r1 && next.r2 == o.r1 && (int64_t)next.imm > 0;
    if (p >= f.start + 3u && !reads_return && ((o.op == IR_PUSH && o.r1 == RBP) || (o.op == IR_MOV_RR64 && o.r2 == RBP) || ((o.op == IR_ADD_RR64 || o.op == IR_SUB_RR64) && o.r2 == RBP) || (ir_is_store(o.op) && o.r2 == RBP && o.op != IR_MOVSD_MX && o.op != IR_MOVSS_MX))) flags |= FXF_FRAME;
    if (flags & ~f.flags) atomicOr(&f.flags, flags);
    // Only what asm did to these is ever restored: then the caller reads them, too.
    if (const uint32_t kept = e.writes & (1u << RBX | 0xF000u)) atomicOr(&f.gives, kept);
}
__device__ __forceinline__ void fx_returns(const Fx& x, uint32_t p) { if (x.ops[p].op == IR_RET) x.reads[p] = x.funcs[x.func[p]].gives & FX_REGS; }
__device__ __forceinline__ void fx_defs(const Fx& x, uint32_t p) {
    if (p >= x.n) return;
    const IrOp o = x.ops[p];
    x.ref[p] = {FX_NO, FX_NO, FX_NO, FX_NO}; x.val[p] = {FX_NOT_YET, FXV_ANY, 0u}; x.escaped[p] = 0u; x.cell[p] = x.entry[p] = FX_NO;
    if (o.op == IR_NOP) return;
    if (o.op == IR_POP) { x.ref[p].a = fx_push_of(x, p); return; }
    if (fx_peeks(o)) {
        x.ref[p].a = o.imm == 0u ? fx_push_of(x, p) : FX_NO;
        if (x.ref[p].a == FX_NO) fx_too_far(x, p);
        return;
    }
    const uint32_t reads = x.reads[p], ra = 1u << (o.r1 & 15u), rb = 1u << (o.r2 & 15u);
    const bool shift = o.op >= IR_SHL_CL64 && o.op <= IR_SAR_CL32;
    for (uint32_t k = 0; k < 3u; k++) {
        const uint32_t r = k == 0u ? ra : k == 1u ? rb : shift ? 1u << RCX : FlowPass::FLAGS;
        if (reads & r) { const uint32_t d = fx_def(x, p, r); if (k == 0u) x.ref[p].a = d; else if (k == 1u) x.ref[p].b = d; else x.ref[p].c = d; }
    }
}

// ---- Variables
// The ones that mark parts of the frame as new, in the order of the code, and above them a tree: each entry covers 16 of the level below.
struct FxRange { int32_t from, to; };
__device__ __forceinline__ uint32_t fx_level_size(uint32_t n, uint32_t level) { return ((n - 1u) >> (4u * level)) + 1u; }
__device__ __forceinline__ uint32_t fx_level_at(uint32_t n, uint32_t level) { uint32_t at = 0u; for (uint32_t l = 0; l < level; l++) at += fx_level_size(n, l); return at; }
__device__ __forceinline__ void fx_ranges(const Fx& x, uint32_t k) { const IrOp& o = x.ops[x.fresh[k]]; const int32_t at = (int32_t)(int64_t)o.imm; x.range[k] = {at, at + (int32_t)((o.aux + 7u) & ~7u)}; }
__device__ __forceinline__ void fx_range_up(const Fx& x, uint32_t level, uint32_t k) {
    const uint32_t below = fx_level_at(x.num_fresh, level - 1u), end = fx_level_size(x.num_fresh, level - 1u);
    FxRange r{INT32_MAX, INT32_MIN};
    for (uint32_t i = k * 16u; i < k * 16u + 16u && i < end; i++) { r.from = std::min(r.from, x.range[below + i].from); r.to = std::max(r.to, x.range[below + i].to); }
    x.range[fx_level_at(x.num_fresh, level) + k] = r;
}
// The IR_FRESH that a place in the frame belongs to at op p, or the start of the function: the last one in front of p that covers it.
__device__ __forceinline__ uint32_t fx_instance(const Fx& x, uint32_t p, int32_t disp) { // the same for all of the 8 bytes around it
    disp &= ~7;
    const uint32_t start = x.funcs[x.func[p]].start;
    if (!x.num_fresh || x.fresh[0] > p) return start;
    int32_t k = (int32_t)fx_search(x.fresh, x.num_fresh, p);
    uint32_t level = 0u, at = 0u;
    while (true) {
        const FxRange r = x.range[at + (uint32_t)k];
        if (disp >= r.from && disp < r.to) {
            if (level == 0u) { const uint32_t q = x.fresh[k]; return std::max(q, start); } // also if it can't run by now: it stays the same for all
            level--; at = fx_level_at(x.num_fresh, level);
            k = std::min(k * 16 + 15, (int32_t)fx_level_size(x.num_fresh, level) - 1);
            continue;
        }
        if (level == 0u && x.fresh[k] < start) return start;
        while ((k & 15) == 0 && k > 0) { k >>= 4; at += fx_level_size(x.num_fresh, level); level++; } // nothing more in front of it here
        if (k == 0) return start;
        k--;
    }
}
__device__ __forceinline__ void fx_is_fresh(const Fx& x, uint32_t* is, uint32_t p) { if (p <= x.n) is[p] = p < x.n && x.ops[p].op == IR_FRESH; }
__device__ __forceinline__ void fx_list_fresh(const Fx& x, const uint32_t* is, const uint32_t* before, uint32_t p) { if (p < x.n && is[p]) x.fresh[before[p]] = p; }
__device__ __forceinline__ void fx_instances(const Fx& x, uint32_t p) {
    if (p >= x.n) return;
    const IrOp& o = x.ops[p];
    if ((o.op == IR_LEA && o.r2 == RBP) || ir_is_frame_load(o) || ir_is_frame_store(o)) x.inst[p] = fx_instance(x, p, (int32_t)(int64_t)o.imm);
}
// A cell is 8 bytes. A class is one of the 15 ways to use a part of it: 8 bytes, each half, each quarter, each byte
__device__ __forceinline__ uint32_t fx_class(uint32_t at, uint32_t size) { return size == 8u ? 0u : size == 4u ? 1u + (at >> 2) : size == 2u ? 3u + (at >> 1) : 7u + at; }
__device__ __forceinline__ uint32_t fx_bytes(uint32_t cls) { return cls == 0u ? 0xFFu : cls < 3u ? 0xFu << (cls - 1u) * 4u : cls < 7u ? 3u << (cls - 3u) * 2u : 1u << (cls - 7u); }
__device__ __forceinline__ uint32_t fx_overlap(uint32_t cls) { uint32_t m = 0u; for (uint32_t k = 0; k < 15u; k++) if (fx_bytes(k) & fx_bytes(cls)) m |= 1u << k; return m; }
struct FxPlace { uint32_t inst; int32_t disp; uint32_t size, cls; }; // size 0: not known
// Of a cell, in `state`: from bit 0 on the classes of its stores, from bit 15 on of its loads. STALE: a load of it has a value that
// a store found later contradicts. OPEN: others can use it, or it is used in a way that isn't followed.
// Of a variable: 1 = its stores don't agree
static constexpr uint32_t FXS_LOADS = 15u, FXS_STALE = 1u << 30, FXS_OPEN = 1u << 31, FX_CELL = 15u;
static constexpr uint32_t FXW_TAKEN = 1u << 30, FXW_NUMBER = 1u << 31; // in `wanted` of a cell. The second one: a store puts a number there
__device__ __forceinline__ uint64_t fx_key(uint32_t inst, int32_t cell, uint32_t cls) { return (uint64_t)inst << 32 | (uint64_t)((uint32_t)cell & 0xFFFFFFu) << 8 | (cls + 1u); } // FX_CELL: the cell itself
__device__ __forceinline__ uint32_t fx_find(const Fx& x, uint64_t key, bool add) {
    const uint64_t h = key * 0x9E3779B97F4A7C15ull;
    for (uint32_t i = (uint32_t)(h >> 32) & x.mask, tries = 0u; tries < 256u; tries++, i = (i + 1u) & x.mask) {
        uint64_t k = *(volatile uint64_t*)&x.key[i];
        if (!k && add) { k = atomicCAS((unsigned long long*)&x.key[i], 0ull, (unsigned long long)key); if (!k) return i; }
        if (k == key) return i;
        if (!k) return FX_NO;
    }
    if (add) *x.full = 1u; // the host starts again with a larger one
    return FX_NO;
}
// Where in the frame op p loads or stores, as far as the values are known. `lea`: the op that made the address, or FX_NO
__device__ __forceinline__ FxPlace fx_place(const Fx& x, uint32_t p, uint32_t& lea) {
    lea = FX_NO;
    const IrOp& o = x.ops[p];
    const bool load = fx_loads(o);
    if (!load && !fx_stores(o)) return {0u, 0, 0u, 0u};
    FxPlace w{};
    const uint32_t size = load ? FlowPass::load_size(o.op) : FlowPass::store_size(o.op), base = load ? o.r2 : o.r1;
    const int32_t d = (int32_t)(int64_t)o.imm;
    if (base == RBP) w = {x.inst[p], d, size, 0u};
    else {
        const uint32_t def = load ? x.ref[p].b : x.ref[p].a;
        if (base == RSP || def >= FX_FAR || x.val[def].k != FXV_FRAME) return {0u, 0, 0u, 0u};
        lea = (uint32_t)(x.val[def].v >> 32);
        const int32_t at = (int32_t)(int64_t)x.ops[lea].imm, to = at + (int32_t)(uint32_t)x.val[def].v + d;
        w = {(at ^ to) >> 3 ? fx_instance(x, lea, to) : x.inst[lea], to, size, 0u};
    }
    w.cls = fx_class((uint32_t)w.disp & 7u, size);
    return w;
}
__device__ __forceinline__ void fx_no_table(const Fx& x, uint32_t p) { const uint32_t i = p; if (i <= x.mask) { x.key[i] = 0u; x.state[i] = 0u; x.vote[i] = FX_NO; x.wanted[i] = 0u; } }
__device__ __forceinline__ void fx_no_votes(const Fx& x, uint32_t p) { const uint32_t i = p; if (i <= x.mask) { x.vote[i] = FX_NO; if ((x.key[i] & 0xFFu) != FX_CELL + 1u) x.state[i] = 0u; } }
// x.cell and x.entry: which cell and which variable an op uses. Goes again to the ops that get to it through an address that isn't known yet.
__device__ __forceinline__ void fx_enter(const Fx& x, uint32_t p) {
    if (x.cell[p] != FX_NO) return;
    const IrOp& o = x.ops[p];
    uint32_t lea;
    const FxPlace w = fx_place(x, p, lea);
    if (!w.size || w.disp >= 0) return; // the callers have the arguments at positive places
    const uint32_t in = (uint32_t)w.disp & 7u;
    const bool across = in + w.size > 8u || (in & (w.size - 1u));
    for (int32_t c = w.disp >> 3; c <= (w.disp + (int32_t)w.size - 1) >> 3; c++) {
        const uint32_t i = fx_find(x, fx_key(w.inst, c, FX_CELL), true);
        if (i == FX_NO) return;
        const uint32_t bits = across ? FXS_OPEN : 1u << (w.cls + (fx_stores(o) ? 0u : FXS_LOADS));
        if (~x.state[i] & bits) atomicOr(&x.state[i], bits);
        if (x.cell[p] == FX_NO) x.cell[p] = i;
    }
    if (!across) x.entry[p] = fx_find(x, fx_key(w.inst, w.disp >> 3, w.cls), true);
    *x.entered = 1u;
    if (lea != FX_NO) *x.changed = 1u;
}
// Many ops can make the address of the same object. One of them stands for all: x.same. They meet in x.vote, which isn't in use yet.
__device__ __forceinline__ void fx_no_meeting(const Fx& x, uint32_t i) { x.vote[i] = FX_NO; }
__device__ __forceinline__ void fx_meet(const Fx& x, uint32_t p) {
    x.same[p] = p;
    const IrOp& o = x.ops[p];
    if (o.op != IR_LEA || o.r2 != RBP) return;
    const uint64_t h = ((uint64_t)x.inst[p] << 32 ^ o.imm ^ (uint64_t)o.aux << 24) * 0x9E3779B97F4A7C15ull;
    for (uint32_t i = (uint32_t)(h >> 32) & x.mask, tries = 0u; tries < 256u; tries++, i = (i + 1u) & x.mask) {
        const uint32_t q = atomicCAS(&x.vote[i], FX_NO, p);
        if (q == FX_NO) return;
        const IrOp& a = x.ops[q];
        if (x.inst[q] == x.inst[p] && a.imm == o.imm && a.aux == o.aux && a.flags == o.flags) { x.same[p] = q; return; }
    }
}
// The parts of the frame that others can use, and those whose address is taken: FXW_TAKEN, in `wanted`. Only cells that are used count.
__device__ __forceinline__ void fx_open(const Fx& x, uint32_t p) {
    if (p >= x.n) return;
    const IrOp& o = x.ops[p];
    const uint32_t one = x.same[p];
    if (o.op != IR_LEA || o.r2 != RBP || (one != p && x.ops[one].op == IR_LEA)) return; // that one can be gone, as code that can't run
    const bool open = x.escaped[one] || (o.flags & IRF_ESCAPES);
    const int32_t at = (int32_t)(int64_t)o.imm, size = o.aux ? (int32_t)o.aux : 1024;
    const int32_t first = at >> 3, last = std::min((at + size - 1) >> 3, -1);
    const uint32_t from = fx_instance(x, p, first * 8);
    const bool whole = first >= last || fx_instance(x, p, last * 8) == from; // nothing in the middle of an object is for something new while it is in use
    for (int32_t c = first; c <= last; c++) {
        const uint32_t i = fx_find(x, fx_key(whole ? from : fx_instance(x, p, c * 8), c, FX_CELL), false);
        if (i == FX_NO) continue;
        if (!(x.wanted[i] & FXW_TAKEN)) atomicOr(&x.wanted[i], FXW_TAKEN);
        if (open && !(x.state[i] & FXS_OPEN)) atomicOr(&x.state[i], FXS_OPEN);
    }
}
// The cell that op p uses, if all ways to use it are known; else FX_NO
__device__ __forceinline__ uint32_t fx_closed(const Fx& x, uint32_t p) {
    const uint32_t cell = x.cell[p];
    return cell == FX_NO || x.entry[p] == FX_NO || (x.state[cell] & FXS_OPEN) || (x.funcs[x.func[p]].flags & (FXF_KEEP | FXF_FRAME | FXF_FAR)) ? FX_NO : cell;
}
// ... and the variable, if no part of it is also stored alone
__device__ __forceinline__ uint32_t fx_variable(const Fx& x, uint32_t p) {
    const uint32_t cell = fx_closed(x, p), i = x.entry[p];
    if (cell == FX_NO || i == FX_NO) return FX_NO;
    const uint32_t cls = (uint32_t)(x.key[i] & 0xFFu) - 1u;
    return x.state[cell] & fx_overlap(cls) & ~(1u << cls) ? FX_NO : i;
}
// All stores to a variable vote for its value: the first one says it, and the others whether they agree.
__device__ __forceinline__ void fx_vote(const Fx& x, uint32_t p) {
    if (p >= x.n || x.cell[p] == FX_NO || !fx_stores(x.ops[p])) return;
    const uint32_t i = fx_variable(x, p);
    if (i != FX_NO) atomicMin(&x.vote[i], p);
}
// Past the cache of this core, which can still have what was there before: so news get further in each sweep.
__device__ __forceinline__ uint32_t fx_now(const uint32_t* p) { return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ FxV fx_get(const Fx& x, uint32_t def) {
    const FxV* v = &x.val[def >= FX_FAR ? x.n : def];
    const FxV r{__hip_atomic_load(&v->v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), __hip_atomic_load(&v->k, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), 0u};
    return r.v == FX_NOT_YET ? FxV{0u, FXV_ANY, 0u} : r;
}
__device__ __forceinline__ FxV fx_stored(const Fx& x, uint32_t p) {
    const IrOp& o = x.ops[p];
    if (o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX) return {0u, FXV_ANY, 0u};
    FxV v = fx_get(x, x.ref[p].b);
    const uint32_t bytes = FlowPass::store_size(o.op);
    if (v.k == FXV_CONST) v.v &= flow_mask(bytes);
    else if (bytes != 8u) v = {0u, FXV_ANY, 0u};
    return v;
}
__device__ __forceinline__ bool fx_same(const FxV& a, const FxV& b) { return a.k == b.k && (a.k == FXV_ANY || a.k == FXV_NOT_0 || a.v == b.v); }
__device__ __forceinline__ void fx_count(const Fx& x, uint32_t p) {
    if (x.cell[p] == FX_NO || !fx_stores(x.ops[p])) return;
    const uint32_t i = fx_variable(x, p);
    if (i == FX_NO) return;
    const uint32_t first = x.vote[i];
    const uint8_t op = x.ops[p].op;
    if (op != IR_MOVSD_MX && op != IR_MOVSS_MX && (first == p || (x.ref[p].b == x.ref[first].b && x.ref[p].b < FX_FAR))) return; // the only one, or stores the same
    const FxV mine = fx_stored(x, p);
    if (mine.k == FXV_ANY || !fx_same(mine, fx_stored(x, first))) x.state[i] = 1u;
}
// Then a load of it gets what they store, also when that isn't known yet. If the address of the variable is taken, there can be stores that
// aren't found yet: those wait until the others are through (`all`).
__device__ __forceinline__ void fx_link(const Fx& x, bool all, uint32_t p) {
    if (x.cell[p] == FX_NO || !fx_loads(x.ops[p]) || (!all && (x.wanted[x.cell[p]] & FXW_TAKEN))) return;
    const uint32_t i = fx_variable(x, p), store = i == FX_NO || x.state[i] ? FX_NO : x.vote[i], src = store == FX_NO ? FX_NO : x.ref[store].b;
    if (src != x.ref[p].src) { x.ref[p].src = src; *x.changed = 1u; }
}

// ---- 4. Values
__device__ __forceinline__ FxV fx_const(uint64_t v) { return {v, FXV_CONST, 0u}; }
// What a comparison says about each condition
__device__ __forceinline__ FxV fx_flags(FxV a, FxV b, uint32_t bytes) {
    const uint32_t equal = 1u << CC_E, both = equal | 1u << CC_NE;
    if (b.k != FXV_CONST) { const FxV t = a; a = b; b = t; if (a.k == FXV_CONST) return {0u, FXV_ANY, 0u}; }
    if (b.k != FXV_CONST) return {0u, FXV_ANY, 0u};
    const uint64_t bv = b.v & flow_mask(bytes);
    if (a.k == FXV_FRAME || a.k == FXV_NOT_0) return bytes == 8u && bv == 0u ? FxV{(uint64_t)both << 16 | 1u << CC_NE, FXV_FLAGS, 0u} : FxV{0u, FXV_ANY, 0u};
    if (a.k != FXV_CONST) return {0u, FXV_ANY, 0u};
    const uint64_t av = a.v & flow_mask(bytes);
    const int64_t sa = (int64_t)flow_extend(av, bytes, FX_SIGN), sb = (int64_t)flow_extend(bv, bytes, FX_SIGN);
    const uint32_t holds = (av == bv ? 1u << CC_E : 1u << CC_NE) | (av < bv ? 1u << CC_B : 1u << CC_AE) | (av <= bv ? 1u << CC_BE : 1u << CC_A) | (sa < sb ? 1u << CC_L : 1u << CC_GE) | (sa <= sb ? 1u << CC_LE : 1u << CC_G) |
                           ((av - bv) >> (bytes * 8u - 1u) & 1u ? 1u << CC_S : 1u << CC_NS);
    return {(uint64_t)(both | 1u << CC_B | 1u << CC_AE | 1u << CC_BE | 1u << CC_A | 1u << CC_L | 1u << CC_GE | 1u << CC_LE | 1u << CC_G | 1u << CC_S | 1u << CC_NS) << 16 | holds, FXV_FLAGS, 0u};
}
// 1 or 0 if the condition cc is known from these flags, else -1
__device__ __forceinline__ int fx_holds(const FxV& f, uint8_t cc) { return f.k == FXV_FLAGS && (f.v >> (16u + cc) & 1u) ? (int)(f.v >> cc & 1u) : -1; }
__device__ __forceinline__ FxV fx_result(const Fx& x, uint32_t p) {
    const IrOp o = x.ops[p];
    const FxRef r = x.ref[p];
    const uint8_t op = o.op;
    const FxV any{0u, FXV_ANY, 0u};
    const bool load = ir_is_load(op), shift = op >= IR_SHL_CL64 && op <= IR_SAR_CL32;
    // All that an op can need is read at once: the time goes to waiting for the memory, not to calculating.
    const FxV a = fx_get(x, load || op == IR_POP ? r.src : r.a), b = fx_get(x, op == IR_SETCC || shift ? r.c : r.b);
    auto extended = [&](const FxV& v, uint32_t bytes, uint8_t ext) { return v.k == FXV_CONST ? fx_const(flow_extend(v.v, bytes, ext)) : any; };
    switch (op) {
        case IR_MOV_RI64: return fx_const(o.imm);
        case IR_MOV_RI32: return fx_const(o.imm & 0xFFFFFFFFull);
        case IR_LEA_RIP_RELOC: return o.r2 == REL_SYM ? any : FxV{0u, FXV_NOT_0, 0u};
        case IR_LEA: {
            if (o.r2 == RBP) return (o.flags & IRF_ESCAPES) ? FxV{0u, FXV_NOT_0, 0u} : FxV{(uint64_t)p << 32, FXV_FRAME, 0u};
            if (o.r2 == RSP) return any;
            const int64_t d = (int32_t)(int64_t)o.imm;
            return b.k == FXV_CONST ? fx_const(b.v + (uint64_t)d) : b.k == FXV_FRAME ? FxV{(b.v & ~0xFFFFFFFFull) | (uint32_t)((int32_t)(uint32_t)b.v + (int32_t)d), FXV_FRAME, 0u} : any;
        }
        case IR_PUSH: case IR_POP: return a;
        case IR_MOV_RR64: return o.r2 == RSP || o.r2 == RBP ? any : b;
        case IR_MOV_RR32: return extended(b, 4u, FX_ZERO);
        case IR_MOVSXD_RR: return extended(b, 4u, FX_SIGN);
        case IR_MOVSX_RR8: return extended(b, 1u, FX_SIGN);
        case IR_MOVZX_RR8: return extended(b, 1u, FX_ZERO);
        case IR_MOVSX_RR16: return extended(b, 2u, FX_SIGN);
        case IR_MOVZX_RR16: return extended(b, 2u, FX_ZERO);
        case IR_MOV_RM64: return a;
        case IR_MOV_RM32: return extended(a, 4u, FX_ZERO);
        case IR_MOVSXD_RM: return extended(a, 4u, FX_SIGN);
        case IR_MOVSX_RM8: return extended(a, 1u, FX_SIGN);
        case IR_MOVZX_RM8: return extended(a, 1u, FX_ZERO);
        case IR_MOVSX_RM16: return extended(a, 2u, FX_SIGN);
        case IR_MOVZX_RM16: return extended(a, 2u, FX_ZERO);
        case IR_SETCC: { const int c = fx_holds(b, o.r1); return c < 0 ? any : fx_const((uint64_t)c); }
        case IR_CMP_RR64: return fx_flags(a, b, 8u);
        case IR_CMP_RR32: return fx_flags(a, b, 4u);
        case IR_CMP_RI64: return fx_flags(a, fx_const(o.imm), 8u);
        case IR_CMP_RI32: return fx_flags(a, fx_const(o.imm), 4u);
        case IR_TEST_RR64: case IR_TEST_RR32: {
            const FxV v = o.r1 == o.r2 ? a : a.k == FXV_CONST && b.k == FXV_CONST ? fx_const(a.v & b.v) : any;
            return fx_flags(v, fx_const(0u), op == IR_TEST_RR64 ? 8u : 4u);
        }
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32: case IR_IMUL_RRI64:
        case IR_ADD_RI64: case IR_SUB_RI64: case IR_AND_RI64: case IR_OR_RI64: case IR_XOR_RI64: case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32: {
            enum { ADD, SUB, AND, OR, XOR, MUL };
            const uint32_t what = op == IR_ADD_RR64 || op == IR_ADD_RR32 || op == IR_ADD_RI64 || op == IR_ADD_RI32 ? ADD : op == IR_SUB_RR64 || op == IR_SUB_RR32 || op == IR_SUB_RI64 || op == IR_SUB_RI32 ? SUB :
                                  op == IR_AND_RR64 || op == IR_AND_RR32 || op == IR_AND_RI64 || op == IR_AND_RI32 ? AND : op == IR_OR_RR64 || op == IR_OR_RR32 || op == IR_OR_RI64 || op == IR_OR_RI32 ? OR :
                                  op == IR_XOR_RR64 || op == IR_XOR_RR32 || op == IR_XOR_RI64 || op == IR_XOR_RI32 ? XOR : MUL;
            const bool wide = (op >= IR_ADD_RR64 && op <= IR_XOR_RR64) || (op >= IR_ADD_RI64 && op <= IR_XOR_RI64) || op == IR_IMUL_RR64 || op == IR_IMUL_RRI64;
            const bool two = (op >= IR_ADD_RR64 && op <= IR_XOR_RR64) || (op >= IR_ADD_RR32 && op <= IR_XOR_RR32) || op == IR_IMUL_RR64 || op == IR_IMUL_RR32;
            if (o.r1 == RSP) return any;
            if (two && o.r1 == o.r2 && (what == XOR || what == SUB)) return fx_const(0u);
            const FxV l = op == IR_IMUL_RRI64 ? b : a, q = two ? b : fx_const(o.imm);
            if (l.k == FXV_CONST && q.k == FXV_CONST) {
                const uint64_t v = what == ADD ? l.v + q.v : what == SUB ? l.v - q.v : what == AND ? l.v & q.v : what == OR ? l.v | q.v : what == XOR ? l.v ^ q.v : l.v * q.v;
                return fx_const(wide ? v : v & 0xFFFFFFFFull);
            }
            if (what == AND && ((l.k == FXV_CONST && l.v == 0u) || (q.k == FXV_CONST && q.v == 0u))) return fx_const(0u);
            if (wide && q.k == FXV_CONST && l.k == FXV_FRAME && (what == ADD || what == SUB)) return {(l.v & ~0xFFFFFFFFull) | (uint32_t)((uint32_t)l.v + (what == ADD ? (uint32_t)q.v : 0u - (uint32_t)q.v)), FXV_FRAME, 0u};
            if (wide && l.k == FXV_CONST && q.k == FXV_FRAME && what == ADD) return {(q.v & ~0xFFFFFFFFull) | (uint32_t)((uint32_t)q.v + (uint32_t)l.v), FXV_FRAME, 0u};
            return any;
        }
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64: case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32: case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64: {
            const bool wide = op < IR_SHL_CL32 || op > IR_SAR_CL32;
            const FxV by = shift ? b : fx_const(o.r2);
            if (a.k != FXV_CONST || by.k != FXV_CONST) return any;
            const uint32_t n = (uint32_t)by.v & (wide ? 63u : 31u);
            const uint64_t v = wide ? a.v : a.v & 0xFFFFFFFFull;
            const int64_t sv = wide ? (int64_t)v : (int64_t)(int32_t)v;
            const uint64_t q = op == IR_SHL_CL64 || op == IR_SHL_CL32 || op == IR_SHL_I64 ? v << n : op == IR_SHR_CL64 || op == IR_SHR_CL32 || op == IR_SHR_I64 ? v >> n : (uint64_t)(sv >> n);
            return fx_const(wide ? q : q & 0xFFFFFFFFull);
        }
        case IR_NEG64: case IR_NOT64: case IR_NEG32: case IR_NOT32: {
            if (a.k != FXV_CONST) return any;
            const uint64_t v = op == IR_NEG64 || op == IR_NEG32 ? 0u - a.v : ~a.v;
            return fx_const(op == IR_NEG64 || op == IR_NOT64 ? v : v & 0xFFFFFFFFull);
        }
        default: return any;
    }
}
__device__ __forceinline__ void fx_values(const Fx& x, uint32_t p) {
    if (x.val[p].k != FXV_ANY || (!x.sure[p] && x.ops[p].op != IR_PUSH)) return;
    const FxV v = fx_result(x, p);
    if (v.k == FXV_ANY || v.v == FX_NOT_YET) return;
    *(volatile uint64_t*)&x.val[p].v = v.v; // see FX_NOT_YET
    *(volatile uint32_t*)&x.val[p].k = v.k;
    *x.changed = 1u;
}
__device__ __forceinline__ void fx_no_values(const Fx& x, uint32_t p) { if (p < x.n) { x.val[p] = {FX_NOT_YET, FXV_ANY, 0u}; if (x.ops[p].op != IR_POP && !fx_peeks(x.ops[p])) x.ref[p].src = FX_NO; x.cell[p] = x.entry[p] = FX_NO; } }

// ---- 5. Addresses that get out of sight
__device__ __forceinline__ void fx_let_go_of(const Fx& x, uint32_t lea) { lea = x.same[lea]; if (!x.escaped[lea]) { x.escaped[lea] = 1u; *x.changed = 1u; } }
__device__ __forceinline__ void fx_let_go(const Fx& x, uint32_t def) { if (def < FX_FAR && x.val[def].k == FXV_FRAME) fx_let_go_of(x, (uint32_t)(x.val[def].v >> 32)); }
// A store that was found through an address can contradict a value that a load already had. Then that address counts as out of sight.
__device__ __forceinline__ void fx_stale(const Fx& x, uint32_t p) {
    if (p < x.n && x.cell[p] != FX_NO && x.val[p].k != FXV_ANY && !fx_same(fx_result(x, p), fx_get(x, p))) atomicOr(&x.state[x.cell[p]], FXS_STALE);
}
__device__ __forceinline__ void fx_contradicts(const Fx& x, uint32_t p) {
    if (p >= x.n || x.cell[p] == FX_NO) return;
    uint32_t lea;
    const FxPlace w = fx_place(x, p, lea);
    if (lea == FX_NO) return;
    bool stale = false;
    for (int32_t c = w.disp >> 3; c <= (w.disp + (int32_t)w.size - 1) >> 3; c++) { const uint32_t i = fx_find(x, fx_key(w.inst, c, FX_CELL), false); stale = stale || (i != FX_NO && (x.state[i] & FXS_STALE)); }
    if (stale) fx_let_go_of(x, lea);
}
__device__ __forceinline__ void fx_escapes(const Fx& x, uint32_t p) {
    if (p >= x.n) return;
    const IrOp& o = x.ops[p];
    if (x.funcs[x.func[p]].flags & (FXF_KEEP | FXF_FAR)) return;
    // Registers that are still read behind a label with several ways to it
    const bool on = !fx_ends(o.op) && p + 1u < x.n && x.func[p + 1u] == x.func[p];
    for (uint32_t way = 0; way < 2u; way++) {
        const uint32_t to = way ? (on ? p + 1u : FX_NO) : ir_is_branch(o.op) ? fx_to(x, p) : FX_NO;
        if (to == FX_NO || !x.target[to] || x.ways[to] == 1u) continue;
        for (uint32_t regs = x.live[fx_block_of(x, to)] & 0xFFFFu & ~(1u << RSP | 1u << RBP); regs; regs &= regs - 1u)
            if (!fx_each_def(x, p, regs & (0u - regs), true, [&](uint32_t d, uint32_t k) { if (!k) fx_let_go(x, d); })) fx_too_far(x, p);
    }
    const uint32_t reads = x.reads[p] & 0xFFFFu, A = x.ref[p].a, B = x.ref[p].b;
    // Behind asm, a register has a result of it or something that nobody reads: no address is ever kept in a register around asm.
    switch (o.op) { // the ways to use an address that are followed
        case IR_MOV_RR64: case IR_LEA: case IR_CMP_RR64: case IR_CMP_RI64: case IR_TEST_RR64: case IR_CMP_RR32: case IR_CMP_RI32: case IR_TEST_RR32: case IR_POP: case IR_ADD_RI64: case IR_SUB_RI64: return;
        case IR_PUSH: if (!x.need[p]) fx_let_go(x, A); return; // `need`: there is a pop for it
        case IR_ADD_RR64: case IR_SUB_RR64: if (x.val[p].k != FXV_FRAME) { fx_let_go(x, A); fx_let_go(x, B); } return;
        default: break;
    }
    if (fx_loads(o) || fx_stores(o)) {
        const bool load = fx_loads(o);
        const uint32_t base = load ? B : A;
        if ((load ? o.r2 : o.r1) != RBP && base < FX_FAR && x.val[base].k == FXV_FRAME) { // has to stay in what the address is of
            const uint32_t lea = (uint32_t)(x.val[base].v >> 32);
            const int64_t d = (int64_t)(int32_t)(uint32_t)x.val[base].v + (int32_t)(int64_t)o.imm;
            const uint32_t size = load ? FlowPass::load_size(o.op) : FlowPass::store_size(o.op);
            if (d < 0 || !x.ops[lea].aux || d + size > x.ops[lea].aux) fx_let_go(x, base);
        }
        if (!load && o.op == IR_MOV_MR64 && B < FX_FAR && x.val[B].k == FXV_FRAME) { // loads of it have to get the whole address
            const uint32_t i = fx_variable(x, p);
            if (i == FX_NO || x.state[i] || (x.state[x.cell[p]] >> FXS_LOADS & 0x7FFEu)) fx_let_go(x, B);
        } else if (!load && o.op != IR_MOVSD_MX && o.op != IR_MOVSS_MX) fx_let_go(x, B);
        return;
    }
    for (uint32_t regs = reads; regs; regs &= regs - 1u) if (!fx_each_def(x, p, regs & (0u - regs), false, [&](uint32_t d, uint32_t k) { if (!k) fx_let_go(x, d); })) fx_too_far(x, p);
}
__device__ __forceinline__ void fx_popped(const Fx& x, uint32_t p) { // what a pop gets. Until fx_need, `need` says which pushes have a pop, and `escaped` which ones are also read before that
    const IrOp& o = x.ops[p];
    const bool peeks = fx_peeks(o);
    if ((o.op != IR_POP && !peeks) || x.ref[p].a >= FX_FAR) return;
    x.ref[p].src = x.ref[x.ref[p].a].a;
    if (peeks) x.escaped[x.ref[p].a] = 1u; else x.need[x.ref[p].a] = 1u;
}

// ---- 6. Jumps
__device__ __forceinline__ void fx_decide(const Fx& x, uint32_t p) {
    if (p >= x.n || x.ops[p].op != IR_JCC || (x.funcs[x.func[p]].flags & (FXF_KEEP | FXF_FAR))) return;
    const int c = fx_holds(fx_get(x, x.ref[p].c), x.ops[p].r1);
    if (c < 0) return;
    if (c) fx_becomes(x, p, {IR_JMP, 0, 0, 0, 0, x.ops[p].imm}); else fx_becomes(x, p, {IR_NOP, 0, 0, 0, 0, 0});
    *x.changed = 1u;
}

// Follows a number from op d back through copies of it. `bytes`: how many of its bytes count
__device__ __forceinline__ uint32_t fx_source(const Fx& x, uint32_t d, uint32_t& bytes) {
    for (uint32_t m = 0; m < 16u && d < FX_FAR; m++) {
        switch (x.ops[d].op) {
            case IR_PUSH: case IR_POP: d = x.ref[d].a; break;
            case IR_MOV_RR64: d = x.ref[d].b; break;
            case IR_MOV_RR32: case IR_MOVSXD_RR: bytes = std::min(bytes, 4u); d = x.ref[d].b; break;
            case IR_MOVSX_RR16: case IR_MOVZX_RR16: bytes = std::min(bytes, 2u); d = x.ref[d].b; break;
            case IR_MOVSX_RR8: case IR_MOVZX_RR8: bytes = 1u; d = x.ref[d].b; break;
            default: return d;
        }
    }
    return FX_NO;
}
// Whether op d loads a variable where the number `is` looks the same however its bytes are extended
__device__ __forceinline__ bool fx_loads_number(const Fx& x, uint32_t d, uint32_t bytes, uint64_t is) {
    if (d >= FX_FAR || !fx_loads(x.ops[d]) || fx_closed(x, d) == FX_NO || x.entry[d] == FX_NO) return false;
    const uint32_t size = FlowPass::load_size(x.ops[d].op);
    return size <= bytes && !(is >> (std::min(size, 4u) * 8u - 1u));
}
// What a jump asks: whether the variable that op `load` reads is `is`. `same`: jumps if it is, else if it is not
struct FxAsks { uint32_t load, is; bool same; }; // load = FX_NO: something else
__device__ __forceinline__ FxAsks fx_asks(const Fx& x, uint32_t p) {
    const FxAsks none{FX_NO, 0u, false};
    uint32_t at = x.ref[p].c, cc = x.ops[p].r1;
    for (uint32_t k = 0; k < 16u && at < FX_FAR; k++) {
        if (cc != CC_E && cc != CC_NE) return none;
        const IrOp& o = x.ops[at];
        uint64_t is = 0u;
        if (o.op == IR_CMP_RI64 || o.op == IR_CMP_RI32) is = o.imm;
        else if (o.op == IR_CMP_RR64 || o.op == IR_CMP_RR32) { const FxV b = fx_get(x, x.ref[at].b); if (b.k != FXV_CONST) return none; is = b.v; }
        else if ((o.op != IR_TEST_RR64 && o.op != IR_TEST_RR32) || o.r1 != o.r2) return none;
        const bool half = o.op == IR_CMP_RI32 || o.op == IR_CMP_RR32 || o.op == IR_TEST_RR32;
        uint32_t bytes = half ? 4u : 8u;
        const uint32_t d = fx_source(x, x.ref[at].a, bytes);
        if (d >= FX_FAR) return none;
        if (x.ops[d].op == IR_SETCC && is == 0u) { cc = cc == CC_NE ? x.ops[d].r1 : x.ops[d].r1 ^ 1u; at = x.ref[d].c; continue; }
        if (!fx_loads_number(x, d, bytes, is)) return none;
        return {d, (uint32_t)is, cc == CC_E};
    }
    return none;
}
// Jumps that are decided by earlier ones, or by stores, on all ways that lead to them. Each question about a variable, whether it is a
// certain number, gets a bit. For each block, `may` has the questions whose answer can be yes at its start, and `may_not` those whose
// answer can be no. Both only grow, starting with nothing, from block to block until nothing changes.
struct alignas(8) FxAsked { uint32_t entry, is; };
static constexpr uint32_t FX_ASKED = 32u;
struct FxFlow {
    uint32_t *may, *may_not, *kill, *yes, *no; // for each block; the last three: what its stores do to that
    uint32_t* ends;                            // what the jump at its end says: the question | whether it jumps if the answer is yes << 8, or FX_NO
    FxAsked* asked; uint32_t* same;            // the questions, and for each one those about the same variable
    uint32_t *any, *more, *decided;
};
// Which question a jump asks: the load in ref.b, the number in entry, and ref.src as in FxAsks. fx_ask puts its bit in ref.a.
__device__ __forceinline__ void fx_question(const Fx& x, uint32_t p) {
    const IrOp& o = x.ops[p];
    if (x.cell[p] != FX_NO && fx_stores(o) && fx_stored(x, p).k == FXV_CONST) atomicOr(&x.wanted[x.cell[p]], FXW_NUMBER);
    if (o.op != IR_JCC) return;
    x.ref[p].a = x.ref[p].b = FX_NO;
    if (x.funcs[x.func[p]].flags & (FXF_KEEP | FXF_FRAME | FXF_FAR)) return;
    FxAsks q = fx_asks(x, p);
    if (q.load == FX_NO) return;
    // If the variable only ever gets the content of another one, as in a switch, the question is about that one.
    for (uint32_t k = 0; k < 4u; k++) {
        const uint32_t i = fx_variable(x, q.load);
        if (i == FX_NO || x.vote[i] == FX_NO || x.state[i]) break;
        uint32_t bytes = FlowPass::store_size(x.ops[x.vote[i]].op);
        const uint32_t d = fx_source(x, x.ref[x.vote[i]].b, bytes);
        if (!fx_loads_number(x, d, bytes, q.is)) break;
        q.load = d;
    }
    x.ref[p].b = q.load; x.ref[p].src = q.same; x.entry[p] = q.is;
    atomicAdd(&x.wanted[x.entry[q.load]], 1u);
}
// Only if something else says something about the variable
__device__ __forceinline__ void fx_ask(const Fx& x, const FxFlow& w, uint32_t p) {
    if (x.ops[p].op != IR_JCC) return;
    const uint32_t load = x.ref[p].b;
    if (load == FX_NO) return;
    if (x.ref[p].a < FX_ASKED) { x.ref[p].a = x.ref[p].b = FX_NO; return; } // was asked the last time
    if (x.wanted[x.entry[load]] < 2u && !(x.wanted[x.cell[load]] & FXW_NUMBER)) return;
    const uint64_t mine = (uint64_t)x.entry[p] << 32 | x.entry[load];
    for (uint32_t k = 0; k < FX_ASKED; k++) {
        const uint64_t was = atomicCAS((unsigned long long*)&w.asked[k], ~0ull, (unsigned long long)mine);
        if (was == ~0ull || was == mine) { x.ref[p].a = k; *w.any = 1u; return; }
    }
    *w.more = 1u; // the next time
}
__device__ __forceinline__ void fx_asked_same(const FxFlow& w, uint32_t k) {
    uint32_t m = 0u;
    if (w.asked[k].entry != FX_NO) for (uint32_t i = 0; i < FX_ASKED; i++) if (w.asked[i].entry == w.asked[k].entry) m |= 1u << i;
    w.same[k] = m;
}
// What op p does to the answers. `gone`: they are something else afterwards
__device__ __forceinline__ void fx_answers(const Fx& x, const FxFlow& w, uint32_t p, uint32_t& gone, uint32_t& yes, uint32_t& no) {
    gone = yes = no = 0u;
    const IrOp& o = x.ops[p];
    if (o.op == IR_FRESH) { // something new, which can be anything
        #pragma clang loop unroll(disable)
    for (uint32_t k = 0; k < FX_ASKED; k++) if (w.asked[k].entry != FX_NO && (uint32_t)(x.key[w.asked[k].entry] >> 32) == p) gone |= 1u << k;
        yes = no = gone;
        return;
    }
    const uint32_t cell = x.cell[p];
    if (cell == FX_NO || !fx_stores(o)) return;
    const uint64_t key = x.key[cell];
    const uint32_t entry = x.entry[p];
    #pragma clang loop unroll(disable)
    for (uint32_t k = 0; k < FX_ASKED; k++) {
        const uint32_t e = w.asked[k].entry;
        if (e == FX_NO || (x.key[e] ^ key) >> 8) continue;
        const uint32_t part = fx_bytes((uint32_t)(x.key[e] & 0xFFu) - 1u), all = entry == FX_NO ? 0xFFu : fx_bytes((uint32_t)(x.key[entry] & 0xFFu) - 1u);
        if (!(part & all)) continue;
        gone |= 1u << k;
        const FxV v = fx_stored(x, p);
        if (entry == FX_NO || v.k != FXV_CONST || (part & ~all)) { yes |= 1u << k; no |= 1u << k; continue; }
        const uint64_t mine = v.v >> ((__ffs((int)part) - __ffs((int)all)) * 8) & flow_mask((uint32_t)__popc(part));
        (mine == w.asked[k].is ? yes : no) |= 1u << k;
    }
}
__device__ __forceinline__ void fx_flow_first(const Fx& x, const FxFlow& w, uint32_t b) {
    const uint32_t s = x.block_at[b], e = b + 1u < x.blocks ? x.block_at[b + 1u] : x.n;
    uint32_t kill = 0u, yes = 0u, no = 0u;
    for (uint32_t p = s; p < e; p++) {
        uint32_t g, y, n;
        fx_answers(x, w, p, g, y, n);
        kill |= g; yes = (yes & ~g) | y; no = (no & ~g) | n;
    }
    w.kill[b] = kill; w.yes[b] = yes; w.no[b] = no;
    w.may[b] = w.may_not[b] = s == x.funcs[x.func[s]].start ? ~0u : 0u;
    // The jump at the end tells the answer on both ways, if the variable still is what it asked about.
    const FxRef r = x.ref[e - 1u];
    uint32_t end = FX_NO;
    if (x.ops[e - 1u].op == IR_JCC && r.a < FX_ASKED && r.b >= s && r.b < e) {
        bool still = true;
        for (uint32_t p = r.b; p < e; p++) { uint32_t g, y, n; fx_answers(x, w, p, g, y, n); still = still && !(g >> r.a & 1u); }
        if (still) end = r.a | r.src << 8;
    }
    w.ends[b] = end;
}
__device__ __forceinline__ void fx_flow_on(const Fx& x, const FxFlow& w, uint32_t b) {
    const uint32_t in = fx_now(&w.may[b]), in_not = fx_now(&w.may_not[b]);
    if (!(in | in_not)) return;
    const uint32_t out = (in & ~w.kill[b]) | w.yes[b], out_not = (in_not & ~w.kill[b]) | w.no[b], end = w.ends[b];
    const uint32_t e = (b + 1u < x.blocks ? x.block_at[b + 1u] : x.n) - 1u;
    auto tell = [&](uint32_t to, bool jumps) {
        uint32_t y = out, n = out_not;
        if (end != FX_NO) {
            const uint32_t k = end & 0xFFu, bit = 1u << k;
            if (((end >> 8) != 0u) == jumps) { n &= ~bit; y &= ~(w.same[k] & ~bit); } // it is that number, and no other
            else y &= ~bit;
        }
        if (y & ~fx_now(&w.may[to])) { atomicOr(&w.may[to], y); *x.changed = 1u; }
        if (n & ~fx_now(&w.may_not[to])) { atomicOr(&w.may_not[to], n); *x.changed = 1u; }
    };
    if (fx_goes_on(x, b)) tell(b + 1u, false);
    if (ir_is_branch(x.ops[e].op)) tell(fx_block_of(x, fx_to(x, e)), x.ops[e].op == IR_JCC);
}
__device__ __forceinline__ void fx_answer(const Fx& x, const FxFlow& w, uint32_t p) {
    if (x.ops[p].op != IR_JCC) return;
    const FxRef r = x.ref[p];
    if (r.a >= FX_ASKED) return;
    const uint32_t b = fx_block_of(x, r.b);
    uint32_t yes = w.may[b], no = w.may_not[b];
    for (uint32_t q = x.block_at[b]; q < r.b; q++) { uint32_t g, y, n; fx_answers(x, w, q, g, y, n); yes = (yes & ~g) | y; no = (no & ~g) | n; }
    yes = yes >> r.a & 1u; no = no >> r.a & 1u;
    if (yes == no) return;
    if ((yes != 0u) == (r.src != 0u)) fx_becomes(x, p, {IR_JMP, 0, 0, 0, 0, x.ops[p].imm}); else fx_becomes(x, p, {IR_NOP, 0, 0, 0, 0, 0});
    *w.decided = 1u;
}

// ---- 7. What is needed
// The registers that are read before they are written, from the start of each block on: `gen`. `kill`: the ones it writes
__device__ __forceinline__ void fx_block_use(const Fx& x, uint32_t blocks, uint32_t* gen, uint32_t* kill, uint32_t p) {
    const uint32_t b = p;
    
    const uint32_t s = x.block_at[b], e = b + 1u < blocks ? x.block_at[b + 1u] : x.n;
    uint32_t g = 0u, k = 0u, w = 0u;
    for (uint32_t p = s; p < e; p++) {
        const IrOp& o = x.ops[p];
        if (o.op == IR_NOP) continue;
        w |= x.touch[p];
        g |= x.reads[p] & ~k & FX_REGS;
        k |= x.sure[p];
    }
    gen[b] = g; kill[b] = k; x.writes[b] = w;
}
__device__ __forceinline__ void fx_live(const Fx& x, const uint32_t* gen, const uint32_t* kill, uint32_t b) {
    const uint32_t e = (b + 1u < x.blocks ? x.block_at[b + 1u] : x.n) - 1u;
    uint32_t out = fx_goes_on(x, b) ? fx_now(&x.live[b + 1u]) : 0u;
    if (ir_is_branch(x.ops[e].op)) out |= fx_now(&x.live[fx_block_of(x, fx_to(x, e))]);
    const uint32_t in = gen[b] | (out & ~kill[b]);
    if (in != x.live[b]) { x.live[b] = in; *x.changed = 1u; }
}
// Code that needs a register for itself pushes and pops it. If nobody reads it afterwards, the push doesn't count as reading it: an address
// that was left there would seem to be in use.
__device__ __forceinline__ void fx_unread(const Fx& x, uint32_t p) {
    if (x.ops[p].op != IR_POP || x.ref[p].a >= FX_FAR || !x.reads[x.ref[p].a] || x.escaped[x.ref[p].a]) return;
    const uint32_t r = 1u << (x.ops[p].r1 & 15u), b = fx_block_of(x, p), end = b + 1u < x.blocks ? x.block_at[b + 1u] : x.n;
    for (uint32_t q = p + 1u; q < end; q++) {
        if (x.reads[q] & r) return;
        if (x.sure[q] & r) { x.reads[x.ref[p].a] = 0u; *x.changed = 1u; return; }
    }
    if (fx_goes_on(x, b) && (x.live[b + 1u] & r)) return;
    if (ir_is_branch(x.ops[end - 1u].op) && (x.live[fx_block_of(x, fx_to(x, end - 1u))] & r)) return;
    x.reads[x.ref[p].a] = 0u;
    *x.changed = 1u;
}
// need: 1 = needed, 2 = and what it needs is, too
__device__ __forceinline__ void fx_roots(const Fx& x, uint32_t p) {
    if (p >= x.n) return;
    const IrOp& o = x.ops[p];
    x.need[p] = 0u;
    if (o.op == IR_NOP) return;
    if (x.funcs[x.func[p]].flags & (FXF_KEEP | FXF_FAR)) { x.need[p] = 2u; return; }
    if (x.reads[p] & FX_DROP) return;
    if (ir_is_frame_store(o) && fx_closed(x, p) != FX_NO) return; // only if it is loaded
    x.need[p] = 1u;
}
__device__ __forceinline__ void fx_want(const Fx& x, uint32_t p, uint32_t r, bool after) {
    if (!fx_each_def(x, p, r, after, [&](uint32_t d, uint32_t) { if (!x.need[d]) { x.need[d] = 1u; *x.changed = 1u; } })) fx_too_far(x, p);
}
__device__ __forceinline__ void fx_need(const Fx& x, bool first, uint32_t p) {
    if (p >= x.n) return;
    const IrOp& o = x.ops[p];
    if (x.funcs[x.func[p]].flags & (FXF_KEEP | FXF_FAR)) return;
    if (first) { // registers that are read behind a label with several ways to it. The op in front of the label can be nothing
        const bool on = !fx_ends(o.op) && p + 1u < x.n && x.func[p + 1u] == x.func[p];
        for (uint32_t way = 0; way < 2u; way++) {
            const uint32_t to = way ? (on ? p + 1u : FX_NO) : ir_is_branch(o.op) ? fx_to(x, p) : FX_NO;
            if (to == FX_NO || !x.target[to] || x.ways[to] == 1u) continue;
            for (uint32_t regs = x.live[fx_block_of(x, to)] & ~(1u << RSP | 1u << RBP); regs; regs &= regs - 1u) fx_want(x, p, regs & (0u - regs), true);
        }
    }
    const uint32_t cell = x.cell[p];
    for (uint32_t round = 0; round < 3u; round++) {
        if (!x.need[p] && cell != FX_NO && x.entry[p] != FX_NO && fx_stores(o) && (*(volatile uint32_t*)&x.wanted[cell] & fx_overlap((uint32_t)(x.key[x.entry[p]] & 0xFFu) - 1u))) { x.need[p] = 1u; *x.changed = 1u; }
        if (*(volatile uint8_t*)&x.need[p] != 1u) continue;
        x.need[p] = 2u;
        if (cell != FX_NO && x.entry[p] != FX_NO && fx_loads(o)) { atomicOr(&x.wanted[cell], 1u << ((uint32_t)(x.key[x.entry[p]] & 0xFFu) - 1u)); *x.changed = 1u; }
        for (uint32_t regs = x.reads[p] & FX_REGS; regs; regs &= regs - 1u) fx_want(x, p, regs & (0u - regs), false);
        return;
    }
}

// ---- Removing the rest
__device__ __forceinline__ bool fx_gap(const Fx& x, uint32_t p) { const uint8_t op = x.ops[p].op; return op == IR_NOP || (op == IR_NORETURN && x.ops[p].aux) || (op == IR_CLABEL && !(x.funcs[x.func[p]].flags & FXF_EDGE)); } // labels are only for `asm goto`
__device__ __forceinline__ void fx_drop(const Fx& x, uint32_t p) {
    if (p >= x.n) return;
    FxFunc& f = x.funcs[x.func[p]];
    IrOp& o = x.ops[p];
    if (o.op == IR_NOP) return;
    if (!x.need[p] && !(f.flags & (FXF_KEEP | FXF_FAR))) { o = {IR_NOP, 0, 0, 0, 0, 0}; return; }
    if (o.op == IR_ASM_EDGE && !(f.flags & FXF_EDGE)) atomicOr(&f.flags, FXF_EDGE);
}
__device__ __forceinline__ void fx_jumps(const Fx& x, uint32_t p) { // a jump to the next op
    if (p >= x.n || x.ops[p].op != IR_JMP) return;
    const uint32_t to = fx_to(x, p);
    if (to <= p || to - p > 1024u) return;
    uint32_t k = p + 1u;
    while (k < to && fx_gap(x, k)) k++;
    if (k == to) x.need[p] = 3u; // the others still look at the op
}
__device__ __forceinline__ void fx_stay(const Fx& x, uint32_t* stay, uint32_t p) {
    if (p <= x.n) stay[p] = p < x.n && !fx_gap(x, p) && !(x.ops[p].op == IR_JMP && x.need[p] == 3u);
}
__device__ __forceinline__ void fx_place_back(const Fx& x, const uint32_t* before, IrFuncMeta* d_meta, uint32_t* d_bump, uint32_t arena_cap, uint32_t* new_off, uint32_t p) {
    const uint32_t f = p;
    if (f >= x.num_funcs || x.funcs[f].start == x.funcs[f].end) return;
    const FxFunc& fn = x.funcs[f];
    const uint32_t len = before[fn.end] - before[fn.start];
    new_off[f] = len <= fn.n ? fn.from : atomicAdd(d_bump, len);
    if ((uint64_t)new_off[f] + len > arena_cap) { x.funcs[f].flags |= FXF_NO_ROOM; return; } // stays as it was. The batch runs again with a larger arena
    d_meta[fn.job].ir_off = new_off[f]; d_meta[fn.job].ir_len = len;
}
__device__ __forceinline__ void fx_pack(const Fx& x, const uint32_t* stay, const uint32_t* before, const uint32_t* new_off, IrOp* arena, uint32_t p) {
    if (p >= x.n || !stay[p]) return;
    const FxFunc& f = x.funcs[x.func[p]];
    if (f.flags & FXF_NO_ROOM) return;
    IrOp o = x.ops[p];
    if (ir_is_branch(o.op)) o.imm = before[f.start + (uint32_t)o.imm] - before[f.start];
    arena[new_off[x.func[p]] + before[p] - before[f.start]] = o;
}
// What callers need to know, see k_ir_optimize
// Whether a function can have this op and still only return: then nothing outside of it can tell that it ran.
__device__ __forceinline__ bool ir_only_returns(const IrOp& o) {
    const bool frame = (o.flags & 0x30u) == 0;
    switch (o.op) {
        case IR_RET: case IR_NOP: case IR_NORETURN: case IR_CLABEL: case IR_FRESH: case IR_LEAVE: case IR_PUSH: case IR_POP: case IR_PROLOGUE_SUB_RSP: case IR_LEA: case IR_LEA_RIP_RELOC: case IR_MOV_SYM_32S:
        case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSXD_RR: case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16:
        case IR_MOV_RI64: case IR_MOV_RI32: case IR_TEST_RR64: case IR_TEST_RR32: case IR_CMP_RI64: case IR_CMP_RI32: case IR_CMP_RR64: case IR_CMP_RR32: case IR_SETCC: case IR_JMP: case IR_JCC: return true;
        case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM: case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16: return frame && o.r2 == RBP;
        case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8: return frame && o.r1 == RBP && (int64_t)o.imm < 0;
        default: return false;
    }
}
// Whether this op, behind the prologue, would not work in a copy of its function in another frame. `args`: bytes of arguments on the stack that it reads
__device__ __forceinline__ bool ir_not_elsewhere(const IrOp& o, uint32_t& args) {
    bool no = (o.op == IR_INLINE_ASM || o.op == IR_CODE_BYTES) && (o.aux & IR_ONLY_ONCE);
    if (o.op == IR_SUB_RR64 && o.r1 == RSP) no = true; // the stack only shrinks when the function returns
    if (o.op == IR_MOV_MR64 && o.r2 == RSP) no = true;
    const FlowPass::Effect e = FlowPass::effect(o);
    if (!((e.reads | e.writes) >> RBP & 1u) || e.reads == FlowPass::EVERY) return no;
    const int32_t disp = (int32_t)(int64_t)o.imm;
    const bool load = ir_is_frame_load(o) || (o.op == IR_LEA && o.r2 == RBP), store = ir_is_frame_store(o);
    if (!load && !store) return true; // the frame pointer itself
    if (disp >= 0) { // arguments on the stack
        const uint32_t size = o.op == IR_LEA ? o.aux : load ? FlowPass::load_size(o.op) : FlowPass::store_size(o.op);
        if (disp < 16 || size == 0u) no = true;
        args = (uint32_t)disp + size - 16u;
    }
    return no || (store && o.r2 == RBP && o.op != IR_MOVSD_MX && o.op != IR_MOVSS_MX);
}
__device__ __forceinline__ void fx_facts(const Fx& x, const uint32_t* stay, const uint32_t* before, FxFacts* facts, uint32_t p) {
    if (p >= x.n || !stay[p]) return;
    const uint32_t f = x.func[p], i = before[p] - before[x.funcs[f].start];
    const IrOp o = x.ops[p];
    FxFacts& r = facts[f];
    bool no = (x.funcs[f].flags & FXF_KEEP) != 0u;
    if (!ir_only_returns(o)) atomicOr(&r.works, 1u);
    if (ir_is_branch(o.op) && fx_to(x, p) <= p) atomicOr(&r.works, 1u);
    if (o.op == IR_RET) atomicOr(&r.returns, 1u);
    if (i < 3u) { if (no || o.op != (i == 0u ? IR_PUSH : i == 1u ? IR_MOV_RR64 : IR_PROLOGUE_SUB_RSP)) atomicOr(&r.no, 1u); return; }
    if (o.op == IR_INLINE_ASM || o.op == IR_RAW_BYTES) atomicOr(&r.has_asm, 1u);
    if (o.op == IR_CLABEL || o.op == IR_INLINE_ASM) atomicMax(&r.copies, 1u + ir_copy(o));
    uint32_t args = 0u;
    no = no || ir_not_elsewhere(o, args);
    if (args) atomicMax(&r.args, args);
    if (no) atomicOr(&r.no, 1u);
}
__device__ __forceinline__ void fx_tell(const Fx& x, const FxFacts* facts, const IrFuncMeta* d_meta, FuncJob* d_jobs, IrInfo* d_info, uint32_t p) {
    const uint32_t f = p;
    if (f >= x.num_funcs || x.funcs[f].start == x.funcs[f].end) return;
    const uint32_t j = x.funcs[f].job;
    const FxFacts& r = facts[f];
    IrInfo& info = d_info[j];
    info.fits = !r.no && !(x.funcs[f].flags & FXF_NO_ROOM) && d_meta[j].ir_len >= 5u; info.has_asm = r.has_asm != 0u; info.copies = r.copies; info.args = r.args;
    if (!r.works && r.returns) atomicOr(&d_jobs[j].func_flags, FJ_IDLE);
    __threadfence();
    *(volatile uint32_t*)&info.done = 1u;
}

// ============================================================
// Within a group, waiting for the others takes less than a microsecond. A kernel for each step, for all functions, would spend nearly all
// of its time on being started and asked whether it is done.
// ============================================================
static constexpr uint32_t FX_LANES = 256u;
static constexpr uint32_t FX_BUNDLE_FUNCS = 256u, FX_BUNDLE_OPS = 250u; // before copies. Larger ones take longer, and others wait for them
static constexpr uint32_t FX_ROOM = 384u << 10, FX_HEAP = 64u << 20; // bytes for each group. A bundle that needs more takes them from the heap
struct FxHeap { uint32_t lock, used, users, cap; uint32_t gave_up, left_out, turns, epochs, too_far, full, largest, slowest, next; uint32_t clocks[64], times[64], own, own_ops, own_clocks[64], own_times[64]; }; // used, cap: in units of 4096 bytes. gave_up: see FX_PATIENCE. The rest is for HIP_CC_TRACE; own: the slowest bundle, without the time that it waited
struct FxBundle { uint32_t first, num, ops; };

// Memory for a bundle with `total` ops before and `ops` ops after the copies
__host__ __device__ __forceinline__ uint64_t fx_first_bytes(uint32_t total) { return (uint64_t)(total + 1u) * (6u * 4u) + (uint64_t)total * sizeof(FxCall); }
__host__ __device__ __forceinline__ uint32_t fx_table(uint32_t uses) { uint32_t k = 64u; while (k < uses * 2u + 2u) k *= 2u; return k; } // each use of memory adds a cell and a variable, or two cells: it never gets full
__host__ __device__ __forceinline__ uint64_t fx_bytes(uint32_t ops, uint32_t funcs) { return (uint64_t)(ops + 2u) * (sizeof(IrOp) + sizeof(FxV) + sizeof(FxRef) + 24u * 4u + 3u) + (uint64_t)fx_table(ops) * 20u + (uint64_t)funcs * sizeof(FxFacts) + 64u; }

__device__ __forceinline__ uint8_t* fx_alloc(FxHeap* h, uint8_t* heap, uint64_t bytes, uint64_t start) {
    const uint32_t pages = (uint32_t)((bytes + 4095u) >> 12);
    if (pages > h->cap) return nullptr;
    while (!fx_too_long(start)) {
        if (atomicCAS(&h->lock, 0u, 1u) != 0u) { __nanosleep(1024u); continue; }
        __threadfence();
        uint32_t at = *(volatile uint32_t*)&h->used;
        const bool ok = at + pages <= h->cap;
        if (ok) { h->used = at + pages; h->users++; }
        __threadfence();
        atomicExch(&h->lock, 0u);
        if (ok) return heap + (uint64_t)at * 4096u;
        __nanosleep(4096u);
    }
    return nullptr;
}
__device__ __forceinline__ void fx_free(FxHeap* h, uint64_t start) {
    while (atomicCAS(&h->lock, 0u, 1u) != 0u) { if (fx_too_long(start)) return; __nanosleep(1024u); }
    __threadfence();
    if (--h->users == 0u) h->used = 0u;
    __threadfence();
    atomicExch(&h->lock, 0u);
}
// out[i]: the sum of what is before i. Returns the sum of all.
__device__ __forceinline__ uint32_t fx_sums(const uint32_t* in, uint32_t* out, uint32_t n, uint32_t* s_part) {
    const uint32_t lane = threadIdx.x & 31u, w = threadIdx.x >> 5, warps = FX_LANES / 32u;
    const uint32_t rows = (n + 31u) / 32u, each = (rows + warps - 1u) / warps, from = std::min(w * each, rows), to = std::min(from + each, rows);
    uint32_t mine = 0u;
    for (uint32_t r = from; r < to; r++) if (r * 32u + lane < n) mine += in[r * 32u + lane];
    for (int o = 16; o > 0; o >>= 1) mine += __shfl_xor_sync(0xFFFFFFFFu, mine, o);
    if (lane == 0u) s_part[w] = mine;
    __syncthreads();
    uint32_t base = 0u, all = 0u;
    for (uint32_t k = 0; k < warps; k++) { if (k < w) base += s_part[k]; all += s_part[k]; }
    all = uniform(all);
    __syncthreads();
    for (uint32_t r = from; r < to; r++) {
        const uint32_t i = r * 32u + lane, v = i < n ? in[i] : 0u;
        uint32_t sum = v;
        for (int o = 1; o < 32; o <<= 1) { const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, sum, o); if (lane >= (uint32_t)o) sum += up; }
        if (i < n) out[i] = base + sum - v;
        base += __shfl_sync(0xFFFFFFFFu, sum, 31);
    }
    __syncthreads();
    return all;
}

// How many ops each function has, for the host
__global__ void k_ir_flat_sizes(const uint32_t* d_order, uint32_t num, const FuncJob* d_jobs, const IrFuncMeta* d_meta, uint32_t* len) {
    const uint32_t f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= num) return;
    const uint32_t j = d_order[f];
    len[f] = (d_jobs[j].func_flags & 512u) || d_jobs[j].error_code != 0 ? 0u : d_meta[j].ir_len;
}


// What all lanes of a group share. Each step below is a function of its own, so that it only holds the registers that it needs: in one
// large function, a wave needed all 256 and only a few groups fitted on the GPU at once.
struct FxArgs {
    FxCopyArgs c; const uint32_t* d_order; const FxBundle* d_bundles; uint32_t num_bundles; uint32_t* d_next; IrOp* d_arena; uint32_t* d_bump; uint32_t arena_cap;
    IrFuncMeta* d_meta; IrInfo* d_info; uint8_t* d_icf_ok; uint8_t* d_rooms; FxHeap* h; uint8_t* d_heap; bool trace;
};
struct FxShared {
    FxArgs a;
    uint64_t begun;                                      // when the kernel started, see fx_too_long
    uint8_t *first, *rest;                               // memory for the copies, and for the rest
    uint32_t order, num, total, n, num_calls, table, num_fresh, blocks, level; // `order`: of the first function. The others as in Fx; total: ops before the copies
    uint32_t changed, full, entered, count, uses, stop, any, more, decided;
    uint32_t part[FX_LANES / 32u], same[FX_ASKED];
    FxAsked asked[FX_ASKED];
    uint32_t start[FX_BUNDLE_FUNCS + 1u];
    FxFunc funcs[FX_BUNDLE_FUNCS];
    uint32_t clocks[64], times[64], own_clocks[64], own_times[64];
};
__device__ __forceinline__ FxShared& fx_shared() { __shared__ alignas(16) uint8_t s[sizeof(FxShared)]; return *(FxShared*)s; }
template <class T> __device__ __forceinline__ T* fx_same_for_all(T* p) { return (T*)uniform((uint64_t)p); }

// What a step can use. What it doesn't use, the compiler leaves out.
struct FxStep {
    FxArgs a; Fx x; FxFlow w; const uint32_t* start; uint32_t num, total, num_calls;
    uint32_t *func, *size, *what, *copies, *at, *copies_at, *which, *starts, *gen, *kill; FxCall* calls; FxFacts* facts;
};
__device__ __forceinline__ FxStep fx_step_args() {
    FxShared& s = fx_shared();
    FxStep k;
    const FxArgs& a = s.a;
    k.a.c.d_src = fx_same_for_all(a.c.d_src); k.a.c.d_jobs = fx_same_for_all(a.c.d_jobs); k.a.c.d_envs = fx_same_for_all(a.c.d_envs);
    k.a.c.arena = fx_same_for_all(a.c.arena); k.a.c.d_meta = fx_same_for_all(a.c.d_meta); k.a.c.d_icf_canon = fx_same_for_all(a.c.d_icf_canon); k.a.c.d_info = fx_same_for_all(a.c.d_info); k.a.c.total_funcs = uniform(a.c.total_funcs); k.a.c.copy_calls = a.c.copy_calls;
    k.a.d_order = fx_same_for_all(a.d_order); k.a.d_arena = fx_same_for_all(a.d_arena); k.a.d_bump = fx_same_for_all(a.d_bump); k.a.arena_cap = uniform(a.arena_cap); k.a.d_meta = fx_same_for_all(a.d_meta); k.a.d_info = fx_same_for_all(a.d_info); k.a.d_icf_ok = fx_same_for_all(a.d_icf_ok);
    k.num = uniform(s.num); k.total = uniform(s.total); k.num_calls = uniform(s.num_calls); k.start = s.start;
    k.calls = (FxCall*)fx_same_for_all(s.first);
    uint32_t* const f = (uint32_t*)(k.calls + k.total);
    k.func = f; k.size = f + (k.total + 1u); k.what = f + (k.total + 1u) * 2u; k.copies = k.which = f + (k.total + 1u) * 3u; k.at = f + (k.total + 1u) * 4u; k.copies_at = f + (k.total + 1u) * 5u;
    Fx& x = k.x;
    const uint32_t n = uniform(s.n), each = n + 2u, table = uniform(s.table);
    x.n = n; x.funcs = s.funcs; x.num_funcs = k.num; x.changed = &s.changed; x.full = &s.full; x.entered = &s.entered; x.blocks = uniform(s.blocks); x.num_fresh = uniform(s.num_fresh); x.mask = table - 1u;
    uint8_t* const q = fx_same_for_all(s.rest);
    x.ops = (IrOp*)q; x.val = (FxV*)(q + (size_t)each * 16u); x.ref = (FxRef*)(q + (size_t)each * 32u);
    uint32_t* const m = (uint32_t*)(q + (size_t)each * 48u);
    x.func = m; x.ways = m + each; x.only = m + each * 2u; x.touch = m + each * 3u; x.sure = m + each * 4u; x.reads = m + each * 5u; x.inst = m + each * 6u; x.block = m + each * 7u; x.block_at = m + each * 8u; x.live = m + each * 9u;
    x.fresh = m + each * 10u; x.cell = m + each * 11u; x.entry = m + each * 12u; x.writes = m + each * 13u; x.link = m + each * 14u; k.starts = m + each * 15u; k.gen = m + each * 16u; k.kill = m + each * 17u;
    k.w = {k.gen, k.kill, k.starts, x.link, m + each * 18u, m + each * 19u, s.asked, s.same, &s.any, &s.more, &s.decided};
    x.same = m + each * 20u; x.range = (FxRange*)(m + each * 21u); // two words for each, which is enough for all levels
    uint8_t* const b = (uint8_t*)(m + each * 24u);
    x.target = b; x.need = b + each; x.escaped = b + each * 2u;
    x.key = (uint64_t*)(((uint64_t)(b + each * 3u) + 7u) & ~7ull); x.state = (uint32_t*)(x.key + table); x.vote = x.state + table; x.wanted = x.vote + table;
    k.facts = (FxFacts*)(x.wanted + table);
    return k;
}

// The steps, each done for all p below a number, by all lanes
#define FX_STEPS(STEP) \
    STEP(list,        fx_list(k.a.d_order + uniform(s.order), k.num, k.a.c.d_jobs, k.a.c.d_envs, k.a.d_meta, k.a.d_arena, k.x.funcs, s.start, p)) \
    STEP(wait,        fx_wait(k.a.c, k.x.funcs, k.num, k.start, s.begun, p)) \
    STEP(size,        fx_size(k.a.c, k.x.funcs, k.num, k.start, k.total, k.func, k.size, k.what, k.copies, p)) \
    STEP(check,       fx_check(k.x.funcs, k.num, k.start, k.at, k.copies_at, k.x.changed, p)) \
    STEP(calls,       fx_calls(k.a.c, k.x.funcs, k.start, k.total, k.func, k.what, k.at, k.copies_at, k.calls, &s.count, k.which, p)) \
    STEP(copy,        fx_copy(k.a.c, k.x, k.start, k.total, k.func, k.what, k.at, k.calls, k.which, p)) \
    STEP(around,      fx_around(k.x, k.calls, k.num_calls, k.at, k.a.d_icf_ok, p)) \
    STEP(touch,       fx_touch(k.x, k.a.c.d_envs, p)) \
    STEP(returns,     fx_is_fresh(k.x, k.starts, p); if (p < k.x.n) fx_returns(k.x, p)) \
    STEP(list_fresh,  fx_list_fresh(k.x, k.starts, k.x.block, p)) \
    STEP(ranges,      fx_ranges(k.x, p)) \
    STEP(range_up,    fx_range_up(k.x, uniform(s.level), p)) \
    STEP(instances,   fx_instances(k.x, p); k.x.same[p] = p) \
    STEP(no_meeting,  fx_no_meeting(k.x, p)) \
    STEP(meet,        fx_meet(k.x, p)) \
    STEP(clear,       fx_clear(k.x, p)) \
    STEP(targets,     fx_targets(k.x, p)) \
    STEP(blocks,      fx_blocks(k.x, k.starts, p)) \
    STEP(block_at,    fx_block_at(k.x, k.starts, p)) \
    STEP(reach_first, fx_reach_first(k.x, p)) \
    STEP(reach_jumps, fx_reach_jumps(k.x, p)) \
    STEP(reach_link,  fx_reach_link(k.x, p)) \
    STEP(reach_on,    fx_reach_on(k.x, p)) \
    STEP(unreached,   fx_unreached(k.x, p)) \
    STEP(block_use,   fx_block_use(k.x, k.x.blocks, k.gen, k.kill, p); k.x.live[p] = k.gen[p]) \
    STEP(live,        fx_live(k.x, k.gen, k.kill, p)) \
    STEP(defs,        fx_defs(k.x, p); k.x.need[p] = 0u) \
    STEP(popped,      fx_popped(k.x, p)) \
    STEP(unread,      fx_unread(k.x, p)) \
    STEP(no_table,    fx_no_table(k.x, p)) \
    STEP(values,      fx_values(k.x, p)) \
    STEP(enter,       fx_enter(k.x, p)) \
    STEP(no_votes,    fx_no_votes(k.x, p)) \
    STEP(open,        fx_open(k.x, p)) \
    STEP(vote,        fx_vote(k.x, p)) \
    STEP(count,       fx_count(k.x, p)) \
    STEP(link,        fx_link(k.x, false, p)) \
    STEP(link_all,    fx_link(k.x, true, p)) \
    STEP(stale,       fx_stale(k.x, p)) \
    STEP(contradicts, fx_contradicts(k.x, p)) \
    STEP(escapes,     fx_escapes(k.x, p)) \
    STEP(no_values,   fx_no_values(k.x, p)) \
    STEP(decide,      fx_decide(k.x, p)) \
    STEP(question,    fx_question(k.x, p)) \
    STEP(ask,         fx_ask(k.x, k.w, p)) \
    STEP(asked_same,  fx_asked_same(k.w, p)) \
    STEP(flow_first,  fx_flow_first(k.x, k.w, p)) \
    STEP(flow_on,     fx_flow_on(k.x, k.w, p)) \
    STEP(answer,      fx_answer(k.x, k.w, p)) \
    STEP(roots,       fx_roots(k.x, p)) \
    STEP(need_first,  fx_need(k.x, true, p)) \
    STEP(need,        fx_need(k.x, false, p)) \
    STEP(drop,        fx_drop(k.x, p)) \
    STEP(jumps,       fx_jumps(k.x, p)) \
    STEP(stay,        fx_stay(k.x, k.starts, p)) \
    STEP(place_back,  fx_place_back(k.x, k.x.block, k.a.d_meta, k.a.d_bump, k.a.arena_cap, k.gen, p); k.facts[p] = FxFacts{}) \
    STEP(pack,        fx_pack(k.x, k.starts, k.x.block, k.gen, k.a.d_arena, p)) \
    STEP(facts,       fx_facts(k.x, k.starts, k.x.block, k.facts, p)) \
    STEP(tell,        fx_tell(k.x, k.facts, k.a.d_meta, k.a.c.d_jobs, k.a.d_info, p))
#define FX_NAME(name, call) S_##name,
enum FxStepId : uint32_t { FX_STEPS(FX_NAME) NUM_FX_STEPS };
#undef FX_NAME
#define FX_NAME(name, call) #name,
static const char* const FX_STEP_NAMES[] = {FX_STEPS(FX_NAME)};
#undef FX_NAME
static_assert(NUM_FX_STEPS <= 64u);
#define FX_CALL(name, call) if constexpr (ID == S_##name) { call; }
template <uint32_t ID> __device__ __noinline__ void fx_all(uint32_t count) {
    FxShared& s = fx_shared();
    const uint64_t t0 = clock64();
    count = uniform(count);
    {
        const FxStep k = fx_step_args();
        constexpr bool forward = ID == S_values || ID == S_reach_link || ID == S_reach_on || ID == S_flow_on, backward = ID == S_live || ID == S_need;
        if constexpr (forward || backward) {
            // What these find out goes from neighbour to neighbour. So each lane has a piece of the code, in which that takes one time.
            const uint32_t each = (count + FX_LANES - 1u) / FX_LANES, from = std::min(threadIdx.x * each, count), to = std::min(from + each, count);
            for (uint32_t i = from; i < to; i++) { const uint32_t p = forward ? i : to - 1u - (i - from); FX_STEPS(FX_CALL) }
        } else {
            for (uint32_t p = threadIdx.x; p < count; p += FX_LANES) { FX_STEPS(FX_CALL) }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) { const uint32_t c = (uint32_t)(clock64() - t0) >> 4; s.clocks[ID] += c; s.times[ID]++; s.own_clocks[ID] += c; s.own_times[ID]++; }
}
#undef FX_CALL
__device__ __noinline__ uint32_t fx_sum(const uint32_t* in, uint32_t* out, uint32_t n) { return fx_sums(fx_same_for_all(in), fx_same_for_all(out), uniform(n), fx_shared().part); }
// Whether something changed since the last time, for all lanes. After too much time, nothing ever does.
__device__ __noinline__ bool fx_changed(uint32_t& what) {
    FxShared& s = fx_shared();
    __syncthreads();
    const bool r = uniform(*(volatile uint32_t*)&what) != 0u && !uniform(*(volatile uint32_t*)&s.stop);
    __syncthreads();
    if (threadIdx.x == 0u) { what = 0u; if (fx_too_long(s.begun)) { s.stop = 1u; s.a.h->gave_up = 1u; } }
    __syncthreads();
    return r;
}

// Which code can run, and what is in its registers
__device__ __forceinline__ void fx_blocks_of(FxShared& s, uint32_t n) {
    const bool first = threadIdx.x == 0u;
    do {
        fx_all<S_clear>(n);
        fx_all<S_targets>(n);
        fx_all<S_blocks>(n + 1u);
        const FxStep k = fx_step_args();
        const uint32_t blocks = fx_sum(k.starts, k.x.block, n + 1u);
        if (first) s.blocks = blocks;
        __syncthreads();
        fx_all<S_block_at>(n);
        fx_all<S_reach_first>(blocks);
        fx_all<S_reach_jumps>(blocks);
        do { fx_all<S_reach_link>(blocks); fx_all<S_reach_on>(blocks); } while (fx_changed(s.changed));
        fx_all<S_unreached>(n);
    } while (fx_changed(s.changed));
    const uint32_t blocks = uniform(s.blocks);
    auto live = [&]() {
        fx_all<S_block_use>(blocks);
        do { fx_all<S_live>(blocks); fx_all<S_live>(blocks); } while (fx_changed(s.changed));
    };
    live();
    fx_all<S_defs>(n);
    fx_all<S_popped>(n);
    while (true) { fx_all<S_unread>(n); if (!fx_changed(s.changed)) break; live(); }
}
// The values, for what is known about addresses that get out of sight, until that is all
__device__ __forceinline__ void fx_values_of(FxShared& s, uint32_t n, uint32_t& epochs) {
    const uint32_t table = uniform(s.table);
    while (true) {
        epochs++;
        if (threadIdx.x == 0u) fx_step_args().x.val[n] = {0u, FXV_ANY, 0u};
        fx_all<S_no_table>(table);
        for (bool once = true, all = false;; once = false) {
            bool news = once; // else the links led to nothing, and the votes stay as they are
            while (true) { fx_all<S_values>(n); if (!fx_changed(s.changed)) break; news = true; }
            if (news) {
                fx_all<S_enter>(n);
                fx_all<S_no_votes>(table);
                if (fx_changed(s.entered)) fx_all<S_open>(n);
                fx_all<S_vote>(n);
                fx_all<S_count>(n);
                if (all) fx_all<S_link_all>(n); else fx_all<S_link>(n);
                if (fx_changed(s.changed)) continue;
            }
            if (all) break;
            all = true;
            fx_all<S_link_all>(n);
            if (!fx_changed(s.changed)) break;
        }
        fx_all<S_stale>(n);
        fx_all<S_contradicts>(n);
        fx_all<S_escapes>(n);
        if (!fx_changed(s.changed)) return;
        fx_all<S_no_values>(n);
    }
}
// Jumps whose answer follows from others. Returns whether there are any.
__device__ __forceinline__ bool fx_flow_of(FxShared& s, uint32_t n) {
    const uint32_t blocks = uniform(s.blocks);
    fx_all<S_question>(n);
    for (bool more = true; more;) {
        if (threadIdx.x < FX_ASKED) s.asked[threadIdx.x] = {FX_NO, FX_NO};
        __syncthreads();
        fx_all<S_ask>(n);
        more = fx_changed(s.more);
        if (!fx_changed(s.any)) break;
        fx_all<S_asked_same>(FX_ASKED);
        fx_all<S_flow_first>(blocks);
        do fx_all<S_flow_on>(blocks); while (fx_changed(s.changed));
        fx_all<S_answer>(n);
    }
    return fx_changed(s.decided);
}

// Leaves 64 registers for each lane, so that as many groups as possible fit on the GPU at once. The number is how many waves
// (AMD) or groups (NVIDIA) a core has to hold.
#if defined(__HIP_PLATFORM_NVIDIA__)
#define FX_PER_CORE 4
#else
#define FX_PER_CORE 16
#endif
__global__ __launch_bounds__(FX_LANES, FX_PER_CORE) void k_ir_flat(FxArgs a)
{
    FxShared& s = fx_shared();
    const uint32_t t = threadIdx.x;
    const bool first = t == 0u;
    if (first) { s.a = a; s.begun = wall_clock64(); s.stop = 0u; }
    if (t < 64u) s.clocks[t] = s.times[t] = 0u;
    __syncthreads();
    while (true) {
        if (first) {
            const uint32_t bundle = atomicAdd(a.d_next, 1u);
            s.begun = wall_clock64(); // FX_PATIENCE is for one bundle, not for all that a block takes
            s.stop = 0u;
            s.num = 0u;
            if (bundle < a.num_bundles) { const FxBundle b = a.d_bundles[bundle]; s.order = b.first; s.num = b.num; s.total = b.ops; }
            s.changed = s.full = s.entered = s.count = s.uses = s.any = s.more = s.decided = s.n = s.num_calls = s.num_fresh = s.blocks = 0u; s.table = 1u; s.first = s.rest = nullptr;
        }
        __syncthreads();
        const uint32_t num = uniform(s.num), total = uniform(s.total);
        if (!num) break;
        const uint64_t t0 = clock64();
        uint32_t turns = 0u, epochs = 0u;
        if (t < 64u) s.own_clocks[t] = s.own_times[t] = 0u;
        __syncthreads();

        // ---- 1. Copies
        fx_all<S_list>(num);
        if (first) { uint32_t sum = 0u; for (uint32_t f = 0; f <= num; f++) { const uint32_t v = f < num ? s.start[f] : 0u; s.start[f] = sum; sum += v; } }
        __syncthreads();
        fx_all<S_wait>(total);
        __threadfence(); // pairs with the one before `done` is set
        const uint64_t first_bytes = (fx_first_bytes(total) + 15u) & ~15ull;
        const bool all_heap = first_bytes > FX_ROOM / 2u;
        bool held = all_heap;
        uint8_t* const room = a.d_rooms + (size_t)blockIdx.x * FX_ROOM;
        // In one piece with what is needed after the copies: who waits for memory never has any. Copies stop at INLINE_MAX_CALLER.
        if (first) s.first = all_heap ? fx_alloc(a.h, a.d_heap, first_bytes + fx_bytes(std::max(total, +INLINE_MAX_CALLER), num), s.begun) : room;
        __syncthreads();
        auto leave_out = [&]() { // no memory: these functions stay as they are
            for (uint32_t p = t; p < num; p += FX_LANES) { IrInfo& info = a.d_info[s.funcs[p].job]; info.fits = 0u; __threadfence(); *(volatile uint32_t*)&info.done = 1u; }
            if (first) atomicAdd(&a.h->left_out, num);
            __syncthreads();
        };
        if (!uniform((uint64_t)s.first)) { leave_out(); continue; }
        uint32_t n = 0u;
        for (uint32_t again = 0; again < 2u; again++) {
            fx_all<S_size>(total + 1u);
            const FxStep k = fx_step_args();
            n = fx_sum(k.size, k.at, total + 1u);
            fx_sum(k.copies, k.copies_at, total + 1u);
            fx_all<S_check>(num);
            if (!fx_changed(s.changed)) break;
        }
        if (first) {
            s.n = n; s.table = fx_table(n);
            s.rest = s.first + first_bytes;
            if (!all_heap && first_bytes + fx_bytes(n, num) > FX_ROOM) s.rest = fx_alloc(a.h, a.d_heap, fx_bytes(n, num), s.begun);
        }
        __syncthreads();
        const uint64_t rest = uniform((uint64_t)s.rest);
        if (!rest) { leave_out(); continue; }
        held = held || rest != (uint64_t)(room + first_bytes);
        fx_all<S_calls>(total);
        const uint32_t num_calls = uniform(s.count);
        if (first) s.num_calls = num_calls;
        __syncthreads();
        fx_all<S_copy>(n);
        fx_all<S_around>(num_calls);
        // The table only has to be as large as what uses it.
        { const Fx x = fx_step_args().x; uint32_t uses = 0u; for (uint32_t p = t; p < n; p += FX_LANES) uses += fx_loads(x.ops[p]) || fx_stores(x.ops[p]); if (uses) atomicAdd(&s.uses, uses); }
        __syncthreads();
        const uint32_t table = std::min(fx_table(n), fx_table(uniform(s.uses)));
        if (first) s.table = table;
        __syncthreads();

        // ---- 2. to 6.
        fx_all<S_touch>(n);
        fx_all<S_returns>(n + 1u);
        { const FxStep k = fx_step_args(); const uint32_t fresh = fx_sum(k.starts, k.x.block, n + 1u); if (first) s.num_fresh = fresh; }
        __syncthreads();
        fx_all<S_list_fresh>(n);
        const uint32_t fresh = uniform(s.num_fresh);
        fx_all<S_ranges>(fresh);
        for (uint32_t level = 1u; fresh && fx_level_size(fresh, level - 1u) > 1u; level++) {
            if (first) s.level = level;
            __syncthreads();
            fx_all<S_range_up>(fx_level_size(fresh, level));
        }
        fx_all<S_instances>(n);
        fx_all<S_no_meeting>(table);
        fx_all<S_meet>(n);
        while (true) {
            turns++;
            fx_blocks_of(s, n);
            fx_values_of(s, n, epochs);
            fx_all<S_decide>(n);
            if (fx_changed(s.changed)) continue;
            if (!fx_flow_of(s, n)) break;
        }

        // ---- 7. What is needed
        fx_all<S_roots>(n);
        fx_all<S_need_first>(n);
        do fx_all<S_need>(n); while (fx_changed(s.changed));
        if (uniform(s.full)) { for (uint32_t p = t; p < num; p += FX_LANES) s.funcs[p].flags |= FXF_KEEP; __syncthreads(); }
        fx_all<S_drop>(n);
        fx_all<S_jumps>(n);
        fx_all<S_stay>(n + 1u);
        { const FxStep k = fx_step_args(); fx_sum(k.starts, k.x.block, n + 1u); }
        fx_all<S_place_back>(num);
        fx_all<S_pack>(n);
        fx_all<S_facts>(n);
        __threadfence();
        fx_all<S_tell>(num);
        if (first) {
            if (held) fx_free(a.h, s.begun);
            if (s.full) atomicAdd(&a.h->full, 1u);
            if (a.trace) {
                for (uint32_t f = 0; f < num; f++) if (s.funcs[f].flags & FXF_FAR) atomicAdd(&a.h->too_far, 1u);
                uint32_t own = 0u; // the slowest one without the time that it waited for others
                for (uint32_t k = 0; k < 64u; k++) if (k != S_wait) own += s.own_clocks[k] >> 6;
                if (own > atomicMax(&a.h->own, own)) { a.h->own_ops = n; for (uint32_t k = 0; k < 64u; k++) { a.h->own_clocks[k] = s.own_clocks[k] >> 6; a.h->own_times[k] = s.own_times[k]; } }
                atomicAdd(&a.h->turns, turns); atomicAdd(&a.h->epochs, epochs); atomicMax(&a.h->largest, n); atomicMax(&a.h->slowest, (uint32_t)((clock64() - t0) >> 10));
            }
        }
        __syncthreads();
    }
    if (a.trace && t < 64u) { atomicAdd(&a.h->clocks[t], s.clocks[t] >> 6); atomicAdd(&a.h->times[t], s.times[t]); }
}
