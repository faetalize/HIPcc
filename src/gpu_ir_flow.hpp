#pragma once
#include "common.hpp"
#include "gpu_ir.hpp"

// ============================================================
// The optimizer: follows values through a function, rewrites its code with them and removes what isn't needed
// ============================================================
// A forward data-flow analysis of the IR, before registers are assigned to variables. It knows for each register, pushed
// value and stack slot whether it is a constant, is not a certain constant, is a copy of a slot, or is the address
// of a part of the frame, and which branches that decides. A label starts with what all branches to it agree on. A part of the
// frame whose address got out of sight ("escaped") has no known values any more.
//
// When all of that is known, the pass goes over the code once more with -O2 and rewrites each op with it: see rewritten().
// What is no longer needed then is found from the end of the code to its start: see sweep_unused() and folded().
// With -O2, that runs again after opt_regalloc_warp() has assigned the registers: see k_ir_finish.
//
// All 32 lanes of a warp run the same steps on the same function; loops over the table of values are split
// between them.

enum FlowKind : uint8_t {
    FV_TOP,     // anything
    FV_CONST,   // v
    FV_NE,      // anything but v
    FV_FRAME,   // the address RBP + v, in object `obj`
    FV_PTR,     // anything, maybe an address in the objects of the bit mask v
    FV_COPY,    // the value of slot `loc`, extended as `ext` says. While rewriting, a slot can be one, too: then
                // it holds the low bytes of that
    FV_PRED     // 1 if slot `loc` holds v, else 0; `ext` = 1: the other way round
};
enum : uint8_t { FX_WHOLE, FX_ZERO, FX_SIGN, FX_LOW }; // FX_LOW: the bytes above can be anything

struct alignas(16) FlowVal {
    uint64_t v;
    uint32_t kind : 3, ext : 2, loc : 9, obj : 6;
    uint32_t id : 12;       // of a fact at a label: whose value it is
    __device__ __forceinline__ bool same(const FlowVal& o) const { return v == o.v && kind == o.kind && ext == o.ext && loc == o.loc && obj == o.obj; }
};
__device__ __forceinline__ FlowVal flow_val(uint32_t kind, uint64_t v = 0, uint32_t ext = 0, uint32_t loc = 0, uint32_t obj = 0) {
    FlowVal x;
    x.v = v; x.kind = kind; x.ext = ext; x.loc = loc; x.obj = obj; x.id = 0;
    return x;
}
static constexpr uint32_t FLOW_VALS   = 256; // 16 registers, FLOW_PUSHES pushed values, then stack slots
static constexpr uint32_t FLOW_PUSHES = 32;
static constexpr uint32_t FLOW_SLOT0  = 16 + FLOW_PUSHES;
static constexpr uint32_t FLOW_OBJS   = 63;  // object 63 stands for all that don't fit the table
static constexpr uint32_t FLOW_NEST   = 8;   // calls inside the arguments of calls
static constexpr uint32_t FLOW_SCRATCH_BYTES = 384u * 1024u; // for each warp

// Loads from and stores to the frame of the function
__device__ __forceinline__ bool ir_is_load(uint8_t op) { return (op >= IR_MOV_RM64 && op <= IR_MOVZX_RM16) || op == IR_MOVSD_XM || op == IR_MOVSS_XM; }
__device__ __forceinline__ bool ir_is_store(uint8_t op) { return (op >= IR_MOV_MR64 && op <= IR_MOV_MR8) || op == IR_MOVSD_MX || op == IR_MOVSS_MX; }
__device__ __forceinline__ bool ir_is_frame_load(const IrOp& o) { return o.r2 == RBP && !(o.flags & 0x30u) && ir_is_load(o.op); }
__device__ __forceinline__ bool ir_is_frame_store(const IrOp& o) { return o.r1 == RBP && !(o.flags & 0x30u) && ir_is_store(o.op); }

struct FlowLabel {
    uint64_t esc;
    uint32_t pos;       // of its op
    uint32_t facts;     // index of its first fact
    uint32_t count, cap;
    int32_t  depth;
    uint32_t level, reached;
    int32_t  nest[FLOW_NEST];
};

struct FlowSmem {
    FlowVal  val[FLOW_VALS];
    uint64_t slot_objs[FLOW_VALS];
    uint32_t slot_key[FLOW_VALS]; // RBP offset * 4 + log2 of the size
    int32_t  obj_base[64];
    uint32_t obj_size[64];
    IrOp     window[32];
    int32_t  nest[FLOW_NEST];
    uint32_t live[FLOW_VALS / 32u];
    uint8_t  mark[FLOW_VALS];
};

// For a value that all lanes have: the compiler then keeps it in scalar registers and branches without masks.
template <typename T> __device__ __forceinline__ T uniform(T v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__HIP_PLATFORM_AMD__) // a hint only, and NVIDIA has no scalar registers to use
    static_assert(sizeof(T) % 4u == 0u);
    uint32_t w[sizeof(T) / 4u];
    __builtin_memcpy(w, &v, sizeof(T));
    for (uint32_t& x : w) x = __builtin_amdgcn_readfirstlane(x);
    __builtin_memcpy(&v, w, sizeof(T));
#endif
    return v;
}
// The value of lane 0, for all lanes of the warp
__device__ __forceinline__ uint32_t from_lane_0(uint32_t v) {
#if defined(__HIP_PLATFORM_NVIDIA__)
    return __shfl_sync(0xFFFFFFFFu, v, 0);
#else
    return uniform(v); // takes it from the first lane that runs
#endif
}
__device__ __forceinline__ uint32_t lanes_where(bool b) { return __ballot_sync(0xFFFFFFFFu, b); }
__device__ __forceinline__ uint64_t or_of_lanes(uint64_t v) {
    if (!lanes_where(v != 0u)) return 0u;
    for (int o = 16; o > 0; o >>= 1) v |= __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return uniform(v);
}

__device__ __forceinline__ uint64_t flow_mask(uint32_t bytes) { return bytes >= 8u ? ~0ULL : (1ULL << (bytes * 8u)) - 1ULL; }
__device__ __forceinline__ uint64_t flow_extend(uint64_t raw, uint32_t bytes, uint8_t ext) {
    if (bytes >= 8u) return raw;
    raw &= flow_mask(bytes);
    if (ext == FX_SIGN && (raw >> (bytes * 8u - 1u) & 1u)) raw |= ~flow_mask(bytes);
    return raw;
}

// The ops around the call at `i` that prepare the stack: [first, first + begins) and (i, i + ends], see
// begin_aligned_call(). `args`: bytes of arguments on the stack
struct IrCallSite { uint32_t first, begins, ends, args; };
__device__ __forceinline__ bool ir_call_site(const IrOp* ops, uint32_t n, uint32_t i, IrCallSite& c) {
    c = {0u, 4u, 1u, 0u};
    if (i + 1u < n && ops[i + 1u].op == IR_ADD_RI64 && ops[i + 1u].r1 == RSP) { c.begins = 5u; c.ends = 2u; c.args = (uint32_t)ops[i + 1u].imm; }
    const uint32_t e = i + c.ends;
    if (e >= n || ops[e].op != IR_MOV_RM64 || ops[e].r1 != RSP || ops[e].r2 != RSP) return false;
    for (uint32_t a = i; a-- > 2u && i - a < 128u;) {
        if (ops[a].op != IR_AND_RI64 || ops[a].r1 != RSP) continue;
        c.first = a - 2u;
        const bool more = ops[a + 2u].op == IR_SUB_RI64 && ops[a + 2u].r1 == RSP;
        return ops[a - 2u].op == IR_MOV_RR64 && ops[a - 2u].r1 == R11 && ops[a - 2u].r2 == RSP && ops[a - 1u].op == IR_SUB_RI64 && ops[a - 1u].r1 == RSP &&
               ops[a + 1u].op == IR_MOV_MR64 && ops[a + 1u].r1 == RSP && more == (c.args != 0u) && (!more || (ops[a + 2u].imm == c.args && (int64_t)ops[a].imm == -16));
    }
    return false;
}

// Everything here is inlined into one kernel, and the larger functions are only called in one place: the state
// then lives in registers. In the memory of the stack, each step took ten times as long.
struct FlowPass {
    FlowSmem& m;
    IrOp* ops;
    uint32_t n, lane;
    // scratch memory
    uint32_t* tables;       // of `words` words each, then the ones for the labels
    uint32_t words, labels_at, facts_at;
    uint32_t num_labels, num_facts, max_facts;

    uint32_t nids;          // used part of val
    uint32_t nobjs;
    uint32_t steps;         // ops looked at
    uint64_t esc;
    int32_t  depth;         // pushed values
    int32_t  before_call;   // depth when R11 last got RSP, see begin_aligned_call()
    uint32_t level;
    bool     failed;
    // the 32 ops around the current one
    uint32_t window_at, targets, reached, taken, falls;

    // What the last comparison says: nothing, all, or only whether both sides are equal
    enum : uint32_t { FL_UNKNOWN, FL_KNOWN, FL_PRED, FL_NOT_EQUAL };
    uint32_t fl_kind, fl_loc, fl_bytes, fl_inv;
    uint64_t fl_a, fl_b;

    // For rewritten()
    bool     rewriting;
    uint32_t bools;         // registers that are 1 if a condition holds and 0 if not, while the flags still say which
    uint64_t bool_cc;       // 4 bits for each: the condition
    uint32_t tested;        // the flags stand for a test of such a register, which is gone: its condition, or NONE
    uint32_t sext, zext;    // registers whose upper half is known: copies of bit 31, or 0
    uint32_t bytes_only;    // registers that are below 256
    bool     padded;        // the last IRF_PAD
    bool     kernel;        // compiled for a kernel, whose stack is aligned to 8 bytes
    uint32_t result, result_bytes; // the register that the flags describe as after a comparison with 0, or NONE

    static constexpr uint32_t ALL = 0xFFFFFFFFu, NONE = 0xFFFFFFFFu;

    __device__ __forceinline__ uint32_t* target_bits() const { return tables; }              // a bit for each op that is jumped to
    __device__ __forceinline__ uint32_t* target_rank() const { return tables + words; }      // labels before each word of target_bits
    __device__ __forceinline__ uint32_t* reached_bits() const { return tables + words * 2u; } // a bit for each op that can run
    __device__ __forceinline__ uint32_t* taken_bits() const { return tables + words * 3u; }  // ... for each conditional jump that can jump
    __device__ __forceinline__ uint32_t* falls_bits() const { return tables + words * 4u; }  // ... that can go on
    __device__ __forceinline__ uint32_t* dirty_bits() const { return tables + words * 5u; }  // labels that changed since the code after them was read
    __device__ __forceinline__ FlowLabel* labels() const { return (FlowLabel*)(tables + labels_at); }
    __device__ __forceinline__ FlowVal* facts() const { return (FlowVal*)(tables + facts_at); }

    __device__ __forceinline__ FlowPass(FlowSmem& mem, IrOp* o, uint32_t len, uint32_t ln) : m(mem), ops(o), n(len), lane(ln) {}

    __device__ __forceinline__ static FlowVal top() { return flow_val(FV_TOP); }
    __device__ __forceinline__ static FlowVal constant(uint64_t v) { return flow_val(FV_CONST, v); }
    __device__ __forceinline__ static FlowVal not_value(uint64_t v) { return flow_val(FV_NE, v); }
    __device__ __forceinline__ static FlowVal maybe_ptr(uint64_t mask) { return flow_val(mask ? FV_PTR : FV_TOP, mask); }
    __device__ __forceinline__ static uint64_t objs_of(const FlowVal& x) {
        return x.kind == FV_FRAME ? 1ULL << x.obj : x.kind == FV_PTR ? x.v : 0ULL;
    }
    // The result of an operation that is not followed; it can still be an address.
    __device__ __forceinline__ static FlowVal derived(const FlowVal& a, const FlowVal& b = top()) { return maybe_ptr(objs_of(a) | objs_of(b)); }
    __device__ __forceinline__ static bool overlaps(int64_t a, int64_t an, int64_t b, int64_t bn) { return a < b + bn && b < a + an; }

    __device__ __forceinline__ static uint32_t key(int32_t disp, uint32_t size) { return (uint32_t)disp << 2 | (size == 8u ? 3u : size >> 1); }
    __device__ __forceinline__ int32_t disp_at(uint32_t i) const { return (int32_t)m.slot_key[i] >> 2; }
    __device__ __forceinline__ uint32_t size_at(uint32_t i) const { return 1u << (m.slot_key[i] & 3u); }
    __device__ __forceinline__ int32_t disp_of(uint32_t id) const { return (int32_t)uniform(m.slot_key[id]) >> 2; }
    __device__ __forceinline__ uint32_t size_of(uint32_t id) const { return 1u << (uniform(m.slot_key[id]) & 3u); }
    __device__ __forceinline__ bool is_marked(uint32_t id) const { return uniform((uint32_t)m.mark[id]) != 0u; }
    __device__ __forceinline__ FlowVal val(uint32_t id) const { return uniform(m.val[id]); }
    __device__ __forceinline__ void set(uint32_t id, const FlowVal& x) { if (lane == 0u) m.val[id] = x; __syncwarp(); }
    // The ids of this lane that are slots
    __device__ __forceinline__ bool is_slot(uint32_t i) const { return i >= FLOW_SLOT0 && i < nids; }

    __device__ __forceinline__ void flush_window() {
        if (window_at == NONE) return;
        if (lane == 0u) {
            const uint32_t w = window_at >> 5;
            reached_bits()[w] |= reached; taken_bits()[w] |= taken; falls_bits()[w] |= falls;
        }
        reached = taken = falls = 0u;
    }
    __device__ __forceinline__ void open_window(uint32_t i) {
        const uint32_t base = i & ~31u;
        if (base == window_at) return;
        flush_window();
        if (base + lane < n) m.window[lane] = ops[base + lane];
        targets = uniform(target_bits()[base >> 5]);
        window_at = base;
        __syncwarp();
    }

    // ---- What escaped ----
    // Drops what is known about escaped slots. An address in one of them has escaped, too.
    __device__ __forceinline__ void escape(uint64_t objs) {
        esc |= objs;
        for (;;) {
            uint64_t more = 0;
            for (uint32_t i = lane; i < nids; i += 32u) {
                if (!is_slot(i) || !(m.slot_objs[i] & esc)) continue;
                more |= objs_of(m.val[i]);
                m.val[i] = top();
            }
            __syncwarp();
            more = or_of_lanes(more & ~esc);
            if (!more) break;
            esc |= more;
        }
        // Values that are defined by the content of such a slot
        for (uint32_t i = lane; i < nids; i += 32u) {
            const FlowVal x = m.val[i];
            if ((x.kind == FV_COPY || x.kind == FV_PRED) && (m.slot_objs[x.loc] & esc)) m.val[i] = top();
        }
        __syncwarp();
        if (fl_kind == FL_PRED && (uniform(m.slot_objs[fl_loc]) & esc)) fl_kind = FL_UNKNOWN;
    }
    // The addresses that are stored in these objects
    __device__ __forceinline__ uint64_t contents(uint64_t objs) const {
        uint64_t r = 0;
        for (uint32_t i = lane; i < nids; i += 32u) if (is_slot(i) && (m.slot_objs[i] & objs)) r |= objs_of(m.val[i]);
        return or_of_lanes(r);
    }

    // ---- Objects and slots of the frame ----
    __device__ __forceinline__ uint64_t objects_at(int32_t disp, uint32_t size) const {
        const uint32_t lo = lanes_where(lane < nobjs && overlaps(disp, size, m.obj_base[lane], m.obj_size[lane]));
        const uint32_t hi = nobjs > 32u ? lanes_where(lane + 32u < nobjs && overlaps(disp, size, m.obj_base[lane + 32u], m.obj_size[lane + 32u])) : 0u;
        return (uint64_t)hi << 32 | lo;
    }
    __device__ __forceinline__ uint32_t object(int32_t base, uint32_t size) {
        if (size == 0u) size = 1024u; // of unknown size, like in opt_regalloc_warp()
        for (uint32_t w = 0; w < nobjs; w += 32u) {
            const uint32_t hit = lanes_where(w + lane < nobjs && m.obj_base[w + lane] == base && m.obj_size[w + lane] == size);
            if (hit) return w + (uint32_t)__ffs((int)hit) - 1u;
        }
        if (nobjs >= FLOW_OBJS) return 63u;
        const uint32_t o = nobjs++;
        if (lane == 0u) { m.obj_base[o] = base; m.obj_size[o] = size; }
        for (uint32_t i = lane; i < nids; i += 32u) if (is_slot(i) && overlaps(disp_at(i), size_at(i), base, size)) m.slot_objs[i] |= 1ULL << o;
        __syncwarp();
        return o;
    }
    __device__ __forceinline__ uint32_t find_slot(int32_t disp, uint32_t size) const {
        for (uint32_t w = 32u; w < nids; w += 32u) {
            const uint32_t i = w + lane, hit = lanes_where(is_slot(i) && m.slot_key[i] == key(disp, size));
            if (hit) return w + (uint32_t)__ffs((int)hit) - 1u;
        }
        return 0u;
    }
    // The slot of `size` bytes at RBP + disp, or 0 if there is no room for it. `objs`: objects_at() of it
    __device__ __forceinline__ uint32_t slot(int32_t disp, uint32_t size, uint64_t objs) {
        const uint32_t old = find_slot(disp, size);
        if (old || nids >= FLOW_VALS) return old;
        const uint32_t id = nids++;
        if (lane == 0u) { m.slot_key[id] = key(disp, size); m.slot_objs[id] = objs | 1ULL << 63; m.val[id] = top(); m.mark[id] = 0; }
        __syncwarp();
        return id;
    }
    // What is known about slot id, also as a part of a larger one that holds a constant.
    __device__ __forceinline__ FlowVal content(uint32_t id) const {
        const FlowVal x = val(id);
        if (x.kind != FV_TOP) return x;
        const int32_t disp = disp_of(id);
        const uint32_t size = size_of(id);
        for (uint32_t w = 32u; w < nids && size < 8u; w += 32u) {
            const uint32_t k = w + lane, hit = lanes_where(is_slot(k) && m.val[k].kind == FV_CONST && disp_at(k) <= disp && disp_at(k) + (int32_t)size_at(k) >= disp + (int32_t)size);
            if (!hit) continue;
            const uint32_t from = w + (uint32_t)__ffs((int)hit) - 1u;
            return constant(val(from).v >> ((uint32_t)(disp - disp_of(from)) * 8u) & flow_mask(size));
        }
        return x;
    }
    // [disp, disp + size) gets a new content.
    __device__ __forceinline__ void overwrite(int32_t disp, int64_t size) {
        uint32_t any = 0u;
        for (uint32_t i = lane; i - lane < nids; i += 32u) {
            const bool gone = is_slot(i) && overlaps(disp_at(i), size_at(i), disp, size);
            if (gone) { m.val[i] = top(); m.mark[i] = 1u; }
            any |= lanes_where(gone);
        }
        __syncwarp();
        if (!any) return;
        for (uint32_t i = lane; i < nids; i += 32u) {
            const FlowVal x = m.val[i];
            if ((x.kind == FV_COPY || x.kind == FV_PRED) && m.mark[x.loc]) m.val[i] = top();
        }
        __syncwarp();
        if (fl_kind == FL_PRED && is_marked(fl_loc)) fl_kind = FL_UNKNOWN;
        for (uint32_t i = lane; i < nids; i += 32u) m.mark[i] = 0u;
        __syncwarp();
    }

    // ---- Values ----
    // With what is known by now about the slot that the value refers to.
    __device__ __forceinline__ FlowVal resolved(const FlowVal& x) const {
        if (x.kind != FV_COPY && x.kind != FV_PRED) return x;
        const FlowVal s = val(x.loc);
        if (x.kind == FV_COPY) return s.kind == FV_CONST && x.ext != FX_LOW ? constant(flow_extend(s.v, size_of(x.loc), x.ext)) : x;
        if (s.kind == FV_CONST) return constant((s.v == x.v) != (x.ext != 0));
        return s.kind == FV_NE && s.v == x.v ? constant(x.ext != 0) : x;
    }
    __device__ __forceinline__ FlowVal reg(uint32_t r) const { return r < 16u && r != RSP && r != RBP ? resolved(val(r)) : top(); }

    // The low `bytes` bytes of x, extended.
    __device__ __forceinline__ FlowVal extended(FlowVal x, uint32_t bytes, uint8_t ext) const {
        if (x.kind == FV_CONST) return constant(flow_extend(x.v, bytes, ext));
        if (x.kind == FV_PRED) return x;
        if (x.kind == FV_COPY) {
            const uint32_t s = size_of(x.loc);
            if (s == bytes) { x.ext = ext; return x; }
            return s < bytes && x.ext != FX_LOW && (x.ext == FX_ZERO || ext == FX_SIGN) ? x : top(); // the first already fits
        }
        return derived(x);
    }
    // x as the content of a slot of `bytes` bytes.
    __device__ __forceinline__ FlowVal stored(const FlowVal& x, uint32_t bytes) const {
        if (x.kind == FV_CONST) return constant(x.v & flow_mask(bytes));
        if (x.kind == FV_PRED) return x;
        if (bytes == 8u && (x.kind == FV_NE || objs_of(x))) return x;
        if (x.kind == FV_COPY) {
            const FlowVal s = val(x.loc);
            const uint32_t sb = size_of(x.loc);
            if (s.kind == FV_NE && (sb == bytes || (sb < bytes && s.v == 0u && x.ext != FX_LOW))) return s;
        }
        return top();
    }

    // ---- Flags ----
    __device__ __forceinline__ void compare(FlowVal x, FlowVal y, uint32_t bytes) {
        fl_kind = FL_UNKNOWN;
        if (x.kind == FV_CONST && y.kind == FV_CONST) {
            fl_kind = FL_KNOWN; fl_a = x.v & flow_mask(bytes); fl_b = y.v & flow_mask(bytes); fl_bytes = bytes;
            return;
        }
        // Whether they are equal is all that is known in the other cases.
        if (x.kind == FV_CONST) { const FlowVal t = x; x = y; y = t; }
        if (y.kind != FV_CONST) return;
        const uint64_t c = y.v & flow_mask(bytes);
        if (x.kind == FV_NE && bytes == 8u && x.v == c) fl_kind = FL_NOT_EQUAL;
        else if (x.kind == FV_FRAME && bytes == 8u && c == 0u) fl_kind = FL_NOT_EQUAL;
        else if (x.kind == FV_PRED) {
            fl_kind = c > 1u ? FL_NOT_EQUAL : FL_PRED;
            fl_loc = x.loc; fl_a = x.v; fl_inv = x.ext ^ (c == 0u ? 1u : 0u);
        } else if (x.kind == FV_COPY) {
            const uint32_t s = size_of(x.loc);
            if (s > bytes || (s < bytes && x.ext == FX_LOW)) return;
            const uint64_t raw = c & flow_mask(s);
            const FlowVal known = val(x.loc);
            const bool never = (flow_extend(raw, s, x.ext) & flow_mask(bytes)) != c || (known.kind == FV_NE && known.v == raw);
            fl_kind = never ? FL_NOT_EQUAL : FL_PRED;
            fl_loc = x.loc; fl_a = raw; fl_inv = 0;
        }
    }
    // 1 or 0 if the condition is known to hold or not, else -1
    __device__ __forceinline__ int condition(uint8_t cc) const {
        if (fl_kind == FL_NOT_EQUAL) return cc == CC_E ? 0 : cc == CC_NE ? 1 : -1;
        if (fl_kind != FL_KNOWN) return -1;
        const uint64_t a = fl_a, b = fl_b;
        const int64_t sa = (int64_t)flow_extend(a, fl_bytes, FX_SIGN), sb = (int64_t)flow_extend(b, fl_bytes, FX_SIGN);
        switch (cc) {
            case CC_E:  return a == b;
            case CC_NE: return a != b;
            case CC_B:  return a < b;
            case CC_AE: return a >= b;
            case CC_BE: return a <= b;
            case CC_A:  return a > b;
            case CC_L:  return sa < sb;
            case CC_GE: return sa >= sb;
            case CC_LE: return sa <= sb;
            case CC_G:  return sa > sb;
            case CC_S:  return (int)((a - b) >> (fl_bytes * 8u - 1u) & 1u);
            case CC_NS: return (int)(~(a - b) >> (fl_bytes * 8u - 1u) & 1u);
            default:    return -1;
        }
    }

    // ---- Labels ----
    __device__ __forceinline__ uint32_t label_of(uint32_t i) const {
        return uniform(target_rank()[i >> 5]) + (uint32_t)__popc(uniform(target_bits()[i >> 5]) & ((1u << (i & 31u)) - 1u));
    }
    // What holds in both cases.
    __device__ __forceinline__ static FlowVal join(const FlowVal& a, const FlowVal& b) {
        if (a.same(b)) return a;
        if (const uint64_t objs = objs_of(a) | objs_of(b)) return maybe_ptr(objs);
        if (a.kind == FV_CONST && b.kind == FV_CONST) return a.v && b.v ? not_value(0) : top();
        if (a.kind == FV_CONST && b.kind == FV_NE) return a.v != b.v ? b : top();
        if (a.kind == FV_NE && b.kind == FV_CONST) return a.v != b.v ? a : top();
        return top();
    }
    __device__ __forceinline__ uint32_t next_dirty(uint32_t from, uint32_t words) const {
        for (uint32_t w = from >> 5; w < words; w++) {
            uint32_t d = uniform(dirty_bits()[w]);
            if (w == from >> 5) d &= 0xFFFFFFFFu << (from & 31u);
            if (d) return w * 32u + (uint32_t)__ffs((int)d) - 1u;
        }
        return NONE;
    }

    // Control can get to op i with the current values.
    __device__ __forceinline__ void arrive(uint32_t i) {
        const uint32_t l = label_of(i);
        FlowLabel& lb = labels()[l];
        bool changed = false;
        if (!uniform(lb.reached)) {
            uint32_t count = 0;
            for (uint32_t w = 0; w < nids; w += 32u) count += (uint32_t)__popc(lanes_where(w + lane < nids && m.val[w + lane].kind != FV_TOP));
            const uint32_t room = max_facts - num_facts;
            const uint32_t cap = count <= room ? (count + 8u <= room ? count + 8u : room) : 0u;
            uint64_t e = esc;
            if (count > cap) { // no memory for them: nothing is known at this label
                uint64_t objs = 0;
                for (uint32_t k = lane; k < nids; k += 32u) objs |= objs_of(m.val[k]);
                e |= or_of_lanes(objs);
                count = 0;
            } else {
                uint32_t at = num_facts;
                for (uint32_t w = 0; w < nids; w += 32u) { // without gaps
                    const bool mine = w + lane < nids && m.val[w + lane].kind != FV_TOP;
                    const uint32_t all = lanes_where(mine);
                    if (mine) {
                        FlowVal x = m.val[w + lane];
                        x.id = w + lane;
                        facts()[at + (uint32_t)__popc(all & ((1u << lane) - 1u))] = x;
                    }
                    at += (uint32_t)__popc(all);
                }
            }
            if (lane == 0u) { lb.esc = e; lb.facts = num_facts; lb.count = count; lb.cap = cap; lb.depth = depth; lb.level = level; lb.reached = 1u; }
            if (lane < level) lb.nest[lane] = m.nest[lane];
            num_facts += cap;
            changed = true;
        } else {
            if (uniform(lb.depth) != depth || uniform(lb.level) != level) { failed = true; return; }
            const uint32_t base = uniform(lb.facts), count = uniform(lb.count), cap = uniform(lb.cap);
            const uint64_t old_esc = uniform(lb.esc);
            uint64_t new_esc = old_esc | esc;
            bool mine = false;
            for (uint32_t k = lane; k < count; k += 32u) {
                FlowVal f = facts()[base + k];
                const uint32_t id = f.id;
                f.id = 0;
                m.mark[id] = 1u;
                FlowVal j = join(f, m.val[id]);
                if (!j.same(f)) { mine = true; j.id = id; facts()[base + k] = j; }
            }
            __syncwarp();
            // Addresses that the label does not know yet
            uint32_t added = 0u;
            uint64_t lost = 0;
            for (uint32_t w = 0; w < nids; w += 32u) {
                const uint32_t k = w + lane;
                const uint64_t objs = k < nids && !m.mark[k] ? objs_of(m.val[k]) : 0ULL;
                const uint32_t all = lanes_where(objs != 0u);
                if (objs) {
                    const uint32_t at = count + added + (uint32_t)__popc(all & ((1u << lane) - 1u));
                    if (at < cap) { FlowVal x = maybe_ptr(objs); x.id = k; facts()[base + at] = x; }
                    else lost |= objs;
                }
                added += (uint32_t)__popc(all);
                if (k < nids) m.mark[k] = 0u;
            }
            __syncwarp();
            if (added) {
                new_esc |= or_of_lanes(lost);
                const uint32_t now = count + added < cap ? count + added : cap;
                if (now != count) { changed = true; if (lane == 0u) lb.count = now; }
            }
            changed = changed || new_esc != old_esc || lanes_where(mine) != 0u;
            if (changed && lane == 0u) lb.esc = new_esc;
        }
        if (changed && lane == 0u) dirty_bits()[l >> 5] |= 1u << (l & 31u);
        __syncwarp();
    }
    // Continues with what is known at label l.
    __device__ __forceinline__ void enter(uint32_t l) {
        const FlowLabel& lb = labels()[l];
        for (uint32_t k = lane; k < nids; k += 32u) m.val[k] = top();
        __syncwarp();
        const uint32_t base = uniform(lb.facts), count = uniform(lb.count);
        for (uint32_t k = lane; k < count; k += 32u) { FlowVal f = facts()[base + k]; const uint32_t id = f.id; f.id = 0; m.val[id] = f; }
        depth = uniform(lb.depth); level = uniform(lb.level); before_call = -1;
        if (lane < level) m.nest[lane] = lb.nest[lane];
        fl_kind = FL_UNKNOWN;
        if (lane == 0u) dirty_bits()[l >> 5] &= ~(1u << (l & 31u));
        __syncwarp();
        esc = uniform(lb.esc);
    }

    // The results of a division of constants
    __device__ __forceinline__ bool divided(const IrOp& o, uint64_t& q, uint64_t& r) const {
        const FlowVal lo = reg(RAX), hi = reg(RDX), by = reg(o.r1);
        if (o.op == IR_MUL64 || lo.kind != FV_CONST || hi.kind != FV_CONST || by.kind != FV_CONST) return false;
        const bool wide = o.op == IR_IDIV64 || o.op == IR_DIV64, sign = o.op == IR_IDIV64 || o.op == IR_IDIV32;
        const uint64_t mask = flow_mask(wide ? 8u : 4u), a = lo.v & mask, d = by.v & mask, top_half = hi.v & mask;
        const uint32_t bits = wide ? 63u : 31u;
        if (d == 0u || top_half != (sign && (a >> bits & 1u) ? mask : 0u)) return false; // the result might not fit
        if (sign) {
            const int64_t sa = (int64_t)flow_extend(a, wide ? 8u : 4u, FX_SIGN), sd = (int64_t)flow_extend(d, wide ? 8u : 4u, FX_SIGN);
            if (sd == -1) return false; // can overflow
            q = (uint64_t)(sa / sd) & mask; r = (uint64_t)(sa % sd) & mask;
        } else { q = a / d; r = a % d; }
        return true;
    }

    // Where op i jumps to, or NONE. The slot `refine` holds `if_taken` there, and `if_not` after the op.
    struct Next { uint32_t to; bool falls; uint32_t refine; FlowVal if_taken, if_not; };

    __device__ __forceinline__ static uint32_t load_size(uint8_t op) {
        return op == IR_MOV_RM64 || op == IR_MOVSD_XM ? 8u : op == IR_MOV_RM32 || op == IR_MOVSXD_RM || op == IR_MOVSS_XM ? 4u : op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16 ? 2u : 1u;
    }
    __device__ __forceinline__ static uint32_t store_size(uint8_t op) {
        return op == IR_MOV_MR64 || op == IR_MOVSD_MX ? 8u : op == IR_MOV_MR32 || op == IR_MOVSS_MX ? 4u : op == IR_MOV_MR16 ? 2u : 1u;
    }

    // Runs op i. First finds out what it does to registers, slots and addresses, then does that.
    __device__ __forceinline__ Next step(uint32_t i, const IrOp& o) {
        Next next{NONE, true, 0u, top(), top()};
        const int32_t disp = (int32_t)(int64_t)o.imm;
        const uint8_t op = o.op;
        const bool xmm_load = op == IR_MOVSD_XM || op == IR_MOVSS_XM, xmm_store = op == IR_MOVSD_MX || op == IR_MOVSS_MX;
        const bool load = (op >= IR_MOV_RM64 && op <= IR_MOVZX_RM16) || xmm_load, store = (op >= IR_MOV_MR64 && op <= IR_MOV_MR8) || xmm_store;

        uint32_t to_reg = 16u, to_id = 0u;          // gets reg_val; gets id_val, after the overwriting
        FlowVal reg_val = top(), id_val = top();
        uint64_t escapes = 0, inside = 0;           // objects that escape, and those whose contents do
        int32_t gone_at = 0; int64_t gone = 0;      // part of the frame that is overwritten
        uint64_t fresh = 0;                         // objects that nobody knows any more
        uint32_t regs_read = 0u; uint32_t regs_after = 0u; // of calls and asm; 1: all are lost, 2: they may be the same
        int32_t args_from = 0, args_to = 0;         // pushed values that a call takes
        bool compares = false, flags_lost = false;
        uint32_t bytes = 8u;
        FlowVal x = top(), y = top();

        // The operands
        uint32_t ra = o.r1, rb = o.r2;
        if (op == IR_REP_MOVSB || op == IR_REP_STOSB) { ra = RCX; rb = RDI; }
        else if (op == IR_CQO || op == IR_CDQ) ra = RAX;
        else if (op >= IR_SHL_CL64 && op <= IR_SAR_CL32) rb = RCX;
        else if (op == IR_IDIV64 || op == IR_DIV64 || op == IR_MUL64 || op == IR_IDIV32 || op == IR_DIV32) { ra = RAX; rb = RDX; }
        const bool has_operands = op != IR_JCC && op != IR_JMP && op != IR_SETCC && op != IR_FRESH && op != IR_CALL_SYM && op != IR_MOV_RI64 && op != IR_MOV_RI32 && op != IR_NOP && op != IR_CLABEL;
        const FlowVal a = has_operands ? reg(ra) : top(), b = has_operands ? reg(rb) : top();

        if ((load && !xmm_load && o.r1 == RSP) || (op == IR_MOV_RR64 && (o.r1 == RSP || o.r2 == RSP))) {
            if (op == IR_MOV_RR64) {
                if (o.r1 == RSP) failed = true;
                else if (o.r1 == R11) before_call = depth;
                else { args_from = 0; args_to = depth; } // emit_alloca() copies them
                to_reg = o.r1;
            } else if (o.r2 == RSP) {
                if (!level) failed = true;
                else depth = uniform(m.nest[--level]);
            } // else the end of an array of variable length, which is not in `depth`
        } else if (load || store) {
            const uint32_t base = load ? o.r2 : o.r1;
            const FlowVal& at = load ? b : a;
            bytes = load ? load_size(op) : store_size(op);
            if (store && !xmm_store) x = b;
            if (o.flags & 0x30u) escapes = objs_of(x);
            else if (base == RSP) {
                const int32_t d = depth - 1 - (disp >> 3);
                const bool known = !(disp & 7) && bytes == 8u && d >= 0 && d < (int32_t)FLOW_PUSHES;
                if (load) { if (known) x = resolved(val(16u + (uint32_t)d)); }
                else if (known) { to_id = 16u + (uint32_t)d; id_val = x; }
                else {
                    escapes = objs_of(x);
                    const int32_t last = depth - 1 - ((disp + (int32_t)bytes - 1) >> 3);
                    for (int32_t k = last < 0 ? 0 : last; k <= d && k < (int32_t)FLOW_PUSHES; k++) set(16u + (uint32_t)k, top());
                }
            } else if (base == RBP || at.kind == FV_FRAME) {
                const int32_t where = base == RBP ? disp : (int32_t)((int64_t)at.v + disp);
                const uint64_t objs = objects_at(where, bytes);
                const bool open = ((objs | 1ULL << 63) & esc) != 0;
                const uint32_t id = open ? 0u : slot(where, bytes, objs);
                if (load) {
                    // Only a part of an address, or an address together with something else
                    uint64_t part = 0;
                    for (uint32_t k = lane; !open && k < nids; k += 32u) if (is_slot(k) && k != id && overlaps(disp_at(k), size_at(k), where, bytes)) part |= objs_of(m.val[k]);
                    if (!open) escapes = or_of_lanes(part);
                    if (id) {
                        const uint8_t ext = op == IR_MOVSXD_RM || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16 ? FX_SIGN : bytes == 8u ? FX_WHOLE : FX_ZERO;
                        const FlowVal s = content(id);
                        x = s.kind == FV_CONST ? constant(flow_extend(s.v, bytes, ext)) : s.kind == FV_PRED || objs_of(s) ? resolved(s) : flow_val(FV_COPY, 0, ext, id);
                    }
                } else {
                    id_val = stored(x, bytes);
                    if (!objs_of(id_val)) escapes = objs_of(x);
                    if (id_val.kind == FV_PRED && overlaps(disp_of(id_val.loc), size_of(id_val.loc), where, bytes)) id_val = top();
                    gone_at = where; gone = bytes;
                    to_id = id; // also without a value, for sweep_unused()
                    if (rewriting && id && !xmm_store) {
                        if (x.kind == FV_COPY) {
                            const uint32_t s = size_of(x.loc);
                            if (!overlaps(disp_of(x.loc), s, where, bytes) && (s >= bytes || x.ext == FX_ZERO || x.ext == FX_SIGN)) id_val = x;
                        } else if ((x.kind == FV_TOP || x.kind == FV_NE) && !is_callee_saved(o.r2)) { // from now on, the register is a copy of the slot
                            to_reg = o.r2;
                            reg_val = flow_val(FV_COPY, 0, bytes == 8u ? FX_WHOLE : FX_LOW, id);
                        }
                    }
                    if (!id) escapes |= objs_of(id_val);
                }
            } else if (at.kind == FV_PTR) {
                if (load) inside = at.v; else escapes = at.v | objs_of(x);
            } else if (store) escapes = objs_of(x);
            if (xmm_load) escapes |= objs_of(x);
            else if (load) { to_reg = o.r1; reg_val = x; }
        } else switch (op) {
            case IR_NOP: case IR_ASM_BARRIER: case IR_CLABEL: case IR_ASM_SYM: case IR_LEAVE:
            case IR_MOVSD_RR: case IR_MOVSS_RR: case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
            case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS: case IR_PXOR_XX: case IR_CVTSS2SD: case IR_CVTSD2SS: break;
            case IR_UD2: case IR_RET: case IR_NORETURN: next.falls = false; break;
            case IR_FRESH: gone_at = disp; gone = o.aux; fresh = objects_at(disp, o.aux); break;
            case IR_PROLOGUE_SUB_RSP: depth = 0; level = 0; break;
            case IR_PUSH:
                if (depth < (int32_t)FLOW_PUSHES) { to_id = 16u + (uint32_t)depth; id_val = a; } else escapes = objs_of(a);
                depth++;
                break;
            case IR_POP:
                if (--depth < 0) { failed = true; break; }
                to_reg = o.r1;
                if (depth < (int32_t)FLOW_PUSHES) { to_id = 16u + (uint32_t)depth; reg_val = resolved(val(to_id)); }
                break;
            case IR_MOV_RR64: to_reg = o.r1; reg_val = o.r2 == RBP ? flow_val(FV_FRAME, 0, 0, 0, 63) : b; break;
            case IR_MOV_RR32: case IR_MOVSXD_RR: case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16:
                to_reg = o.r1;
                reg_val = extended(b, op == IR_MOV_RR32 || op == IR_MOVSXD_RR ? 4u : op == IR_MOVSX_RR8 || op == IR_MOVZX_RR8 ? 1u : 2u, op == IR_MOVSXD_RR || op == IR_MOVSX_RR8 || op == IR_MOVSX_RR16 ? FX_SIGN : FX_ZERO);
                break;
            case IR_MOV_RI64: to_reg = o.r1; reg_val = constant(o.imm); break;
            case IR_MOV_RI32: to_reg = o.r1; reg_val = constant(o.imm & 0xFFFFFFFFull); break;
            case IR_LEA:
                to_reg = o.r1;
                if (o.r2 == RBP) {
                    reg_val = flow_val(FV_FRAME, (uint64_t)(int64_t)disp, 0, 0, object(disp, o.aux));
                    if (o.flags & IRF_ESCAPES) escapes = objs_of(reg_val);
                } else if (o.r2 != RSP) {
                    reg_val = b.kind == FV_FRAME || b.kind == FV_CONST ? b : derived(b);
                    if (reg_val.kind == FV_FRAME || reg_val.kind == FV_CONST) reg_val.v += (uint64_t)(int64_t)disp;
                }
                break;
            case IR_LEA_RIP_RELOC: to_reg = o.r1; reg_val = o.r2 == REL_SYM ? top() : not_value(0); break;
            case IR_MOV_RIP_GOT: case IR_MOV_SYM_32S: to_reg = o.r1; break;
            case IR_TLS_ADDR: to_reg = o.r1; flags_lost = true; break;

            case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
            case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32: case IR_IMUL_RRI64:
            case IR_ADD_RI64: case IR_SUB_RI64: case IR_AND_RI64: case IR_OR_RI64: case IR_XOR_RI64:
            case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32: {
                flags_lost = true;
                enum { ADD, SUB, AND, OR, XOR, MUL };
                const uint32_t what = op == IR_ADD_RR64 || op == IR_ADD_RR32 || op == IR_ADD_RI64 || op == IR_ADD_RI32 ? ADD : op == IR_SUB_RR64 || op == IR_SUB_RR32 || op == IR_SUB_RI64 || op == IR_SUB_RI32 ? SUB :
                                      op == IR_AND_RR64 || op == IR_AND_RR32 || op == IR_AND_RI64 || op == IR_AND_RI32 ? AND : op == IR_OR_RR64 || op == IR_OR_RR32 || op == IR_OR_RI64 || op == IR_OR_RI32 ? OR :
                                      op == IR_XOR_RR64 || op == IR_XOR_RR32 || op == IR_XOR_RI64 || op == IR_XOR_RI32 ? XOR : MUL;
                const bool wide = (op >= IR_ADD_RR64 && op <= IR_XOR_RR64) || (op >= IR_ADD_RI64 && op <= IR_XOR_RI64) || op == IR_IMUL_RR64 || op == IR_IMUL_RRI64;
                const bool two_regs = (op >= IR_ADD_RR64 && op <= IR_XOR_RR64) || (op >= IR_ADD_RR32 && op <= IR_XOR_RR32) || op == IR_IMUL_RR64 || op == IR_IMUL_RR32;
                if (o.r1 == RSP) {
                    if (op == IR_SUB_RR64) break; // an array of variable length or alloca()
                    if (op == IR_AND_RI64) {      // a call starts
                        if (level >= FLOW_NEST || before_call < 0) { failed = true; break; }
                        if (lane == 0u) m.nest[level] = before_call;
                        level++;
                        before_call = -1;
                        __syncwarp();
                        break;
                    }
                    const int32_t to = op == IR_ADD_RI64 ? depth - disp / 8 : depth + disp / 8;
                    if ((op != IR_ADD_RI64 && op != IR_SUB_RI64) || (disp & 7) || to < 0) { failed = true; break; }
                    const int32_t lo = depth < to ? depth : to, hi = depth < to ? to : depth;
                    if ((int32_t)lane >= lo && (int32_t)lane < hi) m.val[16u + lane] = top();
                    __syncwarp();
                    depth = to;
                    break;
                }
                to_reg = o.r1;
                const FlowVal& p = op == IR_IMUL_RRI64 ? b : a;
                const FlowVal q = two_regs ? b : constant(o.imm);
                reg_val = derived(p, q);
                if (two_regs && o.r1 == o.r2 && (what == XOR || what == SUB)) reg_val = constant(0);
                else if (p.kind == FV_CONST && q.kind == FV_CONST) {
                    const uint64_t v = what == ADD ? p.v + q.v : what == SUB ? p.v - q.v : what == AND ? p.v & q.v : what == OR ? p.v | q.v : what == XOR ? p.v ^ q.v : p.v * q.v;
                    reg_val = constant(wide ? v : v & 0xFFFFFFFFull);
                } else if (wide && p.kind == FV_FRAME && q.kind == FV_CONST && (what == ADD || what == SUB)) {
                    reg_val = p; reg_val.v = what == ADD ? p.v + q.v : p.v - q.v;
                } else if (wide && q.kind == FV_FRAME && p.kind == FV_CONST && what == ADD) {
                    reg_val = q; reg_val.v = p.v + q.v;
                } else if (what == AND && ((p.kind == FV_CONST && p.v == 0u) || (q.kind == FV_CONST && q.v == 0u))) reg_val = constant(0);
                // The flags are those of a comparison of the result with 0, for the conditions that rewritten() leaves to them.
                if (what != MUL) { compares = true; x = reg_val; y = constant(0); bytes = wide ? 8u : 4u; }
                break;
            }
            case IR_CMP_RR64: case IR_CMP_RR32: compares = true; x = a; y = b; bytes = op == IR_CMP_RR64 ? 8u : 4u; break;
            case IR_CMP_RI64: case IR_CMP_RI32: compares = true; x = a; y = constant(o.imm); bytes = op == IR_CMP_RI64 ? 8u : 4u; break;
            case IR_TEST_RR64: case IR_TEST_RR32:
                compares = true; y = constant(0); bytes = op == IR_TEST_RR64 ? 8u : 4u;
                if (o.r1 == o.r2) x = a;
                else if (a.kind == FV_CONST && b.kind == FV_CONST) x = constant(a.v & b.v);
                break;
            case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64: case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32: case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64: {
                flags_lost = true;
                to_reg = o.r1;
                const bool wide = op < IR_SHL_CL32 || op > IR_SAR_CL32, by_imm = op >= IR_SHL_I64;
                reg_val = derived(a);
                if (a.kind == FV_CONST && (by_imm || b.kind == FV_CONST)) {
                    const uint32_t s = (by_imm ? (uint32_t)o.r2 : (uint32_t)b.v) & (wide ? 63u : 31u);
                    const uint64_t v = wide ? a.v : a.v & 0xFFFFFFFFull;
                    const int64_t sv = wide ? (int64_t)v : (int64_t)(int32_t)v;
                    const uint64_t r = op == IR_SHL_CL64 || op == IR_SHL_CL32 || op == IR_SHL_I64 ? v << s : op == IR_SHR_CL64 || op == IR_SHR_CL32 || op == IR_SHR_I64 ? v >> s : (uint64_t)(sv >> s);
                    reg_val = constant(wide ? r : r & 0xFFFFFFFFull);
                }
                break;
            }
            case IR_NEG64: case IR_NOT64: case IR_NEG32: case IR_NOT32: {
                flags_lost = true;
                to_reg = o.r1;
                const uint64_t v = op == IR_NEG64 || op == IR_NEG32 ? 0u - a.v : ~a.v;
                reg_val = a.kind == FV_CONST ? constant(op == IR_NEG64 || op == IR_NOT64 ? v : v & 0xFFFFFFFFull) : derived(a);
                break;
            }
            case IR_CQO: case IR_CDQ:
                to_reg = RDX;
                if (a.kind == FV_CONST) reg_val = constant(!(op == IR_CQO ? a.v >> 63 : a.v >> 31 & 1u) ? 0ull : op == IR_CQO ? ~0ull : 0xFFFFFFFFull);
                break;
            case IR_IDIV64: case IR_DIV64: case IR_MUL64: case IR_IDIV32: case IR_DIV32:
                flags_lost = true;
                reg_val = derived(derived(a, b), reg(o.r1));
                to_reg = RAX;
                if (uint64_t q, r; divided(o, q, r)) { reg_val = constant(q); to_id = RDX; id_val = constant(r); break; }
                to_id = RDX; id_val = reg_val; // the ids below 16 are the registers
                break;
            case IR_SETCC: {
                const int c = condition(o.r1);
                to_reg = o.r2;
                if (c >= 0) reg_val = constant((uint64_t)c);
                else if (fl_kind == FL_PRED && (o.r1 == CC_E || o.r1 == CC_NE)) reg_val = flow_val(FV_PRED, fl_a, fl_inv ^ (o.r1 == CC_NE ? 1u : 0u), fl_loc);
                break;
            }
            case IR_JMP: next.to = (uint32_t)o.imm; next.falls = false; break;
            case IR_ASM_EDGE: next.to = (uint32_t)o.imm; break;
            case IR_JCC: {
                const int c = condition(o.r1);
                if (c != 0) { taken |= 1u << (i & 31u); next.to = (uint32_t)o.imm; }
                if (c != 1) falls |= 1u << (i & 31u);
                next.falls = c != 1;
                if (c >= 0 || fl_kind != FL_PRED || (o.r1 != CC_E && o.r1 != CC_NE)) break;
                // The slot holds the value on one side, and something else on the other.
                const FlowVal before = val(fl_loc), equal = constant(fl_a), other = before.kind == FV_NE && before.v == 0u ? before : not_value(fl_a);
                const bool equal_if_taken = (o.r1 == CC_E) != (fl_inv != 0);
                next.refine = fl_loc;
                next.if_taken = equal_if_taken ? equal : other;
                next.if_not = equal_if_taken ? other : equal;
                flags_lost = true;
                break;
            }
            case IR_CALL_SYM: case IR_CALL_R64: {
                static constexpr uint32_t FIRST[8] = {0xFFFFu, 0u, 1u << RDI, 1u << RDI | 1u << RSI, 1u << RDI | 1u << RSI | 1u << RDX, 1u << RDI | 1u << RSI | 1u << RDX | 1u << RCX,
                                                      1u << RDI | 1u << RSI | 1u << RDX | 1u << RCX | 1u << R8, 1u << RDI | 1u << RSI | 1u << RDX | 1u << RCX | 1u << R8 | 1u << R9};
                regs_read = 1u << RBX | 0xF000u;
                for (uint32_t k = 0; k < 8u; k++) if (o.r2 == k) regs_read |= FIRST[k];
                // Arguments on the stack belong to the callee.
                args_to = depth;
                args_from = o.aux & IRC_PLAIN ? std::max(0, depth - (int32_t)(o.aux >> IRC_ARGS_SHIFT)) : level ? uniform(m.nest[level - 1u]) : 0;
                regs_after = 1u;
                flags_lost = true;
                break;
            }
            case IR_INLINE_ASM: case IR_RAW_BYTES: case IR_CODE_BYTES: regs_read = o.aux ? o.aux & 0xFFFFu : 0xFFFFu; regs_after = 2u; flags_lost = true; break;
            case IR_REP_MOVSB: case IR_REP_STOSB: // a: RCX, b: RDI
                if (op == IR_REP_MOVSB) inside = objs_of(reg(RSI));
                if (b.kind == FV_FRAME && a.kind == FV_CONST) { gone_at = (int32_t)b.v; gone = (int64_t)a.v; }
                else escapes = objs_of(b);
                to_reg = RDI; reg_val = derived(b);
                to_id = RCX; id_val = constant(0);
                break;
            case IR_BSWAP32: case IR_BSWAP64: to_reg = o.r1; reg_val = derived(a); break;
            case IR_BSR32: case IR_BSR64: case IR_BSF32: case IR_BSF64: case IR_POPCNT32: case IR_POPCNT64: to_reg = o.r1; flags_lost = true; break;
            case IR_MOVQ_XR: case IR_MOVD_XR: case IR_CVTSI2SD64: case IR_CVTSI2SS64: escapes = objs_of(b); break;
            case IR_MOVQ_RX: case IR_MOVD_RX: case IR_CVTTSD2SI64: case IR_CVTTSS2SI64: to_reg = o.r1; break;
            case IR_UCOMISD: case IR_UCOMISS: flags_lost = true; break;
            default: failed = true; break;
        }
        if (failed) return next;

        if (compares) compare(x, y, bytes);
        else if (flags_lost) fl_kind = FL_UNKNOWN;
        if (inside) escapes |= contents(inside);
        if (regs_read || args_to > args_from) {
            uint64_t objs = lane < 16u && (regs_read >> lane & 1u) ? objs_of(m.val[lane]) : 0ULL;
            const bool arg = (int32_t)lane >= args_from && (int32_t)lane < args_to;
            if (arg) { objs |= objs_of(m.val[16u + lane]); if (regs_after) m.val[16u + lane] = top(); }
            escapes |= or_of_lanes(objs);
        }
        if (escapes & ~esc) escape(escapes);
        if (regs_after) {
            if (lane < 16u) m.val[lane] = regs_after == 1u ? top() : maybe_ptr(objs_of(m.val[lane]) & ~esc);
            __syncwarp();
        }
        if (gone > 0) overwrite(gone_at, gone);
        esc &= ~fresh;
        if (to_id && !(to_id >= FLOW_SLOT0 && (uniform(m.slot_objs[to_id]) & esc))) set(to_id, id_val);
        if (to_reg < 16u && to_reg != RSP && to_reg != RBP) {
            // The slot that was just read can have escaped by that.
            if ((reg_val.kind == FV_COPY || reg_val.kind == FV_PRED) && (uniform(m.slot_objs[reg_val.loc]) & esc)) reg_val = top();
            set(to_reg, reg_val);
        }
        if (op == IR_REP_MOVSB) set(RSI, derived(val(RSI))); // is behind what it copied
        return next;
    }

    // ---- Rewriting ----
    // The conditions that are read from the flags after op i, one bit each. The flags never live on at a label.
    __device__ __forceinline__ uint32_t flag_uses(uint32_t i) const {
        uint32_t uses = 0u;
        for (uint32_t k = i + 1u; k < n && k < i + 24u; k++) {
            if (is_target(k)) return uses;
            const IrOp o = op_at(k); // not rewritten yet, but that keeps what needs the flags
            if (o.op == IR_SETCC || o.op == IR_JCC) { uses |= 1u << o.r1; continue; }
            const Effect e = effect(o);
            if ((e.writes & FLAGS) || e.reads == EVERY || o.op == IR_JMP || o.op == IR_RET || o.op == IR_UD2 || o.op == IR_NORETURN) return uses;
            if (o.op == IR_INLINE_ASM || o.op == IR_RAW_BYTES || o.op == IR_CODE_BYTES || o.op == IR_TLS_ADDR) break;
        }
        return ALL;
    }
    static constexpr uint32_t CC_EQUAL = 1u << CC_E | 1u << CC_NE, CC_UNSIGNED = CC_EQUAL | 1u << CC_B | 1u << CC_AE | 1u << CC_BE | 1u << CC_A;
    // A register that is a copy of slot `loc`, or 16. Best is `wish`.
    __device__ __forceinline__ uint32_t holder(uint32_t loc, uint32_t wish) const {
        const uint32_t hits = lanes_where(lane < 16u && lane != RSP && lane != RBP && m.val[lane].kind == FV_COPY && m.val[lane].loc == loc);
        return !hits ? 16u : hits >> wish & 1u ? wish : (uint32_t)__ffs((int)hits) - 1u;
    }
    // The move that extends the low `bytes` bytes of register s to d
    __device__ __forceinline__ static uint8_t extension(uint32_t bytes, uint32_t ext) {
        const bool sign = ext == FX_SIGN;
        return bytes == 8u ? IR_MOV_RR64 : bytes == 4u ? (sign ? IR_MOVSXD_RR : IR_MOV_RR32) : bytes == 2u ? (sign ? IR_MOVSX_RR16 : IR_MOVZX_RR16) : sign ? IR_MOVSX_RR8 : IR_MOVZX_RR8;
    }
    __device__ __forceinline__ static uint8_t extending_load(uint32_t bytes, uint32_t ext) {
        const bool sign = ext == FX_SIGN;
        return bytes == 8u ? IR_MOV_RM64 : bytes == 4u ? (sign ? IR_MOVSXD_RM : IR_MOV_RM32) : bytes == 2u ? (sign ? IR_MOVSX_RM16 : IR_MOVZX_RM16) : sign ? IR_MOVSX_RM8 : IR_MOVZX_RM8;
    }
    __device__ __forceinline__ static bool fits_imm32(uint64_t v) { return (int64_t)v == (int64_t)(int32_t)v; }
    __device__ __forceinline__ static IrOp nothing() { return {IR_NOP, 0, 0, 0, 0, 0}; }

    // Op i in a cheaper form that does the same: it leaves the same value in each register, slot and flag that is still
    // read. What it no longer uses can turn out to be unused.
    __device__ __forceinline__ IrOp rewritten(uint32_t i, IrOp o) {
        const uint8_t op = o.op;
        const bool gpr_load = op >= IR_MOV_RM64 && op <= IR_MOVZX_RM16, gpr_store = op >= IR_MOV_MR64 && op <= IR_MOV_MR8;
        const bool load = gpr_load || op == IR_MOVSD_XM || op == IR_MOVSS_XM, store = gpr_store || op == IR_MOVSD_MX || op == IR_MOVSS_MX;
        // `mov $0` is an xor, which changes the flags.
        auto constant_in = [&](uint8_t r, uint64_t v) { return v != 0u || flag_uses(i) == 0u ? IrOp{IR_MOV_RI64, r, 0, 0, 0, v} : o; };
        auto copied = [&](uint8_t d, uint8_t s) { return d == s ? nothing() : IrOp{IR_MOV_RR64, d, s, 0, 0, 0}; };

        if (load || store) {
            if (o.flags & 0x30u) return o;
            const uint32_t bytes = load ? load_size(op) : store_size(op);
            uint8_t& base = load ? o.r2 : o.r1;
            if (base == RSP) return o;
            int32_t where = (int32_t)(int64_t)o.imm;
            if (base != RBP) {
                const FlowVal at = val(base);
                if (at.kind != FV_FRAME) return o;
                where = (int32_t)((int64_t)at.v + where);
            }
            if ((objects_at(where, bytes) | 1ULL << 63) & esc) return o; // others can use it, or it is volatile
            base = RBP;
            o.imm = (uint64_t)(int64_t)where;
            const uint32_t id = gpr_load || gpr_store ? find_slot(where, bytes) : 0u;
            if (!id) return o;
            if (gpr_store) { // does it hold that already?
                const FlowVal x = o.r2 == RSP || o.r2 == RBP ? top() : val(o.r2);
                return x.kind == FV_COPY && x.loc == id ? nothing() : o;
            }
            if (o.r1 == RSP || o.r1 == RBP || is_callee_saved(o.r1)) return o; // the last: an asm saves them around itself, and objtool looks for that
            const uint32_t ext = op == IR_MOVSXD_RM || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16 ? FX_SIGN : bytes == 8u ? FX_WHOLE : FX_ZERO;
            const FlowVal s = content(id);
            if (s.kind == FV_CONST) return constant_in(o.r1, flow_extend(s.v, bytes, (uint8_t)ext));
            uint32_t from = id;
            uint32_t q = holder(id, o.r1);
            if (s.kind == FV_COPY) {
                const uint32_t have = size_of(s.loc);
                if (have < bytes) { // the slot holds an extended smaller one
                    if (bytes != 8u && !(s.ext == FX_ZERO || ext == FX_SIGN)) return o;
                    if (q == 16u) {
                        q = holder(s.loc, o.r1);
                        if (q < 16u) return {extension(have, s.ext), o.r1, (uint8_t)q, 0, 0, 0};
                        return {extending_load(have, s.ext), o.r1, RBP, 0, 0, (uint64_t)(int64_t)disp_of(s.loc)};
                    }
                } else {
                    from = s.loc;
                    if (q == 16u) q = holder(from, o.r1);
                }
            }
            if (q < 16u) {
                const FlowVal x = val(q);
                return size_of(x.loc) == bytes && x.ext == ext ? copied(o.r1, (uint8_t)q) : IrOp{extension(bytes, ext), o.r1, (uint8_t)q, 0, 0, 0};
            }
            o.imm = (uint64_t)(int64_t)disp_of(from);
            return o;
        }

        // The flags of a comparison are still there after it was turned into 0 or 1.
        const bool zero_test = ((op == IR_TEST_RR64 || op == IR_TEST_RR32) && o.r1 == o.r2) || ((op == IR_CMP_RI64 || op == IR_CMP_RI32) && o.imm == 0u);
        if (zero_test && (bools >> o.r1 & 1u)) { tested = (uint32_t)(bool_cc >> (o.r1 * 4u) & 15u); return nothing(); }
        if (zero_test && result == o.r1) { // the op before has set them already
            const uint32_t bytes = op == IR_TEST_RR64 || op == IR_CMP_RI64 ? 8u : 4u;
            const uint32_t same = bytes == result_bytes ? CC_EQUAL | 1u << CC_S | 1u << CC_NS : bytes > result_bytes ? CC_EQUAL : 0u;
            if (same && !(flag_uses(i) & ~same)) return nothing();
        }
        // With a known upper half, comparing the lower one is enough. Extending it can turn out to be unused then.
        if ((op == IR_TEST_RR64 && o.r1 == o.r2) || op == IR_CMP_RI64 || op == IR_CMP_RR64) {
            const uint32_t both = 1u << o.r1 | (op == IR_CMP_RI64 ? 0u : 1u << o.r2);
            const uint8_t kind = reg(o.r1).kind; // of the others, more is known than a comparison of 4 bytes could use
            const bool above = op != IR_CMP_RI64 || (int64_t)o.imm >= 0; // the constant has an upper half of 0, too
            const uint32_t alike = op == IR_TEST_RR64 ? CC_EQUAL : CC_UNSIGNED; // the conditions that don't look at bit 31
            const bool same = !(both & ~sext) || (!(both & ~zext) && above && !(flag_uses(i) & ~alike));
            if (same && (kind == FV_TOP || kind == FV_COPY || kind == FV_CONST)) o.op = op == IR_TEST_RR64 ? IR_TEST_RR32 : op == IR_CMP_RI64 ? IR_CMP_RI32 : IR_CMP_RR32;
            if (o.op != op) return o;
        }
        if (op == IR_IMUL_RRI64 && o.r1 == o.r2 && o.r1 != RSP && o.r1 != RBP && (int64_t)o.imm > 0 && !(o.imm & (o.imm - 1u)) && flag_uses(i) == 0u)
            return {IR_SHL_I64, o.r1, (uint8_t)(__ffsll((long long)o.imm) - 1), 0, 0, 0};
        if (tested != NONE && (op == IR_SETCC || op == IR_JCC)) {
            switch (o.r1) { // of 0 or 1 compared with 0
                case CC_NE: case CC_A: case CC_G: case CC_NP: o.r1 = (uint8_t)tested; break;
                case CC_E: case CC_BE: case CC_LE: case CC_P: o.r1 = (uint8_t)(tested ^ 1u); break;
                default: { // always or never
                    const bool yes = o.r1 == CC_AE || o.r1 == CC_GE || o.r1 == CC_NS || o.r1 == CC_NO;
                    if (op == IR_SETCC) return {IR_MOV_RI32, o.r2, 0, 0, 0, yes ? 1u : 0u};
                    return yes ? IrOp{IR_JMP, 0, 0, 0, 0, o.imm} : nothing();
                }
            }
        }
        if (op == IR_SETCC) {
            const int c = condition(o.r1);
            return c < 0 ? o : constant_in(o.r2, (uint64_t)c);
        }
        if ((op == IR_SUB_RI64 || op == IR_ADD_RI64) && o.r1 == RSP && (o.flags & IRF_PAD)) {
            if (op == IR_SUB_RI64) padded = (depth & 1) != 0;
            o.imm = padded ? 8u : 0u;
            return o;
        }
        if (op == IR_PROLOGUE_SUB_RSP) { o.imm = (o.imm + 15u) & ~15ull; return o; }
        if ((op == IR_CALL_SYM || op == IR_CALL_R64) && level > 0u) return plain_call(i, o);
        if (op == IR_IDIV64 || op == IR_DIV64 || op == IR_IDIV32 || op == IR_DIV32) {
            uint64_t q, r;
            if (divided(o, q, r)) o.flags |= IRF_SAFE;
            return o;
        }
        const bool src = o.r2 != RSP && o.r2 != RBP, dst = o.r1 != RSP && o.r1 != RBP;
        if (!src || !dst) return o;
        switch (op) {
            case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSXD_RR: case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16: {
                const uint32_t bytes = op == IR_MOV_RR64 ? 8u : op == IR_MOV_RR32 || op == IR_MOVSXD_RR ? 4u : op == IR_MOVSX_RR8 || op == IR_MOVZX_RR8 ? 1u : 2u;
                const uint32_t ext = op == IR_MOVSXD_RR || op == IR_MOVSX_RR8 || op == IR_MOVSX_RR16 ? FX_SIGN : FX_ZERO;
                if (op == IR_MOV_RR64 && o.r1 == o.r2) return nothing();
                const FlowVal x = reg(o.r2);
                if (x.kind == FV_CONST) return constant_in(o.r1, op == IR_MOV_RR64 ? x.v : flow_extend(x.v, bytes, (uint8_t)ext));
                if (op == IR_MOV_RR64) return o;
                if (op == IR_MOVZX_RR8 && (bytes_only >> o.r2 & 1u)) return copied(o.r1, o.r2);
                const bool fits = (x.kind == FV_COPY && x.same(extended(x, bytes, (uint8_t)ext))) || (bools >> o.r2 & 1u) != 0u || x.kind == FV_PRED;
                return fits ? copied(o.r1, o.r2) : o;
            }
            case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_CMP_RR64: case IR_IMUL_RR64:
            case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_CMP_RR32: {
                const FlowVal x = reg(o.r2);
                if (x.kind != FV_CONST || o.r1 == o.r2) return o;
                const bool wide = op <= IR_CMP_RR64 || op == IR_IMUL_RR64;
                if (wide && !fits_imm32(x.v)) return o;
                uint8_t to = IR_IMUL_RRI64;
                switch (op) {
                    case IR_ADD_RR64: to = IR_ADD_RI64; break; case IR_SUB_RR64: to = IR_SUB_RI64; break; case IR_AND_RR64: to = IR_AND_RI64; break;
                    case IR_OR_RR64:  to = IR_OR_RI64;  break; case IR_XOR_RR64: to = IR_XOR_RI64; break; case IR_CMP_RR64: to = IR_CMP_RI64; break;
                    case IR_ADD_RR32: to = IR_ADD_RI32; break; case IR_SUB_RR32: to = IR_SUB_RI32; break; case IR_AND_RR32: to = IR_AND_RI32; break;
                    case IR_OR_RR32:  to = IR_OR_RI32;  break; case IR_XOR_RR32: to = IR_XOR_RI32; break; case IR_CMP_RR32: to = IR_CMP_RI32; break;
                    default: break;
                }
                return {to, o.r1, to == IR_IMUL_RRI64 ? o.r1 : (uint8_t)0, 0, 0, (uint64_t)(int64_t)(int32_t)x.v};
            }
            case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64: {
                const FlowVal x = reg(RCX);
                if (x.kind != FV_CONST || o.r1 == RCX) return o;
                return {(uint8_t)(op == IR_SHL_CL64 ? IR_SHL_I64 : op == IR_SHR_CL64 ? IR_SHR_I64 : IR_SAR_I64), o.r1, (uint8_t)(x.v & 63u), 0, 0, 0};
            }
            default: return o;
        }
    }
    // If the result of op i is known by now, and it does nothing else, it becomes a move of that.
    __device__ __forceinline__ void evaluated(uint32_t i, const IrOp& o) {
        const Effect e = effect(o);
        const uint32_t to = e.writes & ~FLAGS;
        if (!e.drop || !to || (to & (to - 1u)) || o.op == IR_MOV_RI64 || o.op == IR_MOV_RI32) return;
        const uint8_t r = (uint8_t)(__ffs((int)to) - 1);
        const FlowVal x = reg(r);
        if (x.kind != FV_CONST || (((e.writes & FLAGS) || x.v == 0u) && flag_uses(i) != 0u)) return; // `mov $0` is an xor, which changes the flags
        const IrOp known = {IR_MOV_RI64, r, 0, 0, 0, x.v};
        follow_bools(known); // it doesn't leave the flags that `o` did
        put(i, known);
    }
    // Each call aligns the stack at first, because it can be anywhere while an expression is evaluated. But by now it is
    // known where it is: the frame is aligned to 16 bytes, and `depth` counts what was pushed since.
    __device__ __forceinline__ IrOp plain_call(uint32_t i, IrOp o) {
        IrCallSite site;
        if (!uniform((uint32_t)ir_call_site(ops, n, i, site)) || (site.args & 15u) || (int64_t)op_at(uniform(site.first) + 2u).imm != -16) return o;
        const uint32_t first = uniform(site.first), last = i + uniform(site.ends), args = uniform(site.args);
        const int32_t before = uniform(m.nest[level - 1u]);
        const int32_t count = (int32_t)(args / 8u);
        if (depth != before + 2 + count) return o; // 2: for the old RSP
        for (uint32_t k = first; k <= last; k++) if (k > first && is_target(k)) return o;
        const bool pad = !kernel && (before & 1);
        put(first, nothing());
        put(first + 1u, kernel ? nothing() : IrOp{IR_SUB_RI64, RSP, 0, IRF_PAD, 0, pad ? 8u : 0u});
        put(first + 2u, nothing());
        put(first + 3u, nothing());
        put(last, kernel ? nothing() : IrOp{IR_ADD_RI64, RSP, 0, IRF_PAD, 0, pad ? 8u : 0u});
        padded = pad;
        level--;
        depth = before + (pad ? 1 : 0) + count;
        // The arguments are in another place now.
        if (lane == 0u) {
            for (int32_t k = 0; k < count + 2; k++) {
                const int32_t to = before + (pad ? 1 : 0) + k, from = before + 2 + k;
                if (to < (int32_t)FLOW_PUSHES) m.val[16 + to] = k < count && from < (int32_t)FLOW_PUSHES ? m.val[16 + from] : top();
            }
            if (pad && before < (int32_t)FLOW_PUSHES) m.val[16 + before] = top();
        }
        __syncwarp();
        o.aux |= IRC_PLAIN | (args / 8u) << IRC_ARGS_SHIFT;
        return o;
    }
    // Keeps track of the flags and of the registers in `bools`. `o` is what became of the op.
    __device__ __forceinline__ void follow_bools(const IrOp& o) {
        if (o.op == IR_NOP || o.op == IR_JCC) return;
        const Effect e = effect(o);
        const bool any = e.reads == EVERY || o.op == IR_INLINE_ASM || o.op == IR_RAW_BYTES || o.op == IR_CODE_BYTES || o.op == IR_TLS_ADDR;
        const uint32_t before = bools;
        if (any || (e.writes & FLAGS) || ((o.op == IR_MOV_RI64 || o.op == IR_MOV_RI32) && o.imm == 0u)) { bools = 0u; tested = NONE; result = NONE; }
        bools &= ~e.writes;
        const uint32_t s0 = any ? 0u : sext, z0 = any ? 0u : zext, b0 = any ? 0u : bytes_only, d = 1u << o.r1;
        bytes_only = b0 & ~e.writes;
        if (o.op == IR_SETCC) bytes_only |= 1u << o.r2;
        else if (o.op == IR_MOVZX_RR8 || o.op == IR_MOVZX_RM8 || ((o.op == IR_MOV_RI64 || o.op == IR_MOV_RI32) && o.imm <= 255u) || (o.op == IR_MOV_RR64 && (b0 >> o.r2 & 1u))) bytes_only |= d;
        sext = s0 & ~e.writes; zext = z0 & ~e.writes;
        if (result != NONE && (e.writes >> result & 1u) && !(o.op == IR_MOVSXD_RR && o.r1 == o.r2 && result_bytes == 4u)) result = NONE;
        switch (o.op) {
            case IR_MOVSXD_RR: case IR_MOVSXD_RM: case IR_MOVSX_RR8: case IR_MOVSX_RR16: case IR_MOVSX_RM8: case IR_MOVSX_RM16: sext |= d; break;
            case IR_MOVZX_RR8: case IR_MOVZX_RR16: case IR_MOVZX_RM8: case IR_MOVZX_RM16: sext |= d; zext |= d; break;
            case IR_SETCC: sext |= 1u << o.r2; zext |= 1u << o.r2; break;
            case IR_MOV_RI64: case IR_MOV_RI32: {
                const uint64_t v = o.op == IR_MOV_RI32 ? o.imm & 0xFFFFFFFFull : o.imm;
                if (fits_imm32(v)) sext |= d;
                if (v <= 0xFFFFFFFFull) zext |= d;
                break;
            }
            case IR_MOV_RR64: if (s0 >> o.r2 & 1u) sext |= d; if (z0 >> o.r2 & 1u) zext |= d; break;
            case IR_MOV_RM32: case IR_MOV_RR32: zext |= d; break;
            case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32:
                zext |= d; result = o.r1; result_bytes = 4u; break;
            case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_ADD_RI64: case IR_SUB_RI64: case IR_AND_RI64: case IR_OR_RI64: case IR_XOR_RI64:
                result = o.r1; result_bytes = 8u; break;
            default: break;
        }
        if (result == RSP) result = NONE;
        uint32_t cc = NONE, r = o.r1;
        if (o.op == IR_SETCC) { cc = o.r1; r = o.r2; }
        else if ((o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32 || o.op == IR_MOVZX_RR8 || o.op == IR_MOVSXD_RR) && (before >> o.r2 & 1u)) cc = (uint32_t)(bool_cc >> (o.r2 * 4u) & 15u);
        if (cc != NONE && r != RSP && r != RBP) { bools |= 1u << r; bool_cc = (bool_cc & ~(15ull << (r * 4u))) | (uint64_t)cc << (r * 4u); }
    }

    // Finds the labels, and divides the scratch memory. False if it is too small.
    __device__ __forceinline__ bool index_labels(uint8_t* scratch) {
        words = (n + 31u) / 32u;
        tables = (uint32_t*)scratch;
        if (words * 20u + 1024u > FLOW_SCRATCH_BYTES) return false;
        for (uint32_t w = lane; w < words * 5u; w += 32u) tables[w] = 0u;
        __syncwarp();
        bool bad = false;
        for (uint32_t i = lane; i < n; i += 32u) {
            const IrOp o = ops[i];
            if (!ir_is_branch(o.op)) continue;
            if (o.imm < n) atomicOr(&target_bits()[(uint32_t)o.imm >> 5], 1u << ((uint32_t)o.imm & 31u)); else bad = true;
        }
        if (lanes_where(bad)) return false;
        __syncwarp();
        num_labels = 0u;
        for (uint32_t w = 0; w < words; w += 32u) {
            const uint32_t c = w + lane < words ? (uint32_t)__popc(target_bits()[w + lane]) : 0u;
            uint32_t sum = c;
            for (int o = 1; o < 32; o <<= 1) { const uint32_t up = __shfl_up_sync(ALL, sum, o); if (lane >= (uint32_t)o) sum += up; }
            if (w + lane < words) target_rank()[w + lane] = num_labels + sum - c;
            num_labels += uniform(__shfl_sync(ALL, sum, 31));
        }
        const uint32_t lwords = (num_labels + 31u) / 32u;
        labels_at = (words * 5u + lwords + 3u) & ~3u;
        const uint64_t facts_from = ((uint64_t)labels_at + (uint64_t)num_labels * (sizeof(FlowLabel) / 4u) + 3u) & ~3ull;
        if (facts_from * 4u + 64u * sizeof(FlowVal) > FLOW_SCRATCH_BYTES) return false;
        facts_at = (uint32_t)facts_from;
        max_facts = (FLOW_SCRATCH_BYTES - facts_at * 4u) / (uint32_t)sizeof(FlowVal);
        num_facts = 0u;
        __syncwarp();
        for (uint32_t w = lane; w < lwords; w += 32u) dirty_bits()[w] = 0u;
        window_at = NONE; reached = taken = falls = targets = 0u;
        __syncwarp();
        return true;
    }

    // Finds out what can run, removes the rest, and rewrites what stays if `rewrite`. Returns false if the function has to
    // stay as it is.
    __device__ __forceinline__ bool run(uint8_t* scratch, bool rewrite) {
        if (!index_labels(scratch)) return false;
        const uint32_t lwords = (num_labels + 31u) / 32u;
        for (uint32_t w = lane; w < words; w += 32u) {
            uint32_t bits = target_bits()[w], l = target_rank()[w];
            for (; bits; bits &= bits - 1u, l++) { labels()[l].pos = w * 32u + (uint32_t)__ffs((int)bits) - 1u; labels()[l].reached = 0u; }
        }
        nids = FLOW_SLOT0; nobjs = 0u;
        for (uint32_t k = lane; k < FLOW_VALS; k += 32u) { m.val[k] = top(); m.slot_objs[k] = 0; m.mark[k] = 0u; }
        __syncwarp();
        esc = 0; depth = 0; before_call = -1; level = 0; failed = false; fl_kind = FL_UNKNOWN; fl_loc = fl_bytes = fl_inv = 0u; fl_a = fl_b = 0;
        steps = 0u; rewriting = false; bools = 0u; bool_cc = 0u; tested = NONE; sext = zext = bytes_only = 0u; result = NONE; result_bytes = 0u;

        const uint32_t budget = 64u * n + 4096u; // the analysis always ends; this is for speed
        uint32_t i = 0u, last = 0u;     // the current op, or NONE at the end of a block
        bool fell = false, listed = false; // i is a label that was got to from the op before it, or from the list
        Next next{NONE, true, 0u, top(), top()};
        for (;;) {
            if (rewriting) {
                // The second time: all ops in the order of the code. `i` is the next one, or NONE after one that doesn't go on.
                if (next.refine && next.falls) set(next.refine, next.if_not);
                bool on = next.falls;
                next = {NONE, true, 0u, top(), top()};
                uint32_t l = NONE;
                for (i = last; i < n; i++) {
                    open_window(i);
                    if (targets >> (i & 31u) & 1u) { l = label_of(i); on = uniform(labels()[l].reached) != 0u; }
                    if (on) break;
                    l = NONE;
                }
                if (i >= n) break;
                last = i + 1u;
                if (l != NONE) { enter(l); escape(esc); bools = sext = zext = bytes_only = 0u; tested = result = NONE; }
            } else {
            if (next.to != NONE) {
                if (next.refine) set(next.refine, next.if_taken);
                arrive(next.to);
                if (failed) return false;
                if (next.refine) set(next.refine, next.if_not);
                if (!fell) i = next.falls ? i + 1u : NONE;
                next.to = NONE;
            }
            if (i != NONE && i >= n) i = NONE;
            if (i != NONE) {
                open_window(i);
                if (targets >> (i & 31u) & 1u) {
                    if (!fell && !listed) { next = {i, true, 0u, top(), top()}; fell = true; continue; }
                    fell = listed = false;
                    const uint32_t l = label_of(i);
                    if (uniform(dirty_bits()[l >> 5]) >> (l & 31u) & 1u) { enter(l); escape(esc); }
                    else i = NONE;
                }
            }
            if (i == NONE) {
                // The next label in the order of the code, then again from the start: so all jumps back to the
                // start of a loop are seen before the loop is read again.
                uint32_t l = last + 1u < n ? next_dirty(label_of(last + 1u), lwords) : NONE;
                if (l == NONE) l = next_dirty(0u, lwords);
                if (l == NONE) {
                    flush_window();
                    __syncwarp();
                    remove_unreached();
                    if (!rewrite) return true;
                    rewriting = true;
                    window_at = NONE; reached = taken = falls = 0u; last = 0u;
                    for (uint32_t k = lane; k < nids; k += 32u) m.val[k] = top();
                    __syncwarp();
                    esc = 0; depth = 0; before_call = -1; level = 0; fl_kind = FL_UNKNOWN;
                    next = {NONE, true, 0u, top(), top()};
                    continue;
                }
                i = uniform(labels()[l].pos);
                listed = true;
                continue;
            }
            last = i;
            reached |= 1u << (i & 31u);
            }
            IrOp o = uniform(m.window[i & 31u]);
            if (rewriting) {
                o = uniform(rewritten(i, o));
                follow_bools(o);
                if (lane == 0u) ops[i] = o;
                __syncwarp();
            }
            next = step(i, o);
            if (rewriting) {
                if (failed) break; // what is rewritten so far does the same as before
                evaluated(i, o);
                continue;
            }
            if (failed || ++steps > budget) return false;
            if (next.to == NONE) i = next.falls ? i + 1u : NONE;
        }
        window_at = NONE;
        return true;
    }

    // ---- Cleaning up ----
    // Removes what is not marked.
    __device__ __forceinline__ void remove_unreached() {
        for (uint32_t i = lane; i < n; i += 32u) {
            const uint32_t w = i >> 5, bit = 1u << lane;
            if (!(reached_bits()[w] & bit)) ops[i] = {IR_NOP, 0, 0, 0, 0, 0};
            else if (ops[i].op != IR_JCC) continue;
            else if (!(falls_bits()[w] & bit)) { ops[i].op = IR_JMP; ops[i].r1 = 0; }
            else if (!(taken_bits()[w] & bit)) ops[i] = {IR_NOP, 0, 0, 0, 0, 0};
        }
        __syncwarp();
    }

    // Registers and flags (bit 16) that an op reads and writes. `drop`: it does nothing else.
    struct Effect { uint32_t reads, writes; bool drop; };
    static constexpr uint32_t FLAGS = 1u << 16, EVERY = 0x1FFFFu;
    __device__ __forceinline__ static Effect effect(const IrOp& o) {
        const uint32_t a = 1u << (o.r1 & 15u), b = 1u << (o.r2 & 15u);
        const uint32_t SCRATCHED = 1u << RAX | 1u << RCX | 1u << RDX | 1u << RSI | 1u << RDI | 0xF00u | FLAGS;
        const bool keep = o.r1 == RSP || o.r1 == RBP;
        switch (o.op) {
            case IR_NOP: case IR_ASM_BARRIER: case IR_CLABEL: case IR_ASM_SYM: case IR_FRESH: case IR_PROLOGUE_SUB_RSP: return {0, 0, false};
            case IR_PUSH: return {a, 0, false};
            case IR_POP:  return {0, a, false};
            case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16: case IR_MOVSXD_RR: return {b, a, !keep};
            case IR_MOV_RI64: case IR_MOV_RI32: case IR_LEA_RIP_RELOC: case IR_MOV_RIP_GOT: case IR_MOV_SYM_32S: return {0, a, !keep};
            case IR_LEA: return {b, a, !(o.flags & IRF_ESCAPES)};
            case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM: case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16:
                return {b, a, !keep && o.r2 == RBP && !(o.flags & 0x30u)}; // others can be volatile
            case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8: return {a | b, 0, false};
            case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
            case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32: return {a | b, a | FLAGS, !keep};
            case IR_CMP_RR64: case IR_CMP_RR32: case IR_TEST_RR64: case IR_TEST_RR32: return {a | b, FLAGS, true};
            case IR_CMP_RI64: case IR_CMP_RI32: return {a, FLAGS, true};
            case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64:
            case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32:
            case IR_NEG64: case IR_NEG32: case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64: return {a, a | FLAGS, !keep};
            case IR_NOT64: case IR_NOT32: case IR_BSWAP32: case IR_BSWAP64: return {a, a, true};
            case IR_IMUL_RRI64: return {b, a | FLAGS, true};
            case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64: case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32: return {a | 1u << RCX, a | FLAGS, true};
            case IR_CQO: case IR_CDQ: return {1u << RAX, 1u << RDX, true};
            case IR_IDIV64: case IR_DIV64: case IR_IDIV32: case IR_DIV32: case IR_MUL64: return {a | 1u << RAX | 1u << RDX, 1u << RAX | 1u << RDX | FLAGS, (o.flags & IRF_SAFE) != 0u};
            case IR_SETCC: return {FLAGS, b, true};
            case IR_BSR32: case IR_BSR64: case IR_BSF32: case IR_BSF64: case IR_POPCNT32: case IR_POPCNT64: return {a | b, a | FLAGS, true};
            case IR_CALL_SYM: case IR_CALL_R64: {
                static const uint8_t ARGS[6] = {RDI, RSI, RDX, RCX, R8, R9};
                uint32_t r = (o.r2 == 0u || (o.aux & IRC_AL) ? 1u << RAX : 0u) | 1u << R10 | (o.op == IR_CALL_R64 ? a : 0u);
                for (uint32_t k = 0; k < 6u; k++) if (o.r2 == 0u || k + 1u < o.r2) r |= 1u << ARGS[k];
                return {r, SCRATCHED, false};
            }
            case IR_REP_MOVSB: return {1u << RCX | 1u << RSI | 1u << RDI, 1u << RCX | 1u << RSI | 1u << RDI, false};
            case IR_REP_STOSB: return {1u << RAX | 1u << RCX | 1u << RDI, 1u << RCX | 1u << RDI, false};
            case IR_INLINE_ASM: case IR_RAW_BYTES: case IR_CODE_BYTES: return {o.aux ? o.aux & 0xFFFFu : EVERY, 0, false};
            case IR_MOVSD_XM: case IR_MOVSS_XM: case IR_MOVQ_XR: case IR_MOVD_XR: case IR_CVTSI2SD64: case IR_CVTSI2SS64: return {b, 0, false};
            case IR_MOVSD_MX: case IR_MOVSS_MX: return {a, 0, false};
            case IR_MOVQ_RX: case IR_MOVD_RX: return {0, a, true};
            case IR_CVTTSD2SI64: case IR_CVTTSS2SI64: return {0, a, false};
            case IR_MOVSD_RR: case IR_MOVSS_RR: case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
            case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS: case IR_PXOR_XX: case IR_CVTSS2SD: case IR_CVTSD2SS: return {0, 0, false};
            case IR_UCOMISD: case IR_UCOMISS: return {0, FLAGS, false};
            case IR_TLS_ADDR: return {0, 0, false};
            default: return {EVERY, 0, false};
        }
    }

    // ---- Unused results ----
    // Slots that are also reached through an address (m.mark). False if the frame is used in a way that this can't follow.
    __device__ __forceinline__ bool find_open_slots() {
        for (uint32_t i = lane; i < nids; i += 32u) m.mark[i] = 0u;
        __syncwarp();
        bool give_up = false;
        for (uint32_t i = lane; i < n; i += 32u) {
            const IrOp o = ops[i];
            if (o.op == IR_LEA && o.r2 == RBP) {
                const int32_t disp = (int32_t)(int64_t)o.imm;
                for (uint32_t k = FLOW_SLOT0; k < nids; k++) if (overlaps(disp_at(k), size_at(k), disp, o.aux ? o.aux : 1u << 20)) m.mark[k] = 1u;
            } else if ((o.op == IR_PUSH && o.r1 == RBP && i > 0u) || (o.op == IR_MOV_RR64 && o.r2 == RBP) || ((o.op == IR_ADD_RR64 || o.op == IR_SUB_RR64) && o.r2 == RBP)) give_up = true;
        }
        __syncwarp();
        return !lanes_where(give_up);
    }

    // ---- Folding ----
    __device__ __forceinline__ IrOp op_at(uint32_t k) const { return uniform((k & ~31u) == window_at ? m.window[k & 31u] : ops[k]); }
    __device__ __forceinline__ void put(uint32_t k, const IrOp& o) {
        if (lane == 0u) { ops[k] = o; if ((k & ~31u) == window_at) m.window[k & 31u] = o; }
        __syncwarp();
    }
    __device__ __forceinline__ bool is_target(uint32_t k) const { return uniform(target_bits()[k >> 5]) >> (k & 31u) & 1u; }

    // How an op uses the registers in r1 and r2: how many of their low bytes it reads as an operand that could be another
    // register, and whether r1 gets the result. `whole`: that is all it does with registers.
    struct Operands { uint32_t r1, r2; bool result, whole; };
    __device__ __forceinline__ static Operands operands(const IrOp& o) {
        switch (o.op) {
            case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM: case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16: case IR_LEA: return {0, 8, true, true};
            case IR_MOV_MR64: return {8, 8, false, true};
            case IR_MOV_MR32: return {8, 4, false, true};
            case IR_MOV_MR16: return {8, 2, false, true};
            case IR_MOV_MR8:  return {8, 1, false, true};
            case IR_MOVSD_XM: case IR_MOVSS_XM: return {0, 8, false, true};
            case IR_MOVSD_MX: case IR_MOVSS_MX: return {8, 0, false, true};
            case IR_MOV_RR64: return {0, 8, true, true};
            case IR_MOV_RR32: case IR_MOVSXD_RR: return {0, 4, true, true};
            case IR_MOVSX_RR16: case IR_MOVZX_RR16: return {0, 2, true, true};
            case IR_MOVSX_RR8: case IR_MOVZX_RR8: return {0, 1, true, true};
            case IR_MOV_RI64: case IR_MOV_RI32: case IR_LEA_RIP_RELOC: case IR_MOV_RIP_GOT: case IR_MOV_SYM_32S: return {0, 0, true, true};
            case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64: return {8, 8, true, true};
            case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32: return {4, 4, true, true};
            case IR_CMP_RR64: case IR_TEST_RR64: return {8, 8, false, true};
            case IR_CMP_RR32: case IR_TEST_RR32: return {4, 4, false, true};
            case IR_CMP_RI64: case IR_PUSH: return {8, 0, false, true};
            case IR_CMP_RI32: return {4, 0, false, true};
            case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64: case IR_NEG64: case IR_NOT64: case IR_BSWAP64: case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64: return {8, 0, true, true};
            case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32: case IR_NEG32: case IR_NOT32: case IR_BSWAP32: return {4, 0, true, true};
            case IR_IMUL_RRI64: return {0, 8, true, true};
            case IR_MOVQ_XR: case IR_CVTSI2SD64: case IR_CVTSI2SS64: return {0, 8, false, true};
            case IR_MOVD_XR: return {0, 4, false, true};
            default: return {0, 0, false, false};
        }
    }
    __device__ __forceinline__ static bool is_move(uint8_t op) { return op == IR_MOV_RR64 || op == IR_MOV_RR32 || (op >= IR_MOVSX_RR8 && op <= IR_MOVSXD_RR); }

    // The closest op before i, in the same stretch of code without labels and jumps, that has to do with a register of
    // `regs`; or NONE. `reads` and `writes` collect what the ops in between do.
    __device__ __forceinline__ uint32_t op_before(uint32_t i, uint32_t regs, uint32_t& reads, uint32_t& writes) const {
        for (uint32_t k = i, looked = 0u; k > 3u && looked < 12u;) {
            if (is_target(k)) return NONE;
            const IrOp o = op_at(--k);
            if (o.op == IR_NOP) continue;
            looked++;
            if (ir_is_branch(o.op)) return NONE;
            const Effect e = effect(o);
            if (e.reads == EVERY || o.op == IR_INLINE_ASM || o.op == IR_RAW_BYTES || o.op == IR_CODE_BYTES || o.op == IR_TLS_ADDR || o.op == IR_CALL_SYM || o.op == IR_CALL_R64 || o.op == IR_CLABEL) return NONE;
            if ((e.reads | e.writes) & regs) return k;
            reads |= e.reads; writes |= e.writes;
        }
        return NONE;
    }

    // Of which registers op `o` reads more than the low 4 bytes, when that is done later with those in `wide`
    __device__ __forceinline__ static uint32_t reads_wide(const IrOp& o, const Effect& e, uint32_t after, uint32_t wide) {
        const Operands u = operands(o);
        if (!u.whole) return e.reads & 0xFFFFu;
        if (u.result && !(wide >> o.r1 & 1u) && !((e.writes & FLAGS) && (after & FLAGS)) && !ir_is_load(o.op)) { // then the low bytes of the result are enough, too
            switch (o.op) {
                case IR_MOV_RR64: case IR_LEA: case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64: case IR_IMUL_RRI64:
                case IR_ADD_RI64: case IR_SUB_RI64: case IR_AND_RI64: case IR_OR_RI64: case IR_XOR_RI64: case IR_NEG64: case IR_NOT64: case IR_SHL_I64: return 0u;
                default: break;
            }
        }
        return (u.r1 == 8u ? 1u << o.r1 : 0u) | (u.r2 == 8u ? 1u << o.r2 : 0u);
    }

    // Op i, where the registers and flags `after` are read later, and more than the low 4 bytes of those in `wide`. Takes
    // over what ops before it do only for it.
    __device__ __forceinline__ IrOp folded(uint32_t i, IrOp o, uint32_t after, uint32_t wide) {
        const uint32_t FIXED = 1u << RSP | 1u << RBP;
        for (uint32_t round = 0; round < 6u; round++) {
            const Operands u = operands(o);
            const bool seg = (o.flags & 0x30u) != 0u;
            if (o.op == IR_MOV_RR64 && o.r1 == o.r2) return nothing();
            if ((o.op == IR_ADD_RI64 || o.op == IR_SUB_RI64) && o.imm == 0u && o.r1 != RSP && !(after & FLAGS)) return nothing();
            if (o.op == IR_POP) {
                pop_to_move(i, o, after);
                o = op_at(i);
                if (o.op == IR_POP || o.op == IR_NOP) return o;
                continue;
            }
            if (!u.whole) return o;
            bool changed = false;
            if (u.result && !(wide >> o.r1 & 1u) && o.r1 != RSP && o.r1 != RBP) {
                if ((o.op == IR_MOVSXD_RR || o.op == IR_MOV_RR32) && o.r2 != RSP && o.r2 != RBP) { o.op = IR_MOV_RR64; continue; }
                if (o.op == IR_MOVSXD_RM) o.op = IR_MOV_RM32;
            }
            // c op x is x op c
            if (o.r1 != o.r2 && u.r1 && u.r2 && u.result && o.op != IR_SUB_RR64 && o.op != IR_SUB_RR32 && o.op != IR_IMUL_RR32 && !((1u << o.r1 | 1u << o.r2) & FIXED)) {
                uint32_t reads = 0u, writes = 0u;
                const uint32_t j = op_before(i, 1u << o.r1, reads, writes);
                if (j != NONE && !(writes >> o.r2 & 1u)) {
                    const IrOp p = op_at(j);
                    const bool narrow = u.r1 == 4u;
                    if ((p.op == IR_MOV_RI64 || p.op == IR_MOV_RI32) && p.r1 == o.r1 && (narrow || fits_imm32(p.imm))) {
                        uint8_t to = IR_IMUL_RRI64;
                        switch (o.op) {
                            case IR_ADD_RR64: to = IR_ADD_RI64; break; case IR_AND_RR64: to = IR_AND_RI64; break; case IR_OR_RR64: to = IR_OR_RI64; break; case IR_XOR_RR64: to = IR_XOR_RI64; break;
                            case IR_ADD_RR32: to = IR_ADD_RI32; break; case IR_AND_RR32: to = IR_AND_RI32; break; case IR_OR_RR32: to = IR_OR_RI32; break; case IR_XOR_RR32: to = IR_XOR_RI32; break;
                            default: break;
                        }
                        put(j, {IR_MOV_RR64, o.r1, o.r2, 0, 0, 0});
                        o = {to, o.r1, to == IR_IMUL_RRI64 ? o.r1 : (uint8_t)0, 0, 0, (uint64_t)(int64_t)(int32_t)p.imm};
                        continue;
                    }
                }
            }

            // An operand that was only made for this op
            for (uint32_t side = 0; side < 2u && !changed; side++) {
                const uint32_t width = side ? u.r2 : u.r1;
                const uint8_t r = side ? o.r2 : o.r1;
                if (!width || (1u << r & FIXED)) continue;
                if (side == 0u && u.result) continue; // is changed in place
                const bool gone = !(after >> r & 1u) || (u.result && o.r1 == r);
                if (!gone) continue;
                uint32_t reads = 0u, writes = 0u;
                const uint32_t j = op_before(i, 1u << r, reads, writes);
                if (j == NONE) continue;
                const IrOp p = op_at(j);
                const bool is_base = (side ? ir_is_load(o.op) || o.op == IR_LEA : ir_is_store(o.op));
                const bool twice = u.r1 && u.r2 && o.r1 == o.r2;
                if (is_move(p.op) && p.r1 == r && !(1u << p.r2 & FIXED)) {
                    const uint32_t kept = operands(p).r2; // bytes that are the same in both registers
                    if (width > kept || (twice && (u.result || std::max(u.r1, u.r2) > kept))) continue;
                    if (p.r2 != r && (writes >> p.r2 & 1u)) continue;
                    if (side) o.r2 = p.r2; else o.r1 = p.r2;
                    if (twice) o.r1 = o.r2 = p.r2;
                    put(j, nothing());
                    changed = true;
                } else if (is_base && !twice && p.r1 == r) {
                    const bool flags_free = !(reads & FLAGS) && ((writes & FLAGS) || !(after & FLAGS));
                    int64_t add = 0;
                    uint8_t base = r;
                    if (p.op == IR_ADD_RI64 && flags_free) add = (int32_t)p.imm;
                    else if (p.op == IR_SUB_RI64 && flags_free) add = -(int64_t)(int32_t)p.imm;
                    else if (p.op == IR_LEA && p.r2 != RBP && p.r2 != RSP && !(p.flags & IRF_ESCAPES) && (p.r2 == r || !(writes >> p.r2 & 1u))) { add = (int32_t)p.imm; base = p.r2; }
                    else continue;
                    const int64_t disp = (int64_t)(int32_t)o.imm + add;
                    if (disp != (int64_t)(int32_t)disp) continue;
                    if (side) o.r2 = base; else o.r1 = base;
                    o.imm = (uint64_t)disp;
                    put(j, nothing());
                    changed = true;
                }
            }
            if (changed) continue;

            // A result that is only made to be moved, or loaded to be extended
            if (is_move(o.op) && !((1u << o.r1 | 1u << o.r2) & FIXED) && (o.r1 == o.r2 || !(after >> o.r2 & 1u))) {
                if (o.op == IR_MOVSXD_RR || o.op == IR_MOV_RR32) {
                    uint32_t reads = 0u, writes = 0u;
                    const uint32_t j = op_before(i, 1u << o.r2 | 1u << o.r1, reads, writes);
                    if (j != NONE) {
                        IrOp p = op_at(j);
                        if (p.op == IR_MOV_RM32 && p.r1 == o.r2) {
                            if (o.op == IR_MOVSXD_RR) p.op = IR_MOVSXD_RM;
                            p.r1 = o.r1;
                            put(j, p);
                            return nothing();
                        }
                    }
                }
                if (o.op == IR_MOV_RR64 && made_in(i, o.r2, o.r1)) return nothing();
            }
            if (seg || !changed) break;
        }
        return o;
    }
    // Lets the ops before i compute the value of register r in register d instead. False if that is not possible.
    __device__ __forceinline__ bool made_in(uint32_t i, uint8_t r, uint8_t d) {
        uint32_t at[8], count = 0u;
        for (uint32_t k = i;;) {
            uint32_t reads = 0u, writes = 0u;
            const uint32_t j = op_before(k, 1u << r | 1u << d, reads, writes);
            if (j == NONE || count == 8u) return false;
            const IrOp p = op_at(j);
            const Effect e = effect(p);
            const Operands u = operands(p);
            const bool sets = p.op == IR_SETCC ? p.r2 == r : u.result && p.r1 == r;
            if (!u.whole && p.op != IR_SETCC) return false;
            const bool from_r = e.reads >> r & 1u;
            const bool with_d = (e.reads | e.writes) >> d & 1u;
            at[count++] = j;
            if (sets && !from_r) {
                if (e.writes >> d & 1u) return false; // reading it is fine: that is before
                break;
            }
            if (with_d) return false;
            k = j;
        }
        for (uint32_t c = 0; c < count; c++) {
            IrOp p = op_at(at[c]);
            const Operands u = operands(p);
            if (p.op == IR_SETCC) p.r2 = d;
            else {
                if ((u.r1 || u.result) && p.r1 == r) p.r1 = d;
                if (u.r2 && p.r2 == r) p.r2 = d;
            }
            put(at[c], p);
        }
        return true;
    }
    // Turns a pop and its push into moves, if a register is free from one to the other.
    __device__ __forceinline__ void pop_to_move(uint32_t i, const IrOp& o, uint32_t after) {
        uint32_t used = 0u, inner = 0u;
        uint32_t k = i;
        for (uint32_t looked = 0u;; looked++) {
            if (k <= 3u || looked == 48u || is_target(k)) return;
            const IrOp p = op_at(--k);
            if (p.op == IR_NOP) continue;
            if (p.op == IR_POP) inner++;
            else if (p.op == IR_PUSH) { if (inner == 0u) break; inner--; }
            const Effect e = effect(p);
            if (ir_is_branch(p.op) || e.reads == EVERY || p.op == IR_INLINE_ASM || p.op == IR_RAW_BYTES || p.op == IR_CODE_BYTES || p.op == IR_TLS_ADDR || p.op == IR_CALL_SYM || p.op == IR_CALL_R64 || p.op == IR_CLABEL) return;
            if ((e.reads | e.writes) >> RSP & 1u) return;
            used |= e.reads | e.writes;
        }
        const IrOp push = op_at(k);
        if (1u << push.r1 & (1u << RSP | 1u << RBP) || o.r1 == RSP || o.r1 == RBP) return;
        uint32_t t = o.r1;
        if (used >> t & 1u) {
            // RAX, RCX, RDX, RSI, RDI, R8 to R11
            const uint32_t free = (1u << RAX | 1u << RCX | 1u << RDX | 1u << RSI | 1u << RDI | 0xF00u) & ~(used | after);
            if (!free) return;
            t = (uint32_t)__ffs((int)free) - 1u;
        }
        put(k, t == push.r1 ? nothing() : IrOp{IR_MOV_RR64, (uint8_t)t, push.r1, 0, 0, 0});
        put(i, t == o.r1 ? nothing() : IrOp{IR_MOV_RR64, o.r1, (uint8_t)t, 0, 0, 0});
    }

    // What is still read after an op is in m.live: word 0 has a bit for each register and the flags, as in `Effect`,
    // the others for each slot by its index in val. `live_at` has the same for each label.
    struct Live { uint32_t w[FLOW_VALS / 32u]; };
    // Goes through the ops from the end and keeps track of that. With `remove`, drops the ops whose results nobody
    // reads. Returns whether another sweep would see more: something changed at a label that was already used by a
    // jump back to it.
    __device__ __forceinline__ bool sweep_unused(Live* live_at, bool slots, bool remove, bool fold, uint32_t restored) {
        uint32_t* early = dirty_bits(); // labels that a jump back used; all 0 by now
        const uint32_t lwords = (nids + 31u) / 32u;
        uint32_t regs = 0u, wide = 0u; // wide: of which registers more than the low 4 bytes are read. At a label it is in the low bits of word 1, which no slot has
        bool changed = false;
        if (lane < 8u) m.live[lane] = 0u;
        __syncwarp();
        for (uint32_t i = n; i-- > 0u;) {
            open_window(i);
            IrOp o = uniform(m.window[i & 31u]);
            bool dead = false;
            if (remove && fold && o.op != IR_NOP) {
                const Effect e = effect(o);
                if (!(e.drop && !(e.writes & regs))) { o = uniform(folded(i, o, regs, wide)); put(i, o); }
            }
            const int32_t disp = (int32_t)(int64_t)o.imm;
            if (o.op == IR_NOP) {
            } else if (o.op == IR_RET || o.op == IR_UD2 || o.op == IR_NORETURN || ir_is_branch(o.op)) {
                if (o.op != IR_JCC && o.op != IR_ASM_EDGE) {
                    if (lane < 8u) m.live[lane] = 0u;
                    regs = o.op == IR_RET ? 1u << RAX | 1u << RDX | 1u << RBX | 0xF000u | 1u << RSI | 1u << RDI : 0u; // the last two for ms_abi
                    wide = regs & 0xFFFFu;
                } else if (o.op == IR_JCC) regs |= FLAGS;
                if (ir_is_branch(o.op)) {
                    const uint32_t at = label_of((uint32_t)o.imm);
                    const uint32_t mine = lane < 8u ? live_at[at].w[lane] : 0u;
                    if (lane - 1u < 7u) m.live[lane] |= lane == 1u ? mine & ~0xFFFFu : mine;
                    regs |= from_lane_0(mine);
                    wide |= uniform(live_at[at].w[1]) & 0xFFFFu;
                    if (o.imm <= i && lane == 0u) early[at >> 5] |= 1u << (at & 31u);
                }
                __syncwarp();
            } else if (o.op == IR_FRESH) {
                for (uint32_t w = 1; slots && w < lwords; w++) {
                    const uint32_t k = w * 32u + lane;
                    const uint32_t gone = lanes_where(is_slot(k) && disp_at(k) >= disp && disp_at(k) + (int32_t)size_at(k) <= disp + (int32_t)o.aux);
                    if (lane == 0u) m.live[w] &= ~gone;
                }
                __syncwarp();
            } else if (o.op == IR_LEAVE) {
                regs &= ~restored; wide &= ~restored;
            } else {
                const Effect e = effect(o);
                dead = remove && e.drop && !(e.writes & regs);
                if (!dead && slots && ir_is_frame_store(o)) {
                    const uint32_t id = find_slot(disp, store_size(o.op));
                    if (id && !is_marked(id)) {
                        const uint32_t w = id >> 5, bit = 1u << (id & 31u);
                        dead = remove && !(uniform(m.live[w]) & bit);
                        if (lane == 0u) m.live[w] &= ~bit;
                    }
                }
                if (!dead) {
                    const bool shift = o.op >= IR_SHL_CL64 && o.op <= IR_SAR_I64; // by 0 it keeps the flags
                    wide = (wide & ~e.writes) | reads_wide(o, e, regs, wide);
                    regs = (regs & ~(shift ? e.writes & ~FLAGS : e.writes)) | e.reads;
                    if (slots && ir_is_frame_load(o)) {
                        for (uint32_t w = 1; w < lwords; w++) {
                            const uint32_t k = w * 32u + lane, hit = lanes_where(is_slot(k) && overlaps(disp_at(k), size_at(k), disp, load_size(o.op)));
                            if (hit && lane == 0u) m.live[w] |= hit;
                        }
                    }
                } else if (lane == 0u) ops[i].op = IR_NOP;
                __syncwarp();
            }
            if (targets >> (i & 31u) & 1u) {
                const uint32_t at = label_of(i);
                const uint32_t now = lane == 0u ? regs : lane == 1u ? m.live[1] | wide : lane < lwords ? m.live[lane] : 0u, was = lane < lwords ? live_at[at].w[lane] : 0u;
                if (lanes_where((now & ~was) != 0u)) {
                    if (now & ~was) live_at[at].w[lane] = was | now;
                    changed = changed || (uniform(early[at >> 5]) >> (at & 31u) & 1u);
                    __syncwarp();
                }
            }
        }
        window_at = NONE;
        return changed;
    }

    // `fold`: also folds ops. `restored`: registers that a function gets back when it returns
    __device__ __forceinline__ void drop_unused(bool fold, uint32_t restored = 0u) {
        Live* live_at = (Live*)facts(); // done with those
        if ((uint64_t)num_labels * sizeof(Live) > (uint64_t)max_facts * sizeof(FlowVal)) return;
        window_at = NONE;
        const bool slots = find_open_slots();
        for (uint32_t w = lane; w < num_labels * (uint32_t)(sizeof(Live) / 4u); w += 32u) ((uint32_t*)live_at)[w] = 0u;
        bool back = false;
        for (uint32_t i = lane; i < n; i += 32u) back = back || (ir_is_branch(ops[i].op) && ops[i].imm <= i);
        __syncwarp();
        // Without loops, everything after an op is known when the sweep gets there.
        for (uint32_t sweeps = lanes_where(back) ? 0u : 32u;; sweeps++) {
            const bool remove = sweeps >= 32u;
            const bool more = sweep_unused(live_at, slots, remove, fold, restored);
            if (remove) break;
            if (more && sweeps == 31u) return;
            if (!more) sweeps = 31u;
        }
    }

    // Removes the gaps, and jumps over nothing. Labels are only for `asm goto`.
    __device__ __forceinline__ void compact(bool jumps, bool last = false) { // `jumps`: also simplifies jumps, for which target_bits have to be right
        uint32_t edges = 0u;
        for (uint32_t i = lane; i < n; i += 32u) if (ops[i].op == IR_ASM_EDGE) edges = 1u;
        const bool keep_labels = __any_sync(ALL, edges) != 0;
        auto is_gap = [&](const IrOp& o) { return o.op == IR_NOP || (last && (o.op == IR_ADD_RI64 || o.op == IR_SUB_RI64) && o.r1 == RSP && o.imm == 0u) || (o.op == IR_CLABEL && !keep_labels) || (last && (o.op == IR_FRESH || o.op == IR_NORETURN || o.op == IR_ASM_EDGE)); };
        for (uint32_t i = lane; i < n; i += 32u) {
            if (ops[i].op != IR_JMP) continue;
            const uint32_t to = (uint32_t)ops[i].imm;
            if (to <= i || to - i > 256u) continue;
            uint32_t k = i + 1u;
            while (k < to && is_gap(ops[k])) k++;
            if (k == to) ops[i].op = IR_NOP;
        }
        __syncwarp();
        if (jumps) {
            // A jump over a jump: the opposite condition jumps there instead.
            for (uint32_t i = lane; i < n; i += 32u) {
                if (ops[i].op != IR_JCC) continue;
                const uint32_t to = (uint32_t)ops[i].imm;
                uint32_t k = i + 1u;
                auto here = [&](uint32_t x) { return target_bits()[x >> 5] >> (x & 31u) & 1u; };
                while (k < n && k < to && is_gap(ops[k]) && !here(k)) k++;
                if (k >= to || ops[k].op != IR_JMP || here(k)) continue;
                uint32_t next = k + 1u;
                while (next < to && is_gap(ops[next])) next++;
                if (next != to) continue;
                ops[i].r1 ^= 1u;
                ops[i].imm = ops[k].imm;
                ops[k].op = IR_NOP;
            }
            __syncwarp();
            // A jump to a jump
            for (uint32_t i = lane; i < n; i += 32u) {
                if (ops[i].op != IR_JCC && ops[i].op != IR_JMP) continue;
                uint32_t to = (uint32_t)ops[i].imm;
                for (uint32_t hops = 0; hops < 4u; hops++) {
                    uint32_t k = to;
                    while (k < n && k < to + 64u && is_gap(ops[k])) k++;
                    if (k >= n || ops[k].op != IR_JMP || k == i) break;
                    to = (uint32_t)ops[k].imm;
                }
                ops[i].imm = to;
            }
            __syncwarp();
            // What nothing gets to any more. That can be the last jump to something else, so there is a second round.
            for (uint32_t round = 0; round < 2u; round++) {
                uint32_t* bits = target_bits();
                for (uint32_t w = lane; w < words; w += 32u) bits[w] = 0u;
                __syncwarp();
                for (uint32_t i = lane; i < n; i += 32u) if (ir_is_branch(ops[i].op)) atomicOr(&bits[(uint32_t)ops[i].imm >> 5], 1u << ((uint32_t)ops[i].imm & 31u));
                __syncwarp();
                for (uint32_t i = lane; i < n; i += 32u) {
                    if (ops[i].op == IR_NOP || ops[i].op == IR_CLABEL) continue;
                    for (uint32_t k = i, looked = 0u; k > 3u && looked < 64u && !(bits[k >> 5] >> (k & 31u) & 1u); looked++) {
                        const uint8_t op = ops[--k].op;
                        if (op == IR_CLABEL) break;
                        if (op != IR_JMP && op != IR_RET && op != IR_UD2 && op != IR_NORETURN) continue;
                        ops[i].op = IR_NOP;
                        break;
                    }
                }
                __syncwarp();
            }
        }
        uint32_t *bits = target_bits(), *rank = target_rank(); // done with those, too
        uint32_t total = 0u;
        for (uint32_t w = 0; w < words; w++) {
            const uint32_t i = w * 32u + lane;
            const uint32_t stay = __ballot_sync(ALL, i < n && !is_gap(ops[i]));
            if (lane == 0u) { bits[w] = stay; rank[w] = total; }
            total += (uint32_t)__popc(stay);
        }
        __syncwarp();
        auto new_index = [&](uint32_t i) { return rank[i >> 5] + (uint32_t)__popc(bits[i >> 5] & ((1u << (i & 31u)) - 1u)); };
        for (uint32_t w = 0; w < words; w++) {
            const uint32_t i = w * 32u + lane;
            IrOp o{};
            const bool stays = bits[w] >> lane & 1u;
            if (stays) { o = ops[i]; if (ir_is_branch(o.op)) o.imm = new_index((uint32_t)o.imm); }
            const uint32_t to = rank[w] + (uint32_t)__popc(bits[w] & ((1u << lane) - 1u));
            __syncwarp(); // all have read their op
            if (stays) ops[to] = o;
            __syncwarp();
        }
        n = total;
    }

    // The last time, when registers are assigned: folds what became simpler by that, and removes what only this pass reads.
    __device__ __forceinline__ void finish(uint8_t* scratch, bool fold, uint32_t restored) {
        const bool known = fold && index_labels(scratch);
        if (known) { nids = FLOW_SLOT0; drop_unused(true, restored); }
        words = (n + 31u) / 32u;
        tables = (uint32_t*)scratch;
        if (words * 8u > FLOW_SCRATCH_BYTES) return;
        compact(known, true);
    }

    // Whether the function only returns: nothing outside of it can tell that it ran.
    __device__ __forceinline__ bool does_nothing() const {
        uint32_t no = 0u, returns = 0u;
        for (uint32_t i = lane; i < n && !no; i += 32u) {
            const IrOp& o = ops[i];
            const bool frame = (o.flags & 0x30u) == 0;
            switch (o.op) {
                case IR_RET: returns = 1u; break;
                case IR_NOP: case IR_NORETURN: case IR_CLABEL: case IR_FRESH: case IR_LEAVE: case IR_PUSH: case IR_POP: case IR_PROLOGUE_SUB_RSP: case IR_LEA: case IR_LEA_RIP_RELOC: case IR_MOV_SYM_32S:
                case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSXD_RR: case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16:
                case IR_MOV_RI64: case IR_MOV_RI32: case IR_TEST_RR64: case IR_TEST_RR32: case IR_CMP_RI64: case IR_CMP_RI32: case IR_CMP_RR64: case IR_CMP_RR32: case IR_SETCC: break;
                case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM: case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16:
                    if (!frame || o.r2 != RBP) no = 1u;
                    break;
                case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
                    if (!frame || o.r1 != RBP || (int64_t)o.imm >= 0) no = 1u;
                    break;
                case IR_JMP: case IR_JCC: if (o.imm <= i) no = 1u; break;
                default: no = 1u;
            }
        }
        return !__any_sync(ALL, no) && __any_sync(ALL, returns);
    }
};

// ============================================================
// Inlining
// The symbol of another file with the same name, or -1
__device__ __forceinline__ int32_t icf_remap_sym(
    const TuEnv& canon_env, const TuEnv& dup_env, const char* d_src, uint32_t canon_sid)
{
    if (canon_sid >= canon_env.num_syms || canon_sid >= canon_env.max_syms) return -1;
    const SymRec& csr = canon_env.syms[canon_sid];
    if (csr.name_len == 0u) return -1;
    const char* nm = tu_str_ptr(canon_env, d_src, csr.name_off);
    return tu_find_sym_ro(dup_env, d_src, dup_env.sym_hash, csr.name_hash, nm, csr.name_len);
}

// ============================================================
// A call to a function of the same file becomes a copy of its code. Its frame goes below the one of the caller.
// Each function is done once, after the ones that it calls: k_ir_level finds the order.

struct IrInfo {
    uint8_t  rules;     // IN_*
    uint8_t  level;     // 1 more than the functions it can copy; calls to one that is not lower stay calls
    uint8_t  fits;      // can be copied into another function
    uint8_t  has_asm;
    uint32_t done;      // k_ir_optimize is through with it
    uint32_t refs;      // places that refer to it
    uint32_t args;      // bytes of arguments on the stack that it reads
    uint32_t copies;    // numbers for ir_set_copy() that it uses, 0 without any asm
    uint32_t len;       // ops before it was optimized. What can be copied must not depend on who is faster
};
enum : uint8_t { IN_ALWAYS = 1, IN_NEVER = 2, IN_HINT = 4 };

static constexpr uint32_t FJ_IDLE = 2048u;       // func_flags: the function does nothing but return
static constexpr uint32_t INLINE_SMALL = 32u;    // ops of a function that is copied anyway, with -O2
static constexpr uint32_t INLINE_HINTED = 96u;   // ... if it is declared `inline`
static constexpr uint32_t INLINE_ONCE = 4096u;   // ... if there is only one call to it
static constexpr uint32_t INLINE_ALWAYS = 8192u; // ... with the attribute always_inline
static constexpr uint32_t INLINE_MAX_CALLER = 65536u;
static constexpr uint32_t INLINE_LEVELS = 32u;
static constexpr uint32_t IR_SHRINKS = 4u;       // unused code can be this much larger than what is left of it

__device__ __forceinline__ uint32_t ir_job_of(const TuEnv& env, uint64_t sid) {
    return sid < env.num_syms && (env.syms[sid].marks & SM_HAS_JOB) ? env.syms[sid].body_start : UINT32_MAX;
}

__device__ __forceinline__ uint32_t ir_frame_size(const IrOp* code) { return ((uint32_t)code[2].imm + 15u) & ~15u; }

// What the ops of a function call
struct IrCallees {
    const FuncJob* d_jobs; const TuEnv& env; const IrInfo* d_info; const IrFuncMeta* d_meta; const IrOp* d_ir_arena; const uint32_t* d_icf_canon;
    uint32_t total_funcs, jid;

    // The job that has the code of symbol `sid`, if that is another function of this batch
    __device__ __forceinline__ bool code_of(uint64_t sid, uint32_t& code) const {
        const uint32_t to = ir_job_of(env, sid);
        if (to >= total_funcs || to == jid) return false;
        code = (d_jobs[to].func_flags & 512u) ? d_icf_canon[to] : to;
        return code < total_funcs && code != jid && d_jobs[code].error_code == 0;
    }
    // ... and if a call to it could become a copy or go away
    __device__ __forceinline__ bool candidate(uint64_t sid, uint32_t& code) const {
        if (!code_of(sid, code)) return false;
        const uint32_t to = ir_job_of(env, sid);
        const SymRec& s = env.syms[sid];
        if (s.is_weak || s.is_alias) return false;
        const uint32_t len = d_info[code].len;
        if (len <= INLINE_SMALL * 2u) return true; // can also be idle
        if (s.linkage != LINK_STATIC) return false;
        const IrInfo& info = d_info[to];
        return !(info.rules & IN_NEVER) && ((info.rules & IN_ALWAYS) || once(to) || len <= INLINE_HINTED * IR_SHRINKS);
    }
    __device__ __forceinline__ bool once(uint32_t to) const { return d_info[to].refs == 1u && !(d_jobs[to].func_flags & 1u); }

    // The job with the code to copy for op i, once that is done; or UINT32_MAX. `idle`: the call can go instead
    __device__ __forceinline__ uint32_t at(const IrOp* ops, uint32_t n, uint32_t i, bool& idle, IrCallSite& site) const {
        idle = false;
        uint32_t code;
        if (ops[i].op != IR_CALL_SYM || !candidate(ops[i].imm, code) || d_info[code].level >= d_info[jid].level || !ir_call_site(ops, n, i, site)) return UINT32_MAX;
        const SymRec& s = env.syms[ops[i].imm];
        const TypeRec& t = env.types[s.type_id];
        if ((d_jobs[code].func_flags & FJ_IDLE) && t.kind == TY_FUNC && env.types[t.base].kind == TY_VOID && !site.args) { idle = true; return code; }
        const IrInfo &rules = d_info[ir_job_of(env, ops[i].imm)], &info = d_info[code];
        const IrFuncMeta fm = d_meta[code];
        if (s.linkage != LINK_STATIC || (rules.rules & IN_NEVER) || !info.fits || site.args < info.args) return UINT32_MAX;
        if (rules.rules & IN_ALWAYS) return fm.ir_len <= INLINE_ALWAYS ? code : UINT32_MAX;
        // A recursive caller pays for the frame at every level.
        const uint32_t frame = ir_frame_size(d_ir_arena + fm.ir_off);
        if (once(ir_job_of(env, ops[i].imm))) return fm.ir_len <= INLINE_ONCE && frame <= 1024u ? code : UINT32_MAX;
        if (info.has_asm && !(rules.rules & IN_HINT)) return UINT32_MAX; // it can define symbols
        if (!(rules.rules & IN_HINT) && !(env.compile_flags & CF_REWRITE)) return UINT32_MAX; // Linux links without this
        return fm.ir_len <= ((rules.rules & IN_HINT) ? INLINE_HINTED : INLINE_SMALL) && frame <= 256u ? code : UINT32_MAX;
    }
};

#ifndef IR_FLOW_HELPERS_ONLY // backend_optimize.hip has kernels of its own
// Connects symbols to their jobs, and reads the attributes in front of each function.
__global__ void k_ir_link(TokenStreamSoA ts, const FuncJob* __restrict__ d_jobs, TuEnv* __restrict__ d_envs, IrInfo* __restrict__ d_info, uint32_t total_funcs) {
    const uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    const FuncJob& fj = d_jobs[jid];
    IrInfo info{};
    if (fj.func_flags & 1u) info.rules = IN_HINT;
    const TokenStreamSoA& t = ts;
    // Backwards from the body to the end of the declaration before it
    for (uint32_t p = fj.body_start, steps = 0; p-- > 0u && steps < 512u; steps++) {
        const uint8_t k = t.d_kind[p];
        if (k == TK_SEMI || k == TK_RBRACE || k == TK_EOF) break;
        if (k != TK_IDENT) continue;
        const uint64_t h = t.d_val[p];
        if (h == decl_fnv1a_cstr("always_inline") || h == decl_fnv1a_cstr("__always_inline__")) info.rules |= IN_ALWAYS;
        if (h == decl_fnv1a_cstr("noinline") || h == decl_fnv1a_cstr("__noinline__") || h == decl_fnv1a_cstr("noipa") || h == decl_fnv1a_cstr("noclone")) info.rules |= IN_NEVER;
    }
    d_info[jid] = info;
    TuEnv& env = d_envs[fj.tu_id];
    if (fj.sym_id >= env.num_syms) return;
    SymRec& s = env.syms[fj.sym_id];
    s.body_start = jid;
    s.marks |= SM_HAS_JOB;
}

// Counts how often functions are referred to.
__global__ void k_ir_count(
    const char* __restrict__ d_src, const FuncJob* __restrict__ d_jobs, const TuEnv* __restrict__ d_envs,
    const IrOp* __restrict__ d_ir_arena, const IrFuncMeta* __restrict__ d_meta, const uint32_t* __restrict__ d_icf_canon, IrInfo* __restrict__ d_info, uint32_t total_funcs)
{
    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t jid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; jid < total_funcs; jid += (gridDim.x * blockDim.x) >> 5) {
        const FuncJob& fj = d_jobs[jid];
        const bool copy = (fj.func_flags & 512u) != 0;
        const uint32_t from = copy ? d_icf_canon[jid] : jid;
        if (from >= total_funcs || d_jobs[from].error_code != 0) continue;
        const TuEnv &env = d_envs[fj.tu_id], &owner = d_envs[d_jobs[from].tu_id];
        const IrFuncMeta fm = d_meta[from];
        for (uint32_t i = lane; i < fm.ir_len; i += 32u) {
            const IrOp& o = d_ir_arena[fm.ir_off + i];
            if (!ir_refs_sym(o.op, o.r2)) continue;
            uint32_t sid = (uint32_t)o.imm;
            if (copy) sid = (uint32_t)icf_remap_sym(owner, env, d_src, sid);
            const uint32_t to = ir_job_of(env, sid);
            if (to < total_funcs) atomicAdd(&d_info[to].refs, o.op == IR_CALL_SYM ? 1u : 2u);
        }
    }
}
__global__ void k_ir_count_data(const TuEnv* __restrict__ d_envs, uint32_t num_tus, IrInfo* __restrict__ d_info, uint32_t total_funcs) {
    if (blockIdx.x >= num_tus) return;
    const TuEnv& env = d_envs[blockIdx.x];
    for (uint32_t k = threadIdx.x; k < env.num_data_relocs; k += blockDim.x) {
        const RelocRec& r = env.data_relocs[k];
        const uint32_t to = r.target_kind == REL_SYM ? ir_job_of(env, r.target_id) : UINT32_MAX;
        if (to < total_funcs) atomicAdd(&d_info[to].refs, 2u);
    }
}

// Functions that share their code with one of another file can call a function that is not the same one in
// both files. Such a function gets its own code again.
__global__ void k_ir_unshare(
    const char* __restrict__ d_src,
    FuncJob* __restrict__ d_jobs,
    const TuEnv* __restrict__ d_envs,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon,
    IrInfo* __restrict__ d_info,
    uint32_t total_funcs,
    uint32_t* __restrict__ d_changed)
{
    const uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs || !(d_jobs[jid].func_flags & 512u) || d_icf_canon[jid] >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    const uint32_t canon = d_icf_canon[jid];
    const TuEnv &env = d_envs[fj.tu_id], &from = d_envs[d_jobs[canon].tu_id];
    const IrFuncMeta fm = d_meta[canon];
    const IrOp* ops = d_ir_arena + fm.ir_off;
    auto own = [&](uint64_t sid) {
        const int32_t s = icf_remap_sym(from, env, d_src, (uint32_t)sid);
        return s >= 0 ? (uint32_t)s : (uint32_t)sid;
    };
    auto same_code = [&](uint32_t a, uint32_t b) {
        if (a >= total_funcs || b >= total_funcs) return a == b;
        const uint32_t ca = (d_jobs[a].func_flags & 512u) ? d_icf_canon[a] : a, cb = (d_jobs[b].func_flags & 512u) ? d_icf_canon[b] : b;
        // Only what the function itself is counts below, not how often it is called.
        return ca == cb && (d_jobs[a].func_flags & 1u) && (d_jobs[b].func_flags & 1u);
    };
    bool differs = false;
    for (uint32_t i = 0; i < fm.ir_len && !differs; i++) {
        if (ops[i].op != IR_CALL_SYM) continue;
        const uint32_t a = ir_job_of(from, ops[i].imm), b = ir_job_of(env, own(ops[i].imm));
        if (a == UINT32_MAX && b == UINT32_MAX) continue;
        differs = !same_code(a, b);
    }
    if (!differs) return;
    const uint32_t off = atomicAdd(d_ir_bump, fm.ir_len);
    if (off + fm.ir_len > ir_arena_cap) return; // the batch runs again with a larger arena
    for (uint32_t i = 0; i < fm.ir_len; i++) {
        IrOp o = ops[i];
        if (ir_refs_sym(o.op, o.r2)) o.imm = own(o.imm);
        d_ir_arena[off + i] = o;
    }
    d_meta[jid] = fm;
    d_meta[jid].ir_off = off;
    atomicAnd(&fj.func_flags, ~512u);
    atomicOr(d_changed, 1u);
}

__global__ void k_ir_len(const IrFuncMeta* __restrict__ d_meta, IrInfo* __restrict__ d_info, uint32_t total_funcs) {
    const uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid < total_funcs) d_info[jid].len = d_meta[jid].ir_len;
}
// Lists the pairs of a function and one that it may copy. Without d_edges only counts them.
__global__ void k_ir_edges(
    const FuncJob* __restrict__ d_jobs, const TuEnv* __restrict__ d_envs, const IrOp* __restrict__ d_ir_arena, const IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon, const IrInfo* __restrict__ d_info, uint32_t total_funcs, uint32_t* __restrict__ d_count, uint32_t* __restrict__ d_edges)
{
    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t jid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; jid < total_funcs; jid += (gridDim.x * blockDim.x) >> 5) {
        const FuncJob& fj = d_jobs[jid];
        if ((fj.func_flags & 512u) || fj.error_code != 0) continue;
        const IrFuncMeta fm = d_meta[jid];
        const IrOp* ops = d_ir_arena + fm.ir_off;
        const IrCallees c{d_jobs, d_envs[fj.tu_id], d_info, d_meta, d_ir_arena, d_icf_canon, total_funcs, jid};
        for (uint32_t base = 0u; base < fm.ir_len; base += 32u) {
            const uint32_t i = base + lane;
            uint32_t code = UINT32_MAX;
            const bool mine = i < fm.ir_len && ops[i].op == IR_CALL_SYM && c.candidate(ops[i].imm, code);
            const uint32_t all = __ballot_sync(0xFFFFFFFFu, mine);
            if (!all) continue;
            uint32_t at = lane == 0u ? atomicAdd(d_count, (uint32_t)__popc(all)) : 0u;
            at = __shfl_sync(0xFFFFFFFFu, at, 0) + (uint32_t)__popc(all & ((1u << lane) - 1u));
            if (mine && d_edges) { d_edges[at * 2u] = jid; d_edges[at * 2u + 1u] = code; }
        }
    }
}
__global__ void k_ir_level(const uint32_t* __restrict__ d_edges, uint32_t num_edges, uint32_t* __restrict__ d_level, uint32_t* __restrict__ d_changed) {
    bool changed = false;
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k < num_edges; k += gridDim.x * blockDim.x) {
        const uint32_t from = d_edges[k * 2u], to = d_edges[k * 2u + 1u];
        const uint32_t level = *(volatile uint32_t*)&d_level[to] + 1u;
        if (level < INLINE_LEVELS && level > atomicMax(&d_level[from], level)) changed = true;
    }
    if (changed) atomicOr(d_changed, 1u);
}

// The slowest function of k_ir_optimize, for HIP_CC_TRACE
struct FlowTrace { uint32_t kclk, ops, steps, labels, slots, run_kclk, unused_kclk, wait_kclk, total_mclk; };

// Copies the functions that a function calls into it, follows constants, and removes what is not needed then.
// One function per warp, in the order of their levels.
__global__ __launch_bounds__(64) void k_ir_optimize(
    const char* __restrict__ d_src,
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_order,
    const TuEnv* __restrict__ d_envs,
    uint32_t total_funcs,
    uint32_t* __restrict__ d_next_job,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon,
    uint8_t* __restrict__ d_icf_ok,
    IrInfo* __restrict__ d_info,
    uint8_t* __restrict__ d_scratch,
    bool copy_calls,
    uint32_t opt_limit, // see ir_left_out()
    FlowTrace* __restrict__ d_trace)
{
    __shared__ FlowSmem s_mem[2];
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint8_t* scratch = d_scratch + (size_t)(blockIdx.x * 2u + w) * FLOW_SCRATCH_BYTES;
    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(d_next_job, 1u);
        slot = from_lane_0(slot);
        if (slot >= total_funcs) break;
        const uint32_t jid = uniform(d_order[slot]);
        FuncJob& fj = d_jobs[jid];
        IrInfo& info = d_info[jid];
        if (uniform(fj.func_flags & 512u) || uniform(fj.error_code) != 0) continue; // a copy has no IR of its own
        const TuEnv& env = d_envs[uniform(fj.tu_id)];
        const uint64_t t_start = clock64();
        uint32_t ir_off = uniform(d_meta[jid].ir_off), n = uniform(d_meta[jid].ir_len);
        const uint32_t own_off = ir_off, own_n = n;
        uint64_t t0 = t_start;

        // ---- Copy what it calls ----
        if (copy_calls && uniform((uint32_t)info.level) != 0u && n >= 5u && (n + 1u) * 4u <= FLOW_SCRATCH_BYTES && uniform((uint32_t)d_ir_arena[ir_off + 2u].op) == IR_PROLOGUE_SUB_RSP) {
            const IrOp* ops = d_ir_arena + ir_off;
            const IrCallees callees{d_jobs, env, d_info, d_meta, d_ir_arena, d_icf_canon, total_funcs, jid};
            // The functions of lower levels are done or in work: they come earlier in the order.
            for (uint32_t i = lane; i < n; i += 32u) {
                uint32_t code;
                if (ops[i].op != IR_CALL_SYM || !callees.candidate(ops[i].imm, code) || d_info[code].level >= info.level) continue;
                while (!*(volatile uint32_t*)&d_info[code].done) __nanosleep(1024u);
            }
            __threadfence(); // pairs with the one before `done` is set
            t0 = clock64();
            uint32_t* at = (uint32_t*)scratch; // where each op goes
            uint32_t total = 0u, frame = 0u, copies = 0u, any = 0u;
            for (uint32_t base = 0u; base < n; base += 32u) {
                const uint32_t i = base + lane;
                bool idle = false;
                IrCallSite site;
                const uint32_t code = i < n ? callees.at(ops, n, i, idle, site) : UINT32_MAX;
                const uint32_t hits = lanes_where(code != UINT32_MAX);
                if (!hits) { if (i < n) at[i] = total + lane; total += n - base < 32u ? n - base : 32u; continue; }
                any = 1u;
                const bool copied = code != UINT32_MAX && !idle;
                const uint32_t len = i >= n ? 0u : copied ? d_meta[code].ir_len : 1u;
                uint32_t sum = len, f = copied ? ir_frame_size(d_ir_arena + d_meta[code].ir_off) + site.args : 0u, c = copied ? d_info[code].copies : 0u;
                for (int o = 1; o < 32; o <<= 1) { const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, sum, o); if (lane >= (uint32_t)o) sum += up; }
                for (int o = 16; o > 0; o >>= 1) { const uint32_t v = __shfl_xor_sync(0xFFFFFFFFu, f, o); if (v > f) f = v; c += __shfl_xor_sync(0xFFFFFFFFu, c, o); }
                if (i < n) at[i] = total + sum - len;
                total += uniform(__shfl_sync(0xFFFFFFFFu, sum, 31));
                if (uniform(f) > frame) frame = uniform(f);
                copies += uniform(c);
            }
            __syncwarp();
            // Without asm of its own, the first copy gets number 1.
            uint32_t copy = 1u;
            for (uint32_t i = lane; i < n; i += 32u) if (ops[i].op == IR_CLABEL || ops[i].op == IR_INLINE_ASM) copy = std::max(copy, 1u + ir_copy(ops[i]));
            for (int o = 16; o > 0; o >>= 1) { const uint32_t v = __shfl_xor_sync(0xFFFFFFFFu, copy, o); if (v > copy) copy = v; }
            copy = uniform(copy);
            if (any && total <= INLINE_MAX_CALLER && copy + copies <= IR_MAX_COPIES) {
                uint32_t off = 0u;
                if (lane == 0u) off = atomicAdd(d_ir_bump, total);
                off = from_lane_0(off);
                if (off + total <= ir_arena_cap) { // else the batch runs again with a larger one
                    IrOp* out = d_ir_arena + off;
                    const int32_t below = (int32_t)ir_frame_size(ops);
                    for (uint32_t i = lane; i < n; i += 32u) {
                        IrOp o = ops[i];
                        if (ir_is_branch(o.op)) o.imm = at[(uint32_t)o.imm];
                        if (i == 2u) o.imm = (uint64_t)below + frame;
                        out[at[i]] = o;
                    }
                    __syncwarp();
                    // One call after the other, all lanes on the same one
                    for (uint32_t base = 0u; base < n; base += 32u) {
                        for (uint32_t todo = lanes_where(base + lane < n && ops[base + lane].op == IR_CALL_SYM); todo; todo &= todo - 1u) {
                            const uint32_t i = base + (uint32_t)__ffs((int)todo) - 1u;
                            bool idle;
                            IrCallSite site;
                            const uint32_t code = uniform(callees.at(ops, n, i, idle, site));
                            if (code == UINT32_MAX) continue;
                            const uint32_t to = uniform(at[i]), end = uniform(at[i + 1u]);
                            if (lane == 0u) {
                                for (uint32_t k = 0; k < site.begins; k++) out[at[site.first + k]] = {IR_NOP, 0, 0, 0, 0, 0};
                                for (uint32_t k = 0; k < site.ends; k++) out[end + k] = {IR_NOP, 0, 0, 0, 0, 0};
                                if (idle) out[to] = {IR_NOP, 0, 0, 0, 0, 0};
                            }
                            if (idle) continue;
                            const IrFuncMeta cm = d_meta[code];
                            const IrOp* from = d_ir_arena + cm.ir_off;
                            const TuEnv& other = d_envs[d_jobs[code].tu_id];
                            const bool foreign = d_jobs[code].tu_id != fj.tu_id; // shared with another file
                            // Below the frame of the copy is room for its arguments on the stack.
                            const int32_t args_at = -(below + (int32_t)ir_frame_size(from) + (int32_t)site.args);
                            if (lane == 0u && site.args) {
                                out[at[site.first]] = {IR_FRESH, 0, 0, 0, site.args, (uint64_t)(int64_t)args_at};
                                for (uint32_t k = site.first + site.begins; k < i; k++) {
                                    IrOp& o = out[at[k]];
                                    if (o.op == IR_MOV_MR64 && o.r1 == RSP) { o.r1 = RBP; o.imm = (uint64_t)((int64_t)o.imm + args_at); }
                                    if (o.op == IR_LEA && o.r2 == RSP) { o.r2 = RBP; o.aux = site.args - (uint32_t)o.imm; o.imm = (uint64_t)((int64_t)o.imm + args_at); }
                                }
                            }
                            for (uint32_t k = lane; k < cm.ir_len; k += 32u) {
                                IrOp o = from[k];
                                if (k == 2u) o = {IR_FRESH, 0, 0, 0, (uint32_t)o.imm, (uint64_t)(-(int64_t)below - (int64_t)o.imm)};
                                else if (k < 2u || o.op == IR_LEAVE) o = {IR_NOP, 0, 0, 0, 0, 0};
                                else if (o.op == IR_RET) o = {IR_JMP, 0, 0, 0, 0, end};
                                else if (ir_is_branch(o.op)) o.imm += to;
                                else if (ir_is_frame_load(o) || ir_is_frame_store(o) || o.op == IR_FRESH || (o.op == IR_LEA && o.r2 == RBP)) {
                                    const int64_t d = (int64_t)o.imm;
                                    o.imm = (uint64_t)(d >= 16 ? args_at + d - 16 : d - below); // 16: behind the saved RBP and the return address
                                }
                                if (o.op == IR_CLABEL || o.op == IR_INLINE_ASM) ir_set_copy(o, copy + ir_copy(o));
                                if (foreign && ir_refs_sym(o.op, o.r2)) { const int32_t s = icf_remap_sym(other, env, d_src, (uint32_t)o.imm); if (s >= 0) o.imm = (uint32_t)s; }
                                out[to + k] = o;
                            }
                            copy += uniform(d_info[code].copies);
                            __syncwarp();
                        }
                    }
                    ir_off = off;
                    n = total;
                    if (lane == 0u && d_icf_ok && d_icf_ok[jid] == 1u) d_icf_ok[jid] = 2u; // the copies can refer to symbols that differ between the files
                    __syncwarp();
                }
            }
        }

        // ---- Clean up ----
        const uint32_t before = n;
        FlowPass p(s_mem[w], d_ir_arena + ir_off, n, lane);
        p.kernel = (uniform(env.compile_flags) & CF_KERNEL_MODEL) != 0u;
        // setjmp() returns twice, with the registers and slots of different times.
        bool twice = false;
        for (uint32_t i = lane; i < n; i += 32u) if (p.ops[i].op == IR_CALL_SYM && p.ops[i].imm < env.num_syms) twice = twice || ir_returns_twice(env.syms[p.ops[i].imm].name_hash);
        twice = lanes_where(twice) != 0u;
        const bool rewrites = (uniform(env.compile_flags) & CF_REWRITE) != 0u, rewrite = rewrites && !uniform((uint32_t)ir_left_out(env, fj, opt_limit));
        const uint64_t t1 = clock64();
        uint64_t t2 = t1, t3 = t1;
        const bool done = !twice && p.run(scratch, rewrite);
        // Rewritten calls in copied functions don't align the stack themselves, see IRF_PAD. If it can't be adjusted to where the
        // copy is, there are no copies in this function. In a kernel, it doesn't matter.
        if (rewrites && !(done && rewrite) && !p.kernel && ir_off != own_off) {
            ir_off = own_off; n = own_n;
            p.ops = d_ir_arena + ir_off; p.n = n;
        } else if (done) {
            t2 = clock64();
            p.drop_unused(rewrite);
            t3 = clock64();
            p.compact(rewrite);
        }
        const bool idle = p.does_nothing();

        // ---- What callers need to know ----
        bool no = twice || p.n < 5u, has_asm = false; // no: a copy would not work in another frame
        uint32_t copies = 0u, args = 0u;
        for (uint32_t i = lane; i < p.n; i += 32u) {
            const IrOp o = p.ops[i];
            const int32_t disp = (int32_t)(int64_t)o.imm;
            if (i < 3u) { if (o.op != (i == 0u ? IR_PUSH : i == 1u ? IR_MOV_RR64 : IR_PROLOGUE_SUB_RSP)) no = true; continue; }
            if (o.op == IR_INLINE_ASM || o.op == IR_RAW_BYTES) has_asm = true;
            if (o.op == IR_CLABEL || o.op == IR_INLINE_ASM) copies = std::max(copies, 1u + ir_copy(o));
            if ((o.op == IR_INLINE_ASM || o.op == IR_CODE_BYTES) && (o.aux & IR_ONLY_ONCE)) no = true;
            if (o.op == IR_SUB_RR64 && o.r1 == RSP) no = true;               // the stack only shrinks when the function returns
            if (o.op == IR_MOV_MR64 && o.r2 == RSP) no = true;
            const FlowPass::Effect e = FlowPass::effect(o);
            if (!((e.reads | e.writes) >> RBP & 1u) || e.reads == FlowPass::EVERY) continue;
            const bool load = ir_is_frame_load(o) || (o.op == IR_LEA && o.r2 == RBP), store = ir_is_frame_store(o);
            if (!load && !store) no = true; // the frame pointer itself
            else if (disp >= 0) { // arguments on the stack
                const uint32_t size = o.op == IR_LEA ? o.aux : load ? FlowPass::load_size(o.op) : FlowPass::store_size(o.op);
                if (disp < 16 || size == 0u) no = true;
                args = std::max(args, (uint32_t)disp + size - 16u);
            }
            if (store && o.r2 == RBP && o.op != IR_MOVSD_MX && o.op != IR_MOVSS_MX) no = true;
        }
        for (int o = 16; o > 0; o >>= 1) {
            const uint32_t c = __shfl_xor_sync(0xFFFFFFFFu, copies, o), a = __shfl_xor_sync(0xFFFFFFFFu, args, o);
            copies = std::max(copies, c);
            args = std::max(args, a);
        }
        const bool fits = lanes_where(no) == 0u;
        has_asm = lanes_where(has_asm) != 0u;
        if (lane == 0u) {
            d_meta[jid].ir_off = ir_off;
            d_meta[jid].ir_len = p.n;
            info.fits = fits ? 1 : 0; info.has_asm = has_asm ? 1 : 0; info.copies = copies; info.args = args;
            if (idle) atomicOr(&fj.func_flags, FJ_IDLE);
            __threadfence();
            *(volatile uint32_t*)&info.done = 1u;
            if (d_trace) {
                const uint64_t t4 = clock64();
                const uint32_t kclk = (uint32_t)((t4 - t0) >> 10);
                atomicAdd(&d_trace->total_mclk, kclk >> 10);
                if (kclk > atomicMax(&d_trace->kclk, kclk)) { d_trace->ops = before; d_trace->steps = p.steps; d_trace->labels = p.num_labels; d_trace->slots = p.nids; d_trace->run_kclk = (uint32_t)((t2 - t1) >> 10); d_trace->unused_kclk = (uint32_t)((t3 - t2) >> 10); d_trace->wait_kclk = (uint32_t)((t0 - t_start) >> 10); }
            }
        }
        __syncwarp();
    }
}

// Removes the ops that were only there for k_ir_optimize. With CF_REWRITE, it runs after registers are assigned, and cleans up
// what became simpler by that.
__global__ __launch_bounds__(64) void k_ir_finish(
    const FuncJob* __restrict__ d_jobs, const TuEnv* __restrict__ d_envs, uint32_t total_funcs, uint32_t opt_limit, IrOp* __restrict__ d_ir_arena, IrFuncMeta* __restrict__ d_meta, uint32_t* __restrict__ d_next_job, uint8_t* __restrict__ d_scratch)
{
    __shared__ FlowSmem s_mem[2];
    const uint32_t lane = threadIdx.x & 31u;
    uint8_t* scratch = d_scratch + (size_t)((blockIdx.x * blockDim.x + threadIdx.x) >> 5) * FLOW_SCRATCH_BYTES;
    while (true) {
        uint32_t jid = 0u;
        if (lane == 0u) jid = atomicAdd(d_next_job, 1u);
        jid = from_lane_0(jid);
        if (jid >= total_funcs) break;
        if ((d_jobs[jid].func_flags & 512u) || d_jobs[jid].error_code != 0) continue;
        const TuEnv& env = d_envs[uniform(d_jobs[jid].tu_id)];
        FlowPass p(s_mem[threadIdx.x >> 5], d_ir_arena + d_meta[jid].ir_off, uniform(d_meta[jid].ir_len), lane);
        bool twice = false; // as in k_ir_optimize
        for (uint32_t i = lane; i < p.n; i += 32u) if (p.ops[i].op == IR_CALL_SYM && p.ops[i].imm < env.num_syms) twice = twice || ir_returns_twice(env.syms[p.ops[i].imm].name_hash);
        const uint32_t used = uniform((uint32_t)d_meta[jid].used_callee_mask);
        uint32_t restored = 0u;
        for (uint32_t r = 0; r < NUM_CALLEE_SAVED; r++) if (used >> r & 1u) restored |= 1u << callee_saved(r);
        p.finish(scratch, (uniform(env.compile_flags) & CF_REWRITE) != 0u && !lanes_where(twice) && !uniform((uint32_t)ir_left_out(env, d_jobs[jid], opt_limit)), restored);
        if (lane == 0u) d_meta[jid].ir_len = p.n;
        __syncwarp();
    }
}
// The functions that share code get the place of the final code.
__global__ void k_ir_sync_copies(const FuncJob* __restrict__ d_jobs, IrFuncMeta* __restrict__ d_meta, const uint32_t* __restrict__ d_icf_canon, uint32_t total_funcs) {
    const uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid < total_funcs && (d_jobs[jid].func_flags & 512u) && d_icf_canon[jid] < total_funcs) d_meta[jid] = d_meta[d_icf_canon[jid]];
}

// Copies the levels to d_info. `key`: low levels first, then large functions first
__global__ void k_ir_order(const IrFuncMeta* __restrict__ d_meta, const uint32_t* __restrict__ d_level, IrInfo* __restrict__ d_info, uint32_t* __restrict__ d_key, uint32_t* __restrict__ d_job, uint32_t total_funcs) {
    const uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    d_info[jid].level = (uint8_t)d_level[jid];
    d_key[jid] = d_level[jid] << 24 | (0xFFFFFFu - std::min(d_meta[jid].ir_len, 0xFFFFFFu));
    d_job[jid] = jid;
}
#endif
