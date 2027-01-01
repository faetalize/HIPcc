#pragma once
#include "common.hpp"
#include "gpu_x86_enc.hpp"

// ============================================================
// Architecture D: Compact Typed Micro-Op IR (16 bytes/op)
// + GPU Peephole Optimizer, Compare-Branch Fusion, & Callee-Saved RegAlloc
// + Parallel x86-64 Lowering Kernel
// ============================================================

enum IrOpcode : uint8_t {
    IR_NOP = 0,
    IR_UD2,
    IR_RET,
    IR_LEAVE,
    IR_PUSH,
    IR_POP,
    IR_MOV_RR64,
    IR_MOV_RR32,
    IR_MOV_RI64,
    IR_MOV_RI32,
    IR_MOV_RM64,
    IR_MOV_RM32,
    IR_MOVSXD_RM,
    IR_MOVSX_RM8,
    IR_MOVZX_RM8,
    IR_MOVSX_RM16,
    IR_MOVZX_RM16,
    IR_MOV_MR64,
    IR_MOV_MR32,
    IR_MOV_MR16,
    IR_MOV_MR8,
    IR_MOVSX_RR8,
    IR_MOVZX_RR8,
    IR_MOVSX_RR16,
    IR_MOVZX_RR16,
    IR_MOVSXD_RR,
    IR_LEA,
    IR_LEA_RIP_RELOC,
    IR_MOV_RIP_GOT,
    IR_MOV_SYM_32S,
    IR_ADD_RR64, IR_SUB_RR64, IR_AND_RR64, IR_OR_RR64, IR_XOR_RR64, IR_CMP_RR64, IR_TEST_RR64,
    IR_ADD_RR32, IR_SUB_RR32, IR_AND_RR32, IR_OR_RR32, IR_XOR_RR32, IR_CMP_RR32, IR_TEST_RR32,
    IR_ADD_RI64, IR_OR_RI64,  IR_AND_RI64, IR_SUB_RI64, IR_XOR_RI64, IR_CMP_RI64,
    IR_ADD_RI32, IR_OR_RI32,  IR_AND_RI32, IR_SUB_RI32, IR_XOR_RI32, IR_CMP_RI32,
    IR_IMUL_RR64, IR_IMUL_RR32, IR_IMUL_RRI64,
    IR_CQO, IR_CDQ, IR_IDIV64, IR_DIV64, IR_MUL64, IR_IDIV32, IR_DIV32,
    IR_NEG64, IR_NOT64, IR_NEG32, IR_NOT32,
    IR_SHL_CL64, IR_SHR_CL64, IR_SAR_CL64,
    IR_SHL_CL32, IR_SHR_CL32, IR_SAR_CL32,
    IR_SHL_I64,  IR_SHR_I64,  IR_SAR_I64,
    IR_SETCC,
    IR_JMP,          // target_ir_idx in imm
    IR_JCC,          // r1 = cc, target_ir_idx in imm
    IR_CALL_SYM,     // imm = sym_id
    IR_CALL_R64,     // r1 = reg
    IR_REP_MOVSB,
    IR_REP_STOSB,
    IR_BSWAP32, IR_BSWAP64, IR_BSR32, IR_BSR64, IR_BSF32, IR_BSF64, IR_POPCNT32, IR_POPCNT64,
    // SSE2 scalar FP
    IR_MOVSD_RR, IR_MOVSS_RR,
    IR_MOVSD_XM, IR_MOVSD_MX, IR_MOVSS_XM, IR_MOVSS_MX,
    IR_MOVQ_XR,  IR_MOVQ_RX,  IR_MOVD_XR,  IR_MOVD_RX,
    IR_ADDSD, IR_SUBSD, IR_MULSD, IR_DIVSD,
    IR_ADDSS, IR_SUBSS, IR_MULSS, IR_DIVSS,
    IR_UCOMISD, IR_UCOMISS, IR_PXOR_XX,
    IR_CVTSS2SD, IR_CVTSD2SS,
    IR_CVTSI2SD64, IR_CVTSI2SS64, IR_CVTTSD2SI64, IR_CVTTSS2SI64,
    // Frame placeholder (patched with aligned frame size!)
    IR_PROLOGUE_SUB_RSP,
    // Inline assembly & symbolic C labels for asm goto
    IR_ASM_BARRIER,
    IR_INLINE_ASM,   // imm = ((uint64_t)len << 32) | off in env.asm_text, r2 = the callee-saved registers that it changes, see CALLEE_SAVED
    IR_CLABEL,       // imm = ((uint64_t)len << 32) | off in ts.d_src
    IR_RAW_BYTES,    // r1 = len (1..8), imm = packed LE machine bytes (Tier-1 GPU inline asm!), r2 as above
    // Like IR_RAW_BYTES, but from the compiler itself: touches no callee-saved register, and reaches
    // stack slots only through an address made by IR_LEA. Functions with it are still optimized.
    IR_CODE_BYTES,
    IR_TLS_ADDR,     // r1 = dst, imm = sym_id of a thread-local variable
    // No code, only for gpu_ir_flow.hpp
    IR_NORETURN,     // control does not get here
    IR_ASM_EDGE,     // the `asm goto` before it can jump to imm
    IR_ASM_SYM,      // the asm before it uses the symbol imm
    IR_FRESH,        // the aux bytes of the frame at imm are for something new now: nobody has their address
    IR_HOLE          // task imm has the code that belongs here, see gpu_fork.hpp; only until k_fork_join()
};

// Bit k of a mask stands for CALLEE_SAVED[k].
__host__ __device__ __forceinline__ uint8_t callee_saved(uint32_t k) { return k == 0u ? RBX : (uint8_t)(R12 + k - 1u); }
static constexpr uint32_t NUM_CALLEE_SAVED = 5u;
__host__ __device__ __forceinline__ bool is_callee_saved(uint8_t r) { return r == RBX || (r >= R12 && r <= R15); }

// Of the calls, in aux. IRC_PLAIN: nothing around the call aligns the stack any more; from bit 8 on is the number of
// 8-byte arguments on the stack.
static constexpr uint32_t IRC_AL = 1u, IRC_PLAIN = 2u, IRC_ARGS_SHIFT = 8u;

// Of a division: it can't trap.
static constexpr uint8_t IRF_SAFE = 0x80;
// Of IR_SUB_RI64 and IR_ADD_RI64 with RSP around a call: aligns the stack, by 0 or 8. In a copy of the function in another
// one, that can change.
static constexpr uint8_t IRF_PAD = 0x80;

// Of IR_LEA: anything may happen to the object from here on (a volatile one).
static constexpr uint8_t IRF_ESCAPES = 0x40;

__host__ __device__ __forceinline__ bool ir_is_branch(uint8_t op) { return op == IR_JMP || op == IR_JCC || op == IR_ASM_EDGE; }

// Whether the op's imm is the symbol it refers to.
__host__ __device__ __forceinline__ bool ir_refs_sym(uint8_t op, uint8_t r2) {
    return op == IR_CALL_SYM || op == IR_MOV_RIP_GOT || op == IR_MOV_SYM_32S || op == IR_TLS_ADDR || op == IR_ASM_SYM ||
           (op == IR_LEA_RIP_RELOC && r2 == REL_SYM);
}

// The labels of an `asm goto` have names. Each copy of its function in another one gets its own: the
// number of the copy is in these fields of IR_INLINE_ASM and IR_CLABEL, 0 for the function itself.
static constexpr uint32_t IR_INPUTS_KNOWN = 0x80000000u, IR_ONLY_ONCE = 0x40000000u, IR_MAX_COPIES = 0x3FFFu;

struct alignas(16) IrOp {
    uint8_t  op;
    uint8_t  r1;      // dst / base / cc / tkind
    uint8_t  r2;      // src / aux
    uint8_t  flags;   // bit 0 = is_branch_target
    uint32_t aux;     // addend or secondary field
    uint64_t imm;     // imm64, disp32, target IR idx, or sym_id
};
__host__ __device__ __forceinline__ uint32_t ir_copy(const IrOp& o) { return o.op == IR_CLABEL ? o.r1 | (uint32_t)o.r2 << 8 : o.aux >> 16 & IR_MAX_COPIES; }
__host__ __device__ __forceinline__ void ir_set_copy(IrOp& o, uint32_t copy) {
    if (o.op == IR_CLABEL) { o.r1 = (uint8_t)copy; o.r2 = (uint8_t)(copy >> 8); }
    else o.aux = (o.aux & ~(IR_MAX_COPIES << 16)) | copy << 16;
}

// ============================================================
// X64IrRec: Drop-in IR Recorder matching X64Asm's API for Kernel D1
// ============================================================
struct X64IrRec {
    IrOp*    ops;
    uint32_t pos;        // current IR instruction count
    uint32_t cap;
    uint32_t num_relocs; // unused in IR stage (relocs emitted in Kernel D3!)
    bool     overflow;
    uint8_t  next_seg;   // 0=none, 1=%gs:, 2=%fs: (applied to next emitted IrOp!)

    __device__ __forceinline__ void set_next_seg(uint8_t seg) { next_seg = seg; }

    __device__ __forceinline__ uint32_t emit_ir(uint8_t op, uint8_t r1 = 0, uint8_t r2 = 0, uint64_t imm = 0, uint32_t aux = 0) {
        uint32_t idx = pos;
        uint8_t fl = (uint8_t)((next_seg & 3u) << 4);
        next_seg = 0;
        if (pos < cap) {
            uint64_t lo = (uint64_t)op | ((uint64_t)r1 << 8) | ((uint64_t)r2 << 16) |
                          ((uint64_t)fl << 24) | ((uint64_t)aux << 32);
            reinterpret_cast<ulonglong2*>(ops)[pos] = make_ulonglong2(lo, imm);
        } else {
            overflow = true;
        }
        pos++;
        return idx;
    }

    // Special raw-byte hooks used only by prologue `sub rsp, imm32` in compile_function():
    __device__ __forceinline__ void emit8(uint8_t) {}
    __device__ __forceinline__ void rex(bool, uint8_t, uint8_t, uint8_t) {}
    __device__ __forceinline__ void modrm(uint8_t, uint8_t, uint8_t) {}
    __device__ __forceinline__ void emit32(uint32_t imm) { emit_ir(IR_PROLOGUE_SUB_RSP, RSP, 0, imm); }
    __device__ __forceinline__ void patch32(uint32_t at, uint32_t v) {
        if (at < cap) ops[at].imm = v;
    }
    __device__ __forceinline__ bool try_get_single_imm(uint32_t start_pos, int64_t& out_val) const {
        if (!overflow && pos == start_pos + 1u && start_pos < cap) {
            const IrOp& o = ops[start_pos];
            if ((o.op == IR_MOV_RI64 || o.op == IR_MOV_RI32) && o.r1 == RAX) {
                out_val = (int64_t)o.imm;
                return true;
            }
        }
        return false;
    }
    __device__ __forceinline__ bool try_pop_rax_load(uint32_t start_pos) {
        if (!overflow && pos > start_pos && pos <= cap) {
            const IrOp& o = ops[pos - 1u];
            if (((o.op == IR_MOV_RM64 || o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM ||
                  o.op == IR_MOVSX_RM8 || o.op == IR_MOVZX_RM8 || o.op == IR_MOVSX_RM16 || o.op == IR_MOVZX_RM16) &&
                 o.r1 == RAX && o.r2 == RAX && o.imm == 0) ||
                ((o.op == IR_MOVSD_XM || o.op == IR_MOVSS_XM) &&
                 o.r1 == XMM0 && o.r2 == RAX && o.imm == 0)) {
                pos--;
                return true;
            }
        }
        return false;
    }

    __device__ __forceinline__ void nop()   { emit_ir(IR_NOP); }
    __device__ __forceinline__ void ud2()   { emit_ir(IR_UD2); }
    __device__ __forceinline__ void asm_barrier() { emit_ir(IR_ASM_BARRIER); }
    // `inputs` has a bit for each register that the asm reads. The analysis in gpu_ir_flow.hpp needs it: an
    // address that is left in another register does not get out.
    static constexpr uint32_t INPUTS_KNOWN = IR_INPUTS_KNOWN, ONLY_ONCE = IR_ONLY_ONCE; // ONLY_ONCE: a copy of it would not work
    __device__ __forceinline__ void own_address() { emit_ir(IR_CODE_BYTES, 7, 0, 0x058D48ull, INPUTS_KNOWN | ONLY_ONCE); } // lea 0(%rip), %rax
    __device__ __forceinline__ void inline_asm(uint32_t off, uint32_t len, uint32_t inputs, uint8_t changed) {
        emit_ir(IR_INLINE_ASM, 0, changed, ((uint64_t)len << 32) | (uint64_t)off, inputs | INPUTS_KNOWN);
    }
    // The value of the register becomes unknown to the optimizer.
    __device__ __forceinline__ void hide(uint8_t r) { emit_ir(IR_CODE_BYTES, 0, 0, 0, (1u << r) | INPUTS_KNOWN); }
    __device__ __forceinline__ void fresh(int32_t disp, uint32_t size) { emit_ir(IR_FRESH, 0, 0, (uint64_t)(int64_t)disp, size); }
    __device__ __forceinline__ uint32_t hole(uint32_t task) { return emit_ir(IR_HOLE, 0, 0, task); }
    __device__ __forceinline__ void noreturn() { emit_ir(IR_NORETURN); }
    __device__ __forceinline__ uint32_t asm_edge() { return emit_ir(IR_ASM_EDGE, 0, 0, UINT32_MAX); }
    __device__ __forceinline__ void asm_sym(uint32_t sym_id) { emit_ir(IR_ASM_SYM, 0, 0, sym_id); }
    // The address of a volatile object: its content is never known.
    __device__ __forceinline__ void lea_volatile(uint8_t d, uint8_t b, int32_t disp, uint32_t obj_sz) {
        const uint32_t at = emit_ir(IR_LEA, d, b, (uint64_t)(int64_t)disp, obj_sz);
        if (at < cap) ops[at].flags |= IRF_ESCAPES;
    }
    __device__ __forceinline__ void clabel(uint32_t off, uint32_t len, uint32_t inline_id = 0) {
        emit_ir(IR_CLABEL, 0, 0, ((uint64_t)len << 32) | (uint64_t)off, inline_id);
    }
    __device__ __forceinline__ void ret()   { emit_ir(IR_RET); }
    __device__ __forceinline__ void leave() { emit_ir(IR_LEAVE); }
    __device__ __forceinline__ void push(uint8_t r) { emit_ir(IR_PUSH, r); }
    __device__ __forceinline__ void pop(uint8_t r)  { emit_ir(IR_POP, r); }

    __device__ __forceinline__ void mov_rr64(uint8_t d, uint8_t s) { emit_ir(IR_MOV_RR64, d, s); }
    __device__ __forceinline__ void mov_rr32(uint8_t d, uint8_t s) { emit_ir(IR_MOV_RR32, d, s); }
    __device__ __forceinline__ void mov_ri64(uint8_t d, uint64_t imm) { emit_ir(IR_MOV_RI64, d, 0, imm); }
    __device__ __forceinline__ void mov_ri32(uint8_t d, uint32_t imm) { emit_ir(IR_MOV_RI32, d, 0, imm); }

    __device__ __forceinline__ bool loads_slot(uint32_t at, int32_t slot) const {
        return ops[at].op == IR_MOV_RM64 && ops[at].r2 == RBP && ops[at].imm == (uint64_t)(int64_t)slot;
    }
    __device__ __forceinline__ void mov_rm64(uint8_t d, uint8_t b, int32_t disp)   { emit_ir(IR_MOV_RM64, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void mov_rm32(uint8_t d, uint8_t b, int32_t disp)   { emit_ir(IR_MOV_RM32, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movsxd_rm(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVSXD_RM, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movsx_rm8(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVSX_RM8, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movzx_rm8(uint8_t d, uint8_t b, int32_t disp)  { emit_ir(IR_MOVZX_RM8, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movsx_rm16(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSX_RM16, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movzx_rm16(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVZX_RM16, d, b, (uint64_t)(int64_t)disp); }

    __device__ __forceinline__ void mov_mr64(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR64, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void mov_mr32(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR32, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void mov_mr16(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOV_MR16, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void mov_mr8(uint8_t b, int32_t disp, uint8_t s)  { emit_ir(IR_MOV_MR8,  b, s, (uint64_t)(int64_t)disp); }

    __device__ __forceinline__ void movsx_rr8(uint8_t d, uint8_t s)  { emit_ir(IR_MOVSX_RR8, d, s); }
    __device__ __forceinline__ void movzx_rr8(uint8_t d, uint8_t s)  { emit_ir(IR_MOVZX_RR8, d, s); }
    __device__ __forceinline__ void movsx_rr16(uint8_t d, uint8_t s) { emit_ir(IR_MOVSX_RR16, d, s); }
    __device__ __forceinline__ void movzx_rr16(uint8_t d, uint8_t s) { emit_ir(IR_MOVZX_RR16, d, s); }
    __device__ __forceinline__ void movsxd_rr(uint8_t d, uint8_t s)  { emit_ir(IR_MOVSXD_RR, d, s); }

    __device__ __forceinline__ void lea(uint8_t d, uint8_t b, int32_t disp, uint32_t obj_sz = 0) { emit_ir(IR_LEA, d, b, (uint64_t)(int64_t)disp, obj_sz); }
    __device__ __forceinline__ void lea_rip_reloc(uint8_t d, uint32_t tid, int32_t addend, uint8_t tkind) {
        emit_ir(IR_LEA_RIP_RELOC, d, tkind, tid, (uint32_t)addend);
    }
    __device__ __forceinline__ void mov_rip_got(uint8_t d, uint32_t sym_id) { emit_ir(IR_MOV_RIP_GOT, d, 0, sym_id); }
    __device__ __forceinline__ void mov_sym_32s(uint8_t d, uint32_t sym_id) { emit_ir(IR_MOV_SYM_32S, d, 0, sym_id); }

    __device__ __forceinline__ void tls_addr(uint8_t d, uint32_t sym_id)    { emit_ir(IR_TLS_ADDR, d, 0, sym_id); }
    __device__ __forceinline__ void code_bytes(uint8_t n, uint64_t v)       { emit_ir(IR_CODE_BYTES, n, 0, v); }

    __device__ __forceinline__ void add_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_ADD_RR64, d, s); }
    __device__ __forceinline__ void sub_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_SUB_RR64, d, s); }
    __device__ __forceinline__ void and_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_AND_RR64, d, s); }
    __device__ __forceinline__ void or_rr64(uint8_t d, uint8_t s)   { emit_ir(IR_OR_RR64, d, s); }
    __device__ __forceinline__ void xor_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_XOR_RR64, d, s); }
    __device__ __forceinline__ void cmp_rr64(uint8_t d, uint8_t s)  { emit_ir(IR_CMP_RR64, d, s); }
    __device__ __forceinline__ void test_rr64(uint8_t d, uint8_t s) { emit_ir(IR_TEST_RR64, d, s); }

    __device__ __forceinline__ void add_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_ADD_RR32, d, s); }
    __device__ __forceinline__ void sub_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_SUB_RR32, d, s); }
    __device__ __forceinline__ void and_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_AND_RR32, d, s); }
    __device__ __forceinline__ void or_rr32(uint8_t d, uint8_t s)   { emit_ir(IR_OR_RR32, d, s); }
    __device__ __forceinline__ void xor_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_XOR_RR32, d, s); }
    __device__ __forceinline__ void cmp_rr32(uint8_t d, uint8_t s)  { emit_ir(IR_CMP_RR32, d, s); }
    __device__ __forceinline__ void test_rr32(uint8_t d, uint8_t s) { emit_ir(IR_TEST_RR32, d, s); }

    __device__ __forceinline__ void add_ri64(uint8_t d, int32_t imm) { emit_ir(IR_ADD_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void or_ri64(uint8_t d, int32_t imm)  { emit_ir(IR_OR_RI64,  d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void and_ri64(uint8_t d, int32_t imm) { emit_ir(IR_AND_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void sub_ri64(uint8_t d, int32_t imm) { emit_ir(IR_SUB_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void xor_ri64(uint8_t d, int32_t imm) { emit_ir(IR_XOR_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void cmp_ri64(uint8_t d, int32_t imm) { emit_ir(IR_CMP_RI64, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void add_ri32(uint8_t d, int32_t imm) { emit_ir(IR_ADD_RI32, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void or_ri32(uint8_t d, int32_t imm)  { emit_ir(IR_OR_RI32,  d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void and_ri32(uint8_t d, int32_t imm) { emit_ir(IR_AND_RI32, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void sub_ri32(uint8_t d, int32_t imm) { emit_ir(IR_SUB_RI32, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void xor_ri32(uint8_t d, int32_t imm) { emit_ir(IR_XOR_RI32, d, 0, (uint64_t)(int64_t)imm); }
    __device__ __forceinline__ void cmp_ri32(uint8_t d, int32_t imm) { emit_ir(IR_CMP_RI32, d, 0, (uint64_t)(int64_t)imm); }

    // Bytes that the statement so far has pushed and not popped, or UINT32_MAX inside the argument list
    // of a call. Every branch of an expression leaves the stack as it was, so the code can be read in
    // one go.
    __device__ __noinline__ uint32_t pushed_bytes() const {
        int64_t n = 0, before_call = -1;
        for (uint32_t i = 0; i < pos && i < cap; i++) {
            const IrOp& o = ops[i];
            if (o.op == IR_PROLOGUE_SUB_RSP) n = 0;
            else if (o.op == IR_PUSH) n += 8;
            else if (o.op == IR_POP) n -= 8;
            else if (o.op == IR_ADD_RI64 && o.r1 == RSP) n -= (int64_t)o.imm;
            else if (o.op == IR_SUB_RI64 && o.r1 == RSP) n += (int64_t)o.imm;
            else if (o.op == IR_MOV_RR64 && o.r1 == R11 && o.r2 == RSP) before_call = n; // see begin_aligned_call()
            else if (o.op == IR_MOV_RM64 && o.r1 == RSP && o.r2 == RSP && before_call >= 0) { n = before_call; before_call = -1; }
        }
        return before_call >= 0 ? UINT32_MAX : (uint32_t)n;
    }

    __device__ __forceinline__ void imul_rr64(uint8_t d, uint8_t s) { emit_ir(IR_IMUL_RR64, d, s); }
    __device__ __forceinline__ void imul_rr32(uint8_t d, uint8_t s) { emit_ir(IR_IMUL_RR32, d, s); }
    __device__ __forceinline__ void imul_rri64(uint8_t d, uint8_t s, int32_t imm) { emit_ir(IR_IMUL_RRI64, d, s, (uint64_t)(int64_t)imm); }

    __device__ __forceinline__ void cqo() { emit_ir(IR_CQO); }
    __device__ __forceinline__ void cdq() { emit_ir(IR_CDQ); }
    __device__ __forceinline__ void idiv64(uint8_t r) { emit_ir(IR_IDIV64, r); }
    __device__ __forceinline__ void div64(uint8_t r)  { emit_ir(IR_DIV64, r); }
    __device__ __forceinline__ void mul64(uint8_t r)  { emit_ir(IR_MUL64, r); }
    __device__ __forceinline__ void idiv32(uint8_t r) { emit_ir(IR_IDIV32, r); }
    __device__ __forceinline__ void div32(uint8_t r)  { emit_ir(IR_DIV32, r); }
    __device__ __forceinline__ void neg64(uint8_t r)  { emit_ir(IR_NEG64, r); }
    __device__ __forceinline__ void not64(uint8_t r)  { emit_ir(IR_NOT64, r); }
    __device__ __forceinline__ void neg32(uint8_t r)  { emit_ir(IR_NEG32, r); }
    __device__ __forceinline__ void not32(uint8_t r)  { emit_ir(IR_NOT32, r); }

    __device__ __forceinline__ void shl_cl64(uint8_t d) { emit_ir(IR_SHL_CL64, d); }
    __device__ __forceinline__ void shr_cl64(uint8_t d) { emit_ir(IR_SHR_CL64, d); }
    __device__ __forceinline__ void sar_cl64(uint8_t d) { emit_ir(IR_SAR_CL64, d); }
    __device__ __forceinline__ void shl_cl32(uint8_t d) { emit_ir(IR_SHL_CL32, d); }
    __device__ __forceinline__ void shr_cl32(uint8_t d) { emit_ir(IR_SHR_CL32, d); }
    __device__ __forceinline__ void sar_cl32(uint8_t d) { emit_ir(IR_SAR_CL32, d); }
    __device__ __forceinline__ void shl_i64(uint8_t d, uint8_t i) { emit_ir(IR_SHL_I64, d, i); }
    __device__ __forceinline__ void shr_i64(uint8_t d, uint8_t i) { emit_ir(IR_SHR_I64, d, i); }
    __device__ __forceinline__ void sar_i64(uint8_t d, uint8_t i) { emit_ir(IR_SAR_I64, d, i); }

    __device__ __forceinline__ void setcc(uint8_t cc, uint8_t d) { emit_ir(IR_SETCC, cc, d); }
    __device__ __forceinline__ uint32_t jmp_rel32(int32_t = 0) { return emit_ir(IR_JMP, 0, 0, UINT32_MAX); }
    __device__ __forceinline__ uint32_t jcc_rel32(uint8_t cc, int32_t = 0) { return emit_ir(IR_JCC, cc, 0, UINT32_MAX); }
    // A jump to a label of the program holds its number until its target is known, see add_goto().
    __device__ __forceinline__ void number_jump(uint32_t at, uint32_t n) { if (at < cap) ops[at].aux = n; }
    __device__ __forceinline__ bool is_jump(uint32_t at, uint32_t n) const {
        return at < pos && at < cap && (ops[at].op == IR_JMP || ops[at].op == IR_ASM_EDGE) && ops[at].aux == n;
    }
    __device__ __forceinline__ bool is_clabel(uint32_t at, uint32_t off, uint32_t len, uint32_t inline_id) const {
        return at < pos && at < cap && ops[at].op == IR_CLABEL && ops[at].imm == ((uint64_t)len << 32 | off) && ops[at].aux == inline_id;
    }
    __device__ __forceinline__ void patch_branch(uint32_t br_idx, uint32_t target_ir_idx) {
        if (br_idx < cap) ops[br_idx].imm = target_ir_idx;
    }
    // `gp_args`: 1 + the number of argument registers from RDI on that are in use, or 0 if any register can be
    // `al`: a variadic function finds the number of XMM registers in AL (IRC_AL in aux of the op)
    __device__ __forceinline__ uint32_t call_sym(uint32_t sym_id, uint8_t gp_args = 0, bool al = true) { return emit_ir(IR_CALL_SYM, 0, gp_args, sym_id, al ? IRC_AL : 0u); }
    __device__ __forceinline__ uint32_t call_r64(uint8_t r, uint8_t gp_args = 0, bool al = true) { return emit_ir(IR_CALL_R64, r, gp_args, 0, al ? IRC_AL : 0u); }
    __device__ __forceinline__ void rep_movsb() { emit_ir(IR_REP_MOVSB); }
    __device__ __forceinline__ void rep_stosb() { emit_ir(IR_REP_STOSB); }

    __device__ __forceinline__ void bswap32(uint8_t r) { emit_ir(IR_BSWAP32, r); }
    __device__ __forceinline__ void bswap64(uint8_t r) { emit_ir(IR_BSWAP64, r); }
    __device__ __forceinline__ void bsr32(uint8_t d, uint8_t s) { emit_ir(IR_BSR32, d, s); }
    __device__ __forceinline__ void bsr64(uint8_t d, uint8_t s) { emit_ir(IR_BSR64, d, s); }
    __device__ __forceinline__ void bsf32(uint8_t d, uint8_t s) { emit_ir(IR_BSF32, d, s); }
    __device__ __forceinline__ void bsf64(uint8_t d, uint8_t s) { emit_ir(IR_BSF64, d, s); }
    __device__ __forceinline__ void popcnt32(uint8_t d, uint8_t s) { emit_ir(IR_POPCNT32, d, s); }
    __device__ __forceinline__ void popcnt64(uint8_t d, uint8_t s) { emit_ir(IR_POPCNT64, d, s); }

    __device__ __forceinline__ void movsd_rr(uint8_t d, uint8_t s) { emit_ir(IR_MOVSD_RR, d, s); }
    __device__ __forceinline__ void movss_rr(uint8_t d, uint8_t s) { emit_ir(IR_MOVSS_RR, d, s); }
    __device__ __forceinline__ void movsd_xm(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSD_XM, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movsd_mx(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOVSD_MX, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movss_xm(uint8_t d, uint8_t b, int32_t disp) { emit_ir(IR_MOVSS_XM, d, b, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movss_mx(uint8_t b, int32_t disp, uint8_t s) { emit_ir(IR_MOVSS_MX, b, s, (uint64_t)(int64_t)disp); }
    __device__ __forceinline__ void movq_xr(uint8_t d, uint8_t s) { emit_ir(IR_MOVQ_XR, d, s); }
    __device__ __forceinline__ void movq_rx(uint8_t d, uint8_t s) { emit_ir(IR_MOVQ_RX, d, s); }
    __device__ __forceinline__ void movd_xr(uint8_t d, uint8_t s) { emit_ir(IR_MOVD_XR, d, s); }
    __device__ __forceinline__ void movd_rx(uint8_t d, uint8_t s) { emit_ir(IR_MOVD_RX, d, s); }
    __device__ __forceinline__ void addsd(uint8_t d, uint8_t s) { emit_ir(IR_ADDSD, d, s); }
    __device__ __forceinline__ void subsd(uint8_t d, uint8_t s) { emit_ir(IR_SUBSD, d, s); }
    __device__ __forceinline__ void mulsd(uint8_t d, uint8_t s) { emit_ir(IR_MULSD, d, s); }
    __device__ __forceinline__ void divsd(uint8_t d, uint8_t s) { emit_ir(IR_DIVSD, d, s); }
    __device__ __forceinline__ void addss(uint8_t d, uint8_t s) { emit_ir(IR_ADDSS, d, s); }
    __device__ __forceinline__ void subss(uint8_t d, uint8_t s) { emit_ir(IR_SUBSS, d, s); }
    __device__ __forceinline__ void mulss(uint8_t d, uint8_t s) { emit_ir(IR_MULSS, d, s); }
    __device__ __forceinline__ void divss(uint8_t d, uint8_t s) { emit_ir(IR_DIVSS, d, s); }
    __device__ __forceinline__ void ucomisd(uint8_t d, uint8_t s) { emit_ir(IR_UCOMISD, d, s); }
    __device__ __forceinline__ void ucomiss(uint8_t d, uint8_t s) { emit_ir(IR_UCOMISS, d, s); }
    __device__ __forceinline__ void pxor_xx(uint8_t d, uint8_t s) { emit_ir(IR_PXOR_XX, d, s); }
    __device__ __forceinline__ void cvtss2sd(uint8_t d, uint8_t s) { emit_ir(IR_CVTSS2SD, d, s); }
    __device__ __forceinline__ void cvtsd2ss(uint8_t d, uint8_t s) { emit_ir(IR_CVTSD2SS, d, s); }
    __device__ __forceinline__ void cvtsi2sd64(uint8_t d, uint8_t s) { emit_ir(IR_CVTSI2SD64, d, s); }
    __device__ __forceinline__ void cvtsi2ss64(uint8_t d, uint8_t s) { emit_ir(IR_CVTSI2SS64, d, s); }
    __device__ __forceinline__ void cvttsd2si64(uint8_t d, uint8_t s) { emit_ir(IR_CVTTSD2SI64, d, s); }
    __device__ __forceinline__ void cvttss2si64(uint8_t d, uint8_t s) { emit_ir(IR_CVTTSS2SI64, d, s); }
    __device__ __forceinline__ void raw_bytes(const uint8_t* b, uint8_t n, uint32_t inputs, uint8_t changed) {
        uint8_t p = 0;
        while (p < n) {
            uint8_t chunk = (n - p > 8) ? 8 : (n - p);
            uint64_t v = 0;
            for (uint8_t k = 0; k < chunk; k++) v |= ((uint64_t)b[p + k]) << (k * 8);
            emit_ir(IR_RAW_BYTES, chunk, changed, v, inputs | INPUTS_KNOWN);
            p += chunk;
        }
    }
};

// ============================================================
// Kernel D2: GPU Peephole Optimizer + Compare-Branch Fusion + Hot-Local Register Allocation!
// ============================================================
struct IrFuncMeta {
    uint32_t ir_off;
    uint32_t ir_len;
    uint8_t  used_callee_mask; // see callee_saved()
    int32_t  callee_slot[5];   // where each of them is saved, from %rbp
};

__device__ __forceinline__ bool ir_is_load_local(uint8_t op) {
    return op == IR_MOV_RM64 || op == IR_MOV_RM32 || op == IR_MOVSXD_RM;
}
__device__ __forceinline__ bool ir_is_store_local(uint8_t op) {
    return op == IR_MOV_MR64 || op == IR_MOV_MR32;
}

__device__ __forceinline__ bool ir_returns_twice(uint64_t name_hash) {
    constexpr auto fnv = [](const char* s) constexpr -> uint64_t {
        uint64_t h = 14695981039346656037ULL;
        for (const char* p = s; *p; p++) { h ^= (uint8_t)(*p); h *= 1099511628211ULL; }
        return h;
    };
    constexpr uint64_t A = fnv("setjmp"), B = fnv("_setjmp"), C = fnv("__sigsetjmp"), D = fnv("sigsetjmp"), E = fnv("vfork"), F = fnv("__setjmp");
    return name_hash == A || name_hash == B || name_hash == C || name_hash == D || name_hash == E || name_hash == F;
}

// To find a function that the optimizer breaks: with HIP_CC_OPT_LIMIT=n, only names whose hash modulo a million is below n
// take part. That is the same for all files, so a whole kernel can be narrowed down by halving n.
__device__ __forceinline__ bool ir_left_out(const TuEnv& env, const FuncJob& fj, uint32_t limit) {
    return fj.sym_id < env.num_syms && (uint32_t)(env.syms[fj.sym_id].name_hash % 1000000u) >= limit;
}

struct OptTraceRec {
    uint32_t max_kclk;
    uint32_t tu_id;
    uint32_t sym_id;
    uint32_t ir_len;
    uint32_t s0_kclk;
    uint32_t s1_kclk;
    uint32_t s2_setjmp_kclk;
    uint32_t s2_cand_kclk;
    uint32_t s2_lea_kclk;
    uint32_t s2_rew_kclk;
    uint32_t s3_kclk;
    uint32_t nc;
};

struct OptWarpSmem {
    int32_t  ht_disp[256];     // 0 = empty, <0 = negative rbp disp
    uint32_t ht_state[256];    // top 8 bits = kind (0/1/2/3/4/255), low 24 bits = uses
    int32_t  ht_lea_span[256]; // >0 = max LEA span seen at this disp (deduplicates 1,000+ identical LEAs!)
    uint32_t loop_bits[64];    // 1 bit per 64 IR ops (covers up to 131,072 ops!)
    int32_t  lea_disp[128];
    int32_t  lea_span[128];
    uint32_t n_leas;
    uint32_t lea_ovf;
    uint32_t ht_count;
};

__device__ inline void opt_regalloc_warp(
    uint32_t jid,
    uint32_t lane,
    OptWarpSmem& ws,
    const FuncJob* __restrict__ d_jobs,
    const TuEnv* __restrict__ d_envs,
    const char* __restrict__ d_src,
    IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t opt_limit, // see ir_left_out()
    OptTraceRec* __restrict__ d_opt_tr = nullptr)
{
    if (d_jobs[jid].func_flags & 512u) return; // FJ_ICF_DUP: canonical representative optimizes shared IR!
    uint64_t t_all = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
    IrFuncMeta& fm = d_meta[jid];
    uint32_t n = fm.ir_len;
    if (n < 4) return;
    IrOp* ops = d_ir_arena + fm.ir_off;

    uint64_t t_s0 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
    // Clear SMEM tables cooperatively (4 stores/lane for ht, 2 stores/lane for loop_bits)
    ws.loop_bits[lane]      = 0u;
    ws.loop_bits[lane + 32] = 0u;
    for (uint32_t s = lane; s < 256u; s += 32u) {
        ws.ht_disp[s]     = 0;
        ws.ht_state[s]    = 0u;
        ws.ht_lea_span[s] = 0;
    }
    if (lane == 0) { ws.n_leas = 0u; ws.lea_ovf = 0u; ws.ht_count = 0u; }

    // Step 0a (32-lane coalesced): clear flags, detect setjmp and the registers that asm changes. An asm saves and
    // restores those, but its outputs are stored in between, so a variable can't be in one of them.
    const TuEnv& env = d_envs[d_jobs[jid].tu_id];
    uint32_t my_taken = 0u, my_sj = 0u;
    uint32_t nsyms = env.num_syms;
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        ops[i].flags &= 0x30u; // preserve segment prefix bits (4..5)!
        if (op == IR_INLINE_ASM || op == IR_RAW_BYTES) my_taken |= ops[i].r2;
        else if (op == IR_CALL_SYM) {
            uint32_t sid = (uint32_t)ops[i].imm;
            if (sid < nsyms) {
                if (ir_returns_twice(env.syms[sid].name_hash)) my_sj = 1u;
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) my_taken |= __shfl_xor_sync(0xFFFFFFFFu, my_taken, off);
    const uint32_t taken = my_taken;
    const bool left_out = ir_left_out(env, d_jobs[jid], opt_limit);
    bool has_setjmp = (__any_sync(0xFFFFFFFFu, my_sj) != 0);
    __syncwarp();

    // Step 0b (32-lane coalesced): mark branch targets (bit 0) & loop-bucket bitmask in SMEM!
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t tgt = (uint32_t)ops[i].imm;
            if (tgt < n) ops[tgt].flags |= 1u;
            if (!left_out && !has_setjmp && tgt < i && i - tgt <= 2048u) {
                uint32_t b0 = tgt >> 6;
                uint32_t b1 = i >> 6;
                if (b1 >= 2048u) b1 = 2047u;
                for (uint32_t b = b0; b <= b1; b++) {
                    atomicOr(&ws.loop_bits[b >> 5], 1u << (b & 31u));
                }
            }
        }
    }
    __syncwarp();
    if (left_out) return;

    // Partition [0, n) into L1-friendly tiled chunks (256 ops/lane per tile = 128 KB/tile!) for Step 1 & Step 3
    auto is_tgt_c = [&](uint32_t idx) -> bool { return (ops[idx].flags & 1u) != 0; };
    uint64_t t_s1 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;

    // Steps 1 and 3 count on it that nothing reads RAX, RCX and RDX after certain ops. FlowPass, which does all this and
    // more when it rewrites code, lets values stay there.
    const bool rewritten = (env.compile_flags & CF_REWRITE) != 0u;

    // Step 1 (32-lane L1-tiled chunk-parallel): Peephole Push/Pop & Assignment Fusion + Compare-Branch Fusion!
    uint32_t tile_stride = (n < 256u) ? n : (32u * 256u);
    uint32_t lane_chunk  = (n < 256u) ? n : 256u;
    for (uint32_t tbase = 0; tbase < n && !rewritten; tbase += tile_stride) {
        uint32_t c_s = (n < 256u) ? (lane == 0u ? 0u : n) : (tbase + lane * lane_chunk);
        uint32_t c_e = (c_s + lane_chunk < n) ? (c_s + lane_chunk) : n;
        for (uint32_t i = c_s; i < c_e; i++) {
            uint8_t op = ops[i].op;
            if ((ops[i].flags & 0x30u) != 0) continue;
            // Fast 1-byte pre-filter: skip 85% of ops that cannot start 1A/1B/1C/1D!
            if (op != IR_PUSH && op != IR_LEA && op != IR_ADD_RI64 && op != IR_SUB_RI64 && op != IR_MOV_RR64 &&
                op != IR_CMP_RR64 && op != IR_CMP_RR32 && op != IR_CMP_RI64 && op != IR_CMP_RI32) continue;

            // 1A: Eliminate `ADD_RI64 r, 0` / `SUB_RI64 r, 0` / `MOV_RR r, r`
            if ((op == IR_ADD_RI64 || op == IR_SUB_RI64) && ops[i].imm == 0) {
                ops[i].op = IR_NOP; continue;
            }
            if (op == IR_MOV_RR64 && ops[i].r1 == ops[i].r2) {
                ops[i].op = IR_NOP; continue;
            }

            // 1B: Direct Local Assignment Fusion!
            if (op == IR_LEA && ops[i].r1 == RAX && ops[i].r2 == RBP && i + 4 < c_e &&
                !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) && !is_tgt_c(i+4) &&
                ops[i+1].op == IR_PUSH && ops[i+1].r1 == RAX &&
                ops[i+3].op == IR_POP  && ops[i+3].r1 == RCX &&
                (ops[i+4].op == IR_MOV_MR64 || ops[i+4].op == IR_MOV_MR32 || ops[i+4].op == IR_MOV_MR16 || ops[i+4].op == IR_MOV_MR8) &&
                (ops[i+4].flags & 0x30u) == 0 &&
                ops[i+4].r1 == RCX && ops[i+4].r2 == RAX && ops[i+4].imm == 0)
            {
                uint8_t mid = ops[i+2].op;
                bool safe_mid = (mid == IR_MOV_RI64 || mid == IR_MOV_RI32 || mid == IR_MOV_RM64 ||
                                 mid == IR_MOV_RM32 || mid == IR_MOVSXD_RM || mid == IR_MOVZX_RM8 ||
                                 mid == IR_MOVSX_RM8 || mid == IR_MOVZX_RM16 || mid == IR_MOVSX_RM16 ||
                                 mid == IR_LEA || mid == IR_LEA_RIP_RELOC || mid == IR_MOV_RIP_GOT || mid == IR_MOV_SYM_32S);
                if (safe_mid && ops[i+2].r1 == RAX) {
                    uint64_t disp = ops[i].imm;
                    ops[i].op = IR_NOP;
                    ops[i+1].op = IR_NOP;
                    ops[i+3].op = IR_NOP;
                    ops[i+4].r1 = RBP;
                    ops[i+4].imm = disp;
                    continue;
                }
            }

            // 1C: Binary Push/Pop Elimination + Immediate-RHS ALU Fusion!
            if (op == IR_PUSH && ops[i].r1 == RAX && i + 3 < c_e &&
                !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) &&
                ops[i+2].op == IR_POP && ops[i+2].r1 == RCX)
            {
                uint8_t m = ops[i+1].op;
                bool simple_load = (m == IR_MOV_RI64 || m == IR_MOV_RI32 ||
                                    ((m == IR_MOV_RM64 || m == IR_MOV_RM32 || m == IR_MOVSXD_RM ||
                                      m == IR_MOVSX_RM8 || m == IR_MOVZX_RM8 || m == IR_MOVSX_RM16 || m == IR_MOVZX_RM16) &&
                                     ops[i+1].r2 == RBP && (ops[i+1].flags & 0x30u) == 0));
                uint8_t alu = ops[i+3].op;
                if (simple_load && ops[i+1].r1 == RAX) {
                    uint8_t fl3 = ops[i+3].flags;
                    ops[i] = {IR_MOV_RR64, RCX, RAX, ops[i].flags, 0, 0};
                    ops[i+2].op = IR_NOP;
                    if ((m == IR_MOV_RI64 || m == IR_MOV_RI32) &&
                        (int64_t)ops[i+1].imm >= -2147483648LL && (int64_t)ops[i+1].imm <= 2147483647LL) {
                        uint64_t imm = ops[i+1].imm;
                        if (alu == IR_CMP_RR64 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_CMP_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_CMP_RR32 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_CMP_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_ADD_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_ADD_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_AND_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_AND_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_OR_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_OR_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_XOR_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_XOR_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_IMUL_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_IMUL_RRI64, RAX, RAX, fl3, 0, imm};
                        } else if (alu == IR_SUB_RR64 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX &&
                                   i + 4 < c_e && !is_tgt_c(i+4) && ops[i+4].op == IR_MOV_RR64 &&
                                   ops[i+4].r1 == RAX && ops[i+4].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP; ops[i+4].op = IR_NOP;
                            ops[i+3] = {IR_SUB_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_ADD_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_ADD_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_AND_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_AND_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_OR_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_OR_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_XOR_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_XOR_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_SUB_RR32 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX &&
                                   i + 4 < c_e && !is_tgt_c(i+4) && ops[i+4].op == IR_MOV_RR32 &&
                                   ops[i+4].r1 == RAX && ops[i+4].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP; ops[i+4].op = IR_NOP;
                            ops[i+3] = {IR_SUB_RI32, RAX, 0, fl3, 0, imm};
                        } else if (imm < 64 && alu == IR_MOV_RR64 && ops[i+3].r1 == RDX && ops[i+3].r2 == RAX &&
                                   i + 6 < c_e && !is_tgt_c(i+4) && !is_tgt_c(i+5) && !is_tgt_c(i+6) &&
                                   ops[i+4].op == IR_MOV_RR64 && ops[i+4].r1 == RAX && ops[i+4].r2 == RCX &&
                                   ops[i+5].op == IR_MOV_RR64 && ops[i+5].r1 == RCX && ops[i+5].r2 == RDX &&
                                   (ops[i+6].op == IR_SHL_CL64 || ops[i+6].op == IR_SHR_CL64 || ops[i+6].op == IR_SAR_CL64) &&
                                   ops[i+6].r1 == RAX) {
                            uint8_t sh_op = (ops[i+6].op == IR_SHL_CL64) ? IR_SHL_I64 :
                                            (ops[i+6].op == IR_SHR_CL64) ? IR_SHR_I64 : IR_SAR_I64;
                            uint8_t fl6 = ops[i+6].flags;
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3].op = IR_NOP; ops[i+4].op = IR_NOP; ops[i+5].op = IR_NOP;
                            ops[i+6] = {sh_op, RAX, (uint8_t)imm, fl6, 0, 0};
                        }
                    }
                    continue;
                }
            }

            // 1D: Compare + SetCC + Test + JCC Branch Fusion (4 ops -> 2 ops!)
            if ((op == IR_CMP_RR64 || op == IR_CMP_RR32 || op == IR_CMP_RI64 || op == IR_CMP_RI32) &&
                i + 3 < c_e && !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) &&
                ops[i+1].op == IR_SETCC && ops[i+1].r2 == RAX &&
                ops[i+2].op == IR_TEST_RR64 && ops[i+2].r1 == RAX && ops[i+2].r2 == RAX &&
                ops[i+3].op == IR_JCC && (ops[i+3].r1 == CC_E || ops[i+3].r1 == CC_NE))
            {
                uint8_t cc = ops[i+1].r1;
                if (ops[i+3].r1 == CC_E) cc ^= 1;
                ops[i].flags |= 4u;
                ops[i+1].op = IR_NOP;
                ops[i+2].op = IR_NOP;
                ops[i+3].r1 = cc;
                continue;
            }
        }
    }
    __syncwarp();
    if (has_setjmp) return;

    uint64_t t_s2cand = (d_opt_tr && lane == 0) ? clock64() : 0ULL;

    // Step 2A (32-lane coalesced + O(1) bounded-probe SMEM hash table): Collect candidates & stack LEAs!
    auto ht_find_or_add = [&](int32_t d, bool allow_insert) -> int {
        uint32_t h = (((uint32_t)(-d) >> 2) * 2654435761u) & 255u;
        for (uint32_t step = 0; step < 16u; step++) {
            uint32_t p = (h + step) & 255u;
            int32_t cur_d = ws.ht_disp[p];
            if (cur_d == d) return (int)p;
            if (cur_d == 0) {
                if (!allow_insert || ws.ht_count >= 192u) return -1;
                int32_t prev = atomicCAS(&ws.ht_disp[p], 0, d);
                if (prev == 0) { atomicAdd(&ws.ht_count, 1u); return (int)p; }
                if (prev == d) return (int)p;
            }
        }
        return -1;
    };

    auto is_frame_access = [](const IrOp& o) -> bool {
        switch (o.op) {
            case IR_MOV_RM64: case IR_MOVSXD_RM: case IR_MOV_RM32: case IR_MOVSX_RM8: case IR_MOVZX_RM8:
            case IR_MOVSX_RM16: case IR_MOVZX_RM16: case IR_MOVSD_XM: case IR_MOVSS_XM: return o.r2 == RBP;
            case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR8: case IR_MOV_MR16: case IR_MOVSD_MX: case IR_MOVSS_MX: return o.r1 == RBP;
            default: return false;
        }
    };

    for (uint32_t i = lane; i < n; i += 32u) {
        IrOp o = ops[i];
        uint8_t op = o.op;
        if (op == IR_NOP || (o.flags & 0x30u) != 0) continue;
        int32_t d = (int32_t)(int64_t)o.imm;
        if (d >= 0) continue;
        uint8_t req_k = 0;
        int32_t lea_sp = 0;
        if (op == IR_LEA && o.r2 == RBP) {
            req_k = 255;
            lea_sp = o.aux ? (int32_t)o.aux : 1024;
        } else if (op == IR_MOV_RM64 && o.r2 == RBP) req_k = is_callee_saved(o.r1) ? 255 : 1; // what an asm saves stays on the stack, where
        else if (op == IR_MOV_MR64 && o.r1 == RBP) req_k = is_callee_saved(o.r2) ? 255 : 1;   // objtool looks for it
        else if (op == IR_MOVSXD_RM && o.r2 == RBP) req_k = 2;
        else if (op == IR_MOV_RM32 && o.r2 == RBP) req_k = 3;
        else if (op == IR_MOV_MR32 && o.r1 == RBP) req_k = 4;
        else if ((op == IR_MOVSX_RM8 || op == IR_MOVZX_RM8 || op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16 ||
                  op == IR_MOVSD_XM || op == IR_MOVSS_XM) && o.r2 == RBP) req_k = 255;
        else if ((op == IR_MOV_MR8 || op == IR_MOV_MR16 || op == IR_MOVSD_MX || op == IR_MOVSS_MX) &&
                 o.r1 == RBP) req_k = 255;
        else continue;

        int slot = ht_find_or_add(d, lea_sp == 0);
        if (lea_sp > 0) {
            if (slot >= 0) {
                // Deduplicate identical LEAs directly in SMEM hash slot!
                if (ws.ht_lea_span[slot] < lea_sp) atomicMax(&ws.ht_lea_span[slot], lea_sp);
                if ((ws.ht_state[slot] >> 24) != 255u) atomicOr(&ws.ht_state[slot], 255u << 24);
            } else {
                // LEA for a slot not in candidate table: still record deduplicated in lea_disp[128]!
                uint32_t nl = ws.n_leas;
                bool dup = false;
                for (uint32_t l = 0; l < nl && l < 128u; l++) {
                    if (ws.lea_disp[l] == d && ws.lea_span[l] >= lea_sp) { dup = true; break; }
                }
                if (!dup) {
                    uint32_t li = atomicAdd(&ws.n_leas, 1u);
                    if (li < 128u) { ws.lea_disp[li] = d; ws.lea_span[li] = lea_sp; }
                    else ws.lea_ovf = 1u;
                }
            }
            continue;
        }
        if (slot < 0) { ws.lea_ovf = 1u; continue; } // not in the table, so the fallback below has to look at it
        uint32_t b = i >> 6;
        uint32_t w = (b < 2048u && (ws.loop_bits[b >> 5] & (1u << (b & 31u)))) ? 8u : 1u;
        uint32_t old = ws.ht_state[slot];
        while (true) {
            uint8_t cur_k = (uint8_t)(old >> 24);
            uint32_t cur_u = old & 0x00FFFFFFu;
            uint8_t new_k = cur_k;
            if (cur_k == 255u || req_k == 255u) new_k = 255u;
            else if (cur_k == 0u) new_k = req_k;
            else if (cur_k == 4u && (req_k == 2u || req_k == 3u)) new_k = req_k;
            else if (req_k == 4u && (cur_k == 2u || cur_k == 3u)) new_k = cur_k;
            else if (cur_k != req_k) new_k = 255u;
            uint32_t new_u = (new_k == 255u) ? 0u : ((cur_u + w > 65000u) ? 65000u : (cur_u + w));
            uint32_t nv = ((uint32_t)new_k << 24) | new_u;
            if (nv == old) break;
            uint32_t prev = atomicCAS(&ws.ht_state[slot], old, nv);
            if (prev == old) break;
            old = prev;
        }
    }
    __syncwarp();

    // Bytes that accesses of a kind touch; 255 stands for several, none wider than 8.
    auto kind_size = [](uint32_t k) -> int32_t { return (k >= 2u && k <= 4u) ? 4 : 8; };
    {
        // A local can't live in a register if a part of it is also accessed on its own, like the
        // fields of a struct that was stored as one 8-byte value.
        uint32_t drop = 0u;
        for (uint32_t s = lane, r = 0u; s < 256u; s += 32u, r++) {
            const int32_t cd = ws.ht_disp[s];
            const uint32_t k = ws.ht_state[s] >> 24;
            if (cd >= 0 || k == 0u || k == 255u) continue;
            for (int32_t o = -7; o < kind_size(k); o++) {
                if (o == 0 || cd + o >= 0) continue;
                const int t = ht_find_or_add(cd + o, false);
                if (t >= 0 && o + kind_size(ws.ht_state[t] >> 24) > 0) { drop |= 1u << r; break; }
            }
        }
        __syncwarp();
        for (uint32_t s = lane, r = 0u; s < 256u; s += 32u, r++) if ((drop >> r) & 1u) ws.ht_state[s] = 255u << 24;
        __syncwarp();
    }

    uint64_t t_s2lea = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
    // Step 2B (32-lane parallel): Compact unique deduplicated LEAs from ht_lea_span[256] & check overlap!
    if (ws.lea_ovf == 0u) {
        for (uint32_t s = lane; s < 256u; s += 32u) {
            int32_t sp = ws.ht_lea_span[s];
            if (sp > 0) {
                uint32_t li = atomicAdd(&ws.n_leas, 1u);
                if (li < 128u) {
                    ws.lea_disp[li] = ws.ht_disp[s];
                    ws.lea_span[li] = sp;
                } else {
                    ws.lea_ovf = 1u;
                }
            }
        }
        __syncwarp();
        if (ws.lea_ovf == 0u) {
            uint32_t nleas = ws.n_leas;
            if (nleas > 0u) {
                for (uint32_t s = lane; s < 256u; s += 32u) {
                    int32_t cd = ws.ht_disp[s];
                    if (cd < 0 && (ws.ht_state[s] >> 24) != 255u) {
                        for (uint32_t l = 0; l < nleas; l++) {
                            if (cd < ws.lea_disp[l] + ws.lea_span[l] && cd + 8 > ws.lea_disp[l]) {
                                ws.ht_state[s] = (255u << 24);
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    if (ws.lea_ovf != 0u) {
        // Rare fallback (>192 distinct stack locals or >128 unique LEAs): scan ops[] in parallel
        for (uint32_t i = lane; i < n; i += 32u) {
            IrOp o = ops[i];
            const int32_t ad = (int32_t)(int64_t)o.imm;
            if (o.op != IR_NOP && o.op != IR_LEA && ad < 0 && (o.flags & 0x30u) == 0 && is_frame_access(o)) {
                for (uint32_t s = 0; s < 256u; s++) {
                    const int32_t cd = ws.ht_disp[s];
                    if (cd < 0 && cd != ad && cd < ad + 8 && cd + 8 > ad) atomicOr(&ws.ht_state[s], 255u << 24);
                }
                continue;
            }
            if (o.op == IR_LEA && o.r2 == RBP) {
                int32_t bd = (int32_t)(int64_t)o.imm;
                if (bd < 0) {
                    int32_t span = o.aux ? (int32_t)o.aux : 1024;
                    for (uint32_t s = 0; s < 256u; s++) {
                        int32_t cd = ws.ht_disp[s];
                        if (cd < 0 && cd < bd + span && cd + 8 > bd) {
                            atomicOr(&ws.ht_state[s], 255u << 24);
                        }
                    }
                }
            }
        }
    }
    __syncwarp();

    uint64_t t_s2rew = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
    // Step 2C (32-lane warp reduction): Pick the hottest eligible locals, one for each register that is free
    int32_t prom_disp[NUM_CALLEE_SAVED];
    uint8_t prom_kind[NUM_CALLEE_SAVED], prom_reg[NUM_CALLEE_SAVED];
    int nprom = 0;
    uint32_t prom_mask = 0u;

    for (uint32_t r = 0; r < NUM_CALLEE_SAVED; r++) {
        if (taken >> r & 1u) continue;
        uint32_t best_u = 1u; // require >=2 uses
        int32_t  best_s = -1;
        for (uint32_t s = lane; s < 256u; s += 32u) {
            if (ws.ht_disp[s] < 0) {
                uint32_t st = ws.ht_state[s];
                uint8_t k = (uint8_t)(st >> 24);
                uint32_t u = st & 0x00FFFFFFu;
                if (k >= 1u && k <= 3u && u > best_u) {
                    best_u = u;
                    best_s = (int32_t)s;
                }
            }
        }
        // Butterfly warp max reduction (deterministic tie-break on smaller slot index!)
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t ou = __shfl_xor_sync(0xFFFFFFFFu, best_u, off);
            int32_t  os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
            if (os >= 0 && (best_s < 0 || ou > best_u || (ou == best_u && os < best_s))) {
                best_u = ou;
                best_s = os;
            }
        }
        if (best_s < 0) break;
        prom_disp[nprom] = ws.ht_disp[best_s];
        prom_kind[nprom] = (uint8_t)(ws.ht_state[best_s] >> 24);
        prom_reg[nprom] = callee_saved(r);
        prom_mask |= 1u << r;
        if (lane == 0) ws.ht_state[best_s] = (254u << 24);
        __syncwarp();
        nprom++;
    }

    if (nprom == 0) {
        if (d_opt_tr && lane == 0) {
            uint64_t t_end = clock64();
            uint32_t kclk = (uint32_t)((t_end - t_all) >> 10);
            if (kclk > atomicMax(&d_opt_tr->max_kclk, kclk)) {
                d_opt_tr->tu_id = d_jobs[jid].tu_id; d_opt_tr->sym_id = d_jobs[jid].sym_id; d_opt_tr->ir_len = n;
                d_opt_tr->s0_kclk = (uint32_t)((t_s1 - t_s0) >> 10);
                d_opt_tr->s1_kclk = (uint32_t)((t_s2cand - t_s1) >> 10);
                d_opt_tr->s2_setjmp_kclk = 0u;
                d_opt_tr->s2_cand_kclk = (uint32_t)((t_s2lea - t_s2cand) >> 10);
                d_opt_tr->s2_lea_kclk = (uint32_t)((t_s2rew - t_s2lea) >> 10);
                d_opt_tr->s2_rew_kclk = 0u; d_opt_tr->s3_kclk = 0u; d_opt_tr->nc = ws.n_leas;
            }
        }
        return;
    }

    uint32_t used_mask = 0u;
    if (lane == 0) {
        for (uint32_t i = 0; i < 8u && i < n; i++) {
            if (ops[i].op == IR_PROLOGUE_SUB_RSP) {
                uint32_t orig_frame = (uint32_t)ops[i].imm;
                // A register is saved where its variable was, if there is room: the stack of a kernel is small.
                uint32_t more = 0u;
                for (int k = 0; k < nprom; k++) {
                    const uint32_t reg = prom_reg[k] == RBX ? 0u : (uint32_t)(prom_reg[k] - R12) + 1u;
                    fm.callee_slot[reg] = prom_kind[k] == 1u ? prom_disp[k] : -(int32_t)(orig_frame + (more += 8u));
                }
                ops[i].imm = orig_frame + ((more + 15u) & ~15u);
                used_mask = prom_mask;
                fm.used_callee_mask = (uint8_t)used_mask;
                break;
            }
        }
    }
    used_mask = __shfl_sync(0xFFFFFFFFu, used_mask, 0);
    if (used_mask == 0u) return;

    // Step 2D (32-lane coalesced): Rewrite promoted local accesses using prom_disp[0..4] in REGISTERS!
    for (uint32_t i = lane; i < n; i += 32u) {
        IrOp o = ops[i];
        uint8_t op = o.op;
        if ((o.flags & 0x30u) != 0) continue;
        if ((op == IR_MOV_RM64 || op == IR_MOVSXD_RM || op == IR_MOV_RM32) && o.r2 == RBP) {
            int32_t d = (int32_t)(int64_t)o.imm;
            for (int r = 0; r < nprom; r++) {
                if (prom_disp[r] == d) {
                    uint8_t preg = prom_reg[r];
                    if (op == IR_MOV_RM64) ops[i] = {IR_MOV_RR64, o.r1, preg, o.flags, 0, 0};
                    else if (op == IR_MOVSXD_RM) ops[i] = {IR_MOVSXD_RR, o.r1, preg, o.flags, 0, 0};
                    else ops[i] = {IR_MOV_RR32, o.r1, preg, o.flags, 0, 0};
                    break;
                }
            }
        } else if ((op == IR_MOV_MR64 || op == IR_MOV_MR32) && o.r1 == RBP) {
            int32_t d = (int32_t)(int64_t)o.imm;
            for (int r = 0; r < nprom; r++) {
                if (prom_disp[r] == d) {
                    uint8_t preg = prom_reg[r];
                    if (op == IR_MOV_MR64) ops[i] = {IR_MOV_RR64, preg, o.r2, o.flags, 0, 0};
                    else if (prom_kind[r] == 2) ops[i] = {IR_MOVSXD_RR, preg, o.r2, o.flags, 0, 0};
                    else ops[i] = {IR_MOV_RR32, preg, o.r2, o.flags, 0, 0};
                    break;
                }
            }
        }
    }
    __syncwarp();

    uint64_t t_s3 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
    // Step 3 (32-lane L1-tiled chunk-parallel): Post-RegAlloc Peephole Pass!
    auto is_prom_reg = [](uint8_t r) -> bool { return is_callee_saved(r); };
    auto is_load_from_prom = [&](const IrOp& o) -> bool {
        return (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32 || o.op == IR_MOVSXD_RR) &&
               o.r1 == RAX && is_prom_reg(o.r2);
    };
    for (uint32_t tbase = 0; tbase < n && !rewritten; tbase += tile_stride) {
        uint32_t c_s = (n < 256u) ? (lane == 0u ? 0u : n) : (tbase + lane * lane_chunk);
        uint32_t c_e = (c_s + lane_chunk < n) ? (c_s + lane_chunk) : n;
        for (uint32_t i = c_s; i < c_e; i++) {
            uint8_t op = ops[i].op;
            if ((ops[i].flags & 0x30u) != 0) continue;
            if (op != IR_MOV_RR64 && op != IR_MOV_RR32 && op != IR_MOVSXD_RR) continue;

            // 3A: Store-reload / copy-back elimination
            if (i + 1 < c_e && !is_tgt_c(i+1) &&
                ((op == IR_MOV_RR64 && ops[i+1].op == IR_MOV_RR64) ||
                 (op == IR_MOV_RR32 && ops[i+1].op == IR_MOV_RR32)) &&
                ops[i].r1 == ops[i+1].r2 && ops[i].r2 == ops[i+1].r1) {
                ops[i+1].op = IR_NOP;
                continue;
            }

            // 3B: `MOV RAX, p; CMP_RI64/32 RAX, imm` (flags&4) -> `CMP_RI p, imm`
            if (is_load_from_prom(ops[i]) && i + 1 < c_e && !is_tgt_c(i+1) &&
                (ops[i+1].op == IR_CMP_RI64 || ops[i+1].op == IR_CMP_RI32) &&
                ops[i+1].r1 == RAX && (ops[i+1].flags & 4u)) {
                uint8_t p = ops[i].r2;
                ops[i].op = IR_NOP;
                ops[i+1].r1 = p;
                continue;
            }

            // 3C/3D: Promoted-register binary compare/ALU fusion
            if (is_load_from_prom(ops[i]) && i + 4 < c_e &&
                !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) && !is_tgt_c(i+4) &&
                ops[i+1].op == IR_MOV_RR64 && ops[i+1].r1 == RCX && ops[i+1].r2 == RAX &&
                is_load_from_prom(ops[i+2]) && ops[i+3].op == IR_NOP) {
                uint8_t p1 = ops[i].r2;
                uint8_t p2 = ops[i+2].r2;
                uint8_t op4 = ops[i+4].op;
                if ((op4 == IR_CMP_RR64 || op4 == IR_CMP_RR32) &&
                    ops[i+4].r1 == RCX && ops[i+4].r2 == RAX && (ops[i+4].flags & 4u)) {
                    ops[i].op = IR_NOP; ops[i+1].op = IR_NOP; ops[i+2].op = IR_NOP;
                    ops[i+4].r1 = p1; ops[i+4].r2 = p2;
                    continue;
                }
                if ((op4 == IR_ADD_RR64 || op4 == IR_ADD_RR32 || op4 == IR_AND_RR64 || op4 == IR_AND_RR32 ||
                     op4 == IR_OR_RR64  || op4 == IR_OR_RR32  || op4 == IR_XOR_RR64 || op4 == IR_XOR_RR32 ||
                     op4 == IR_IMUL_RR64 || op4 == IR_IMUL_RR32) &&
                    ops[i+4].r1 == RAX && ops[i+4].r2 == RCX) {
                    ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                    ops[i+4].r2 = p1;
                    continue;
                }
                if (i + 5 < c_e && !is_tgt_c(i+5) &&
                    ((op4 == IR_SUB_RR64 && ops[i+5].op == IR_MOV_RR64) ||
                     (op4 == IR_SUB_RR32 && ops[i+5].op == IR_MOV_RR32)) &&
                    ops[i+4].r1 == RCX && ops[i+4].r2 == RAX &&
                    ops[i+5].r1 == RAX && ops[i+5].r2 == RCX) {
                    ops[i+1].op = IR_NOP; ops[i+2].op = IR_NOP; ops[i+5].op = IR_NOP;
                    ops[i+4].r1 = RAX; ops[i+4].r2 = p2;
                    continue;
                }
            }

            // 3E: Direct in-place promoted-register update
            if (op == IR_MOV_RR64 && ops[i].r1 == RAX && is_prom_reg(ops[i].r2) &&
                i + 2 < c_e && !is_tgt_c(i+1) && !is_tgt_c(i+2) &&
                (ops[i+1].op == IR_ADD_RI64 || ops[i+1].op == IR_SUB_RI64) && ops[i+1].r1 == RAX &&
                ops[i+2].op == IR_MOV_RR64 && ops[i+2].r1 == ops[i].r2 && ops[i+2].r2 == RAX) {
                uint8_t p = ops[i].r2;
                uint8_t aop = ops[i+1].op;
                uint64_t imm = ops[i+1].imm;
                ops[i]   = {aop, p, 0, ops[i].flags, 0, imm};
                ops[i+1] = {IR_MOV_RR64, RAX, p, 0, 0, 0};
                ops[i+2].op = IR_NOP;
                continue;
            }
        }
    }
    __syncwarp();
    if (d_opt_tr && lane == 0) {
        uint64_t t_end = clock64();
        uint32_t kclk = (uint32_t)((t_end - t_all) >> 10);
        if (kclk > atomicMax(&d_opt_tr->max_kclk, kclk)) {
            d_opt_tr->tu_id = d_jobs[jid].tu_id; d_opt_tr->sym_id = d_jobs[jid].sym_id; d_opt_tr->ir_len = n;
            d_opt_tr->s0_kclk = (uint32_t)((t_s1 - t_s0) >> 10);
            d_opt_tr->s1_kclk = (uint32_t)((t_s2cand - t_s1) >> 10);
            d_opt_tr->s2_setjmp_kclk = 0u;
            d_opt_tr->s2_cand_kclk = (uint32_t)((t_s2lea - t_s2cand) >> 10);
            d_opt_tr->s2_lea_kclk = (uint32_t)((t_s2rew - t_s2lea) >> 10);
            d_opt_tr->s2_rew_kclk = (uint32_t)((t_s3 - t_s2rew) >> 10);
            d_opt_tr->s3_kclk = (uint32_t)((t_end - t_s3) >> 10);
            d_opt_tr->nc = ws.n_leas;
        }
    }
}

// ============================================================
// Kernel D3: 32-Lane Warp-Cooperative x86-64 Machine Code Lowering!
// ============================================================
__device__ __forceinline__ void emit_one_ir_op(const IrOp& o, const IrFuncMeta& fm, X64Asm& a) {
    switch (o.op) {
            case IR_NOP:
            case IR_ASM_BARRIER:
            case IR_ASM_SYM:
            case IR_ASM_EDGE:
            case IR_NORETURN:
            case IR_FRESH:
            case IR_INLINE_ASM:
            case IR_CLABEL: break;
            case IR_RAW_BYTES:
            case IR_CODE_BYTES:
                for (uint8_t k = 0; k < o.r1; k++) a.emit8((uint8_t)(o.imm >> (k * 8)));
                break;
            case IR_UD2: a.ud2(); break;
            case IR_RET: a.ret(); break;
            case IR_LEAVE:
                // Restore callee-saved registers before `leave; ret`!
                for (uint32_t r = 0; r < NUM_CALLEE_SAVED; r++) if (fm.used_callee_mask >> r & 1u) a.mov_rm64(callee_saved(r), RBP, fm.callee_slot[r]);
                a.leave();
                break;
            case IR_PROLOGUE_SUB_RSP:
                if (o.imm != 0) {
                    a.rex(true, 0, 0, RSP); a.emit8(0x81); a.modrm(3, 5, RSP); a.emit32((uint32_t)o.imm);
                }
                // Save callee-saved registers right after allocating stack frame!
                for (uint32_t r = 0; r < NUM_CALLEE_SAVED; r++) if (fm.used_callee_mask >> r & 1u) a.mov_mr64(RBP, fm.callee_slot[r], callee_saved(r));
                break;
            case IR_PUSH: a.push(o.r1); break;
            case IR_POP:  a.pop(o.r1); break;
            case IR_MOV_RR64: a.mov_rr64(o.r1, o.r2); break;
            case IR_MOV_RR32: a.mov_rr32(o.r1, o.r2); break;
            case IR_MOV_RI64: a.mov_ri64(o.r1, o.imm); break;
            case IR_MOV_RI32: a.mov_ri32(o.r1, (uint32_t)o.imm); break;
            case IR_MOV_RM64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_rm64(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOV_RM32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_rm32(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVSXD_RM:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsxd_rm(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVSX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsx_rm8(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVZX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movzx_rm8(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVSX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsx_rm16(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOVZX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movzx_rm16(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
            case IR_MOV_MR64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr64(o.r1, (int32_t)(int64_t)o.imm, o.r2); break; }
            case IR_MOV_MR32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr32(o.r1, (int32_t)(int64_t)o.imm, o.r2); break; }
            case IR_MOV_MR16:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr16(o.r1, (int32_t)(int64_t)o.imm, o.r2); break; }
            case IR_MOV_MR8:    { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr8(o.r1,  (int32_t)(int64_t)o.imm, o.r2); break; }
            case IR_MOVSX_RR8:  a.movsx_rr8(o.r1, o.r2); break;
            case IR_MOVZX_RR8:  a.movzx_rr8(o.r1, o.r2); break;
            case IR_MOVSX_RR16: a.movsx_rr16(o.r1, o.r2); break;
            case IR_MOVZX_RR16: a.movzx_rr16(o.r1, o.r2); break;
            case IR_MOVSXD_RR:  a.movsxd_rr(o.r1, o.r2); break;
            case IR_LEA:        a.lea(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
            case IR_LEA_RIP_RELOC: a.lea_rip_reloc(o.r1, (uint32_t)o.imm, (int32_t)o.aux, o.r2); break;
            case IR_MOV_RIP_GOT:   a.mov_rip_got(o.r1, (uint32_t)o.imm); break;
            case IR_MOV_SYM_32S:   a.mov_sym_32s(o.r1, (uint32_t)o.imm); break;
            case IR_TLS_ADDR:      a.tls_addr(o.r1, (uint32_t)o.imm); break;
            case IR_ADD_RR64: a.add_rr64(o.r1, o.r2); break;
            case IR_SUB_RR64: a.sub_rr64(o.r1, o.r2); break;
            case IR_AND_RR64: a.and_rr64(o.r1, o.r2); break;
            case IR_OR_RR64:  a.or_rr64(o.r1, o.r2); break;
            case IR_XOR_RR64: a.xor_rr64(o.r1, o.r2); break;
            case IR_CMP_RR64: a.cmp_rr64(o.r1, o.r2); break;
            case IR_TEST_RR64: a.test_rr64(o.r1, o.r2); break;
            case IR_ADD_RR32: a.add_rr32(o.r1, o.r2); break;
            case IR_SUB_RR32: a.sub_rr32(o.r1, o.r2); break;
            case IR_AND_RR32: a.and_rr32(o.r1, o.r2); break;
            case IR_OR_RR32:  a.or_rr32(o.r1, o.r2); break;
            case IR_XOR_RR32: a.xor_rr32(o.r1, o.r2); break;
            case IR_CMP_RR32: a.cmp_rr32(o.r1, o.r2); break;
            case IR_TEST_RR32: a.test_rr32(o.r1, o.r2); break;
            case IR_ADD_RI64: a.add_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_OR_RI64:  a.or_ri64(o.r1,  (int32_t)(int64_t)o.imm); break;
            case IR_AND_RI64: a.and_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_SUB_RI64: a.sub_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_XOR_RI64: a.xor_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_CMP_RI64: a.cmp_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_ADD_RI32: a.add_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_OR_RI32:  a.or_ri32(o.r1,  (int32_t)(int64_t)o.imm); break;
            case IR_AND_RI32: a.and_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_SUB_RI32: a.sub_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_XOR_RI32: a.xor_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_CMP_RI32: a.cmp_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
            case IR_IMUL_RR64: a.imul_rr64(o.r1, o.r2); break;
            case IR_IMUL_RR32: a.imul_rr32(o.r1, o.r2); break;
            case IR_IMUL_RRI64: a.imul_rri64(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
            case IR_CQO: a.cqo(); break;
            case IR_CDQ: a.cdq(); break;
            case IR_IDIV64: a.idiv64(o.r1); break;
            case IR_DIV64:  a.div64(o.r1); break;
            case IR_MUL64:  a.mul64(o.r1); break;
            case IR_IDIV32: a.idiv32(o.r1); break;
            case IR_DIV32:  a.div32(o.r1); break;
            case IR_NEG64:  a.neg64(o.r1); break;
            case IR_NOT64:  a.not64(o.r1); break;
            case IR_NEG32:  a.neg32(o.r1); break;
            case IR_NOT32:  a.not32(o.r1); break;
            case IR_SHL_CL64: a.shl_cl64(o.r1); break;
            case IR_SHR_CL64: a.shr_cl64(o.r1); break;
            case IR_SAR_CL64: a.sar_cl64(o.r1); break;
            case IR_SHL_CL32: a.shl_cl32(o.r1); break;
            case IR_SHR_CL32: a.shr_cl32(o.r1); break;
            case IR_SAR_CL32: a.sar_cl32(o.r1); break;
            case IR_SHL_I64:  a.shl_i64(o.r1, o.r2); break;
            case IR_SHR_I64:  a.shr_i64(o.r1, o.r2); break;
            case IR_SAR_I64:  a.sar_i64(o.r1, o.r2); break;
            case IR_SETCC:    a.setcc(o.r1, o.r2); break;
            case IR_JMP:      a.jmp_rel32(0); break;
            case IR_JCC:      a.jcc_rel32(o.r1, 0); break;
            case IR_CALL_SYM: a.call_sym((uint32_t)o.imm); break;
            case IR_CALL_R64: a.call_r64(o.r1); break;
            case IR_REP_MOVSB: a.rep_movsb(); break;
            case IR_REP_STOSB: a.rep_stosb(); break;
            case IR_BSWAP32:  a.bswap32(o.r1); break;
            case IR_BSWAP64:  a.bswap64(o.r1); break;
            case IR_BSR32:    a.bsr32(o.r1, o.r2); break;
            case IR_BSR64:    a.bsr64(o.r1, o.r2); break;
            case IR_BSF32:    a.bsf32(o.r1, o.r2); break;
            case IR_BSF64:    a.bsf64(o.r1, o.r2); break;
            case IR_POPCNT32: a.popcnt32(o.r1, o.r2); break;
            case IR_POPCNT64: a.popcnt64(o.r1, o.r2); break;
            case IR_MOVSD_RR: a.movsd_rr(o.r1, o.r2); break;
            case IR_MOVSS_RR: a.movss_rr(o.r1, o.r2); break;
            case IR_MOVSD_XM: a.movsd_xm(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
            case IR_MOVSD_MX: a.movsd_mx(o.r1, (int32_t)(int64_t)o.imm, o.r2); break;
            case IR_MOVSS_XM: a.movss_xm(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
            case IR_MOVSS_MX: a.movss_mx(o.r1, (int32_t)(int64_t)o.imm, o.r2); break;
            case IR_MOVQ_XR:  a.movq_xr(o.r1, o.r2); break;
            case IR_MOVQ_RX:  a.movq_rx(o.r1, o.r2); break;
            case IR_MOVD_XR:  a.movd_xr(o.r1, o.r2); break;
            case IR_MOVD_RX:  a.movd_rx(o.r1, o.r2); break;
            case IR_ADDSD:    a.addsd(o.r1, o.r2); break;
            case IR_SUBSD:    a.subsd(o.r1, o.r2); break;
            case IR_MULSD:    a.mulsd(o.r1, o.r2); break;
            case IR_DIVSD:    a.divsd(o.r1, o.r2); break;
            case IR_ADDSS:    a.addss(o.r1, o.r2); break;
            case IR_SUBSS:    a.subss(o.r1, o.r2); break;
            case IR_MULSS:    a.mulss(o.r1, o.r2); break;
            case IR_DIVSS:    a.divss(o.r1, o.r2); break;
            case IR_UCOMISD:  a.ucomisd(o.r1, o.r2); break;
            case IR_UCOMISS:  a.ucomiss(o.r1, o.r2); break;
            case IR_PXOR_XX:  a.pxor_xx(o.r1, o.r2); break;
            case IR_CVTSS2SD: a.cvtss2sd(o.r1, o.r2); break;
            case IR_CVTSD2SS: a.cvtsd2ss(o.r1, o.r2); break;
            case IR_CVTSI2SD64: a.cvtsi2sd64(o.r1, o.r2); break;
            case IR_CVTSI2SS64: a.cvtsi2ss64(o.r1, o.r2); break;
            case IR_CVTTSD2SI64: a.cvttsd2si64(o.r1, o.r2); break;
            case IR_CVTTSS2SI64: a.cvttss2si64(o.r1, o.r2); break;
    }
}

__device__ inline void lower_x86_warp(
    uint32_t jid,
    uint32_t lane,
    FuncJob* __restrict__ d_jobs,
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
    FuncJob& fj = d_jobs[jid];
    if (fj.func_flags & 512u) return; // FJ_ICF_DUP: receives code/reloc from canonical in k_icf_scatter_code!
    if (((fj.func_flags & 16u) && !(fj.func_flags & 1024u)) || (fj.func_flags & 64u)) {
        if (lane == 0u) { fj.code_len = 0; fj.reloc_count = 0; }
        // Avoid an EXEC restoration miscompile in clang-22 for gfx1103.
        __syncwarp();
        return;
    }
    const IrFuncMeta fm = d_meta[jid];
    uint32_t n = fm.ir_len;
    const IrOp* ops = d_ir_arena + fm.ir_off;
    uint32_t* ir_pos = d_ir_to_byte + fm.ir_off;

    // Unified 32-lane Warp-Cooperative Lowering (for n < 128 only lane 0 does work; eliminates 3rd switch copy!)
    uint32_t c_s = 0u, c_e = 0u;
    if (n < 128u) {
        if (lane == 0u) { c_s = 0u; c_e = n; }
    } else {
        uint32_t chunk = (n + 31u) >> 5;
        c_s = lane * chunk;
        c_e = (c_s + chunk < n) ? (c_s + chunk) : n;
    }

    // Pass 1A: Zero-write exact sizing per chunk
    X64Asm sizer{nullptr, 0, 0, nullptr, 0, 0, false};
    for (uint32_t i = c_s; i < c_e; i++) emit_one_ir_op(ops[i], fm, sizer);
    uint32_t my_cb = sizer.pos;
    uint32_t my_rc = sizer.num_relocs;

    // Warp prefix sum for exact per-lane byte & reloc offsets
    uint32_t inc_cb = my_cb, inc_rc = my_rc;
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t ncb = __shfl_up_sync(0xFFFFFFFFu, inc_cb, off);
        uint32_t nrc = __shfl_up_sync(0xFFFFFFFFu, inc_rc, off);
        if (lane >= (uint32_t)off) { inc_cb += ncb; inc_rc += nrc; }
    }
    uint32_t my_code_off = inc_cb - my_cb;
    uint32_t my_rel_off  = inc_rc - my_rc;
    uint32_t tot_code    = __shfl_sync(0xFFFFFFFFu, inc_cb, 31);
    uint32_t tot_rel     = __shfl_sync(0xFFFFFFFFu, inc_rc, 31);

    uint32_t code_off = 0u, rel_off = 0u;
    if (lane == 0u) {
        code_off = atomicAdd(d_code_bump, (tot_code + 15u) & ~15u);
        rel_off  = atomicAdd(d_reloc_bump, tot_rel);
    }
    code_off = __shfl_sync(0xFFFFFFFFu, code_off, 0);
    rel_off  = __shfl_sync(0xFFFFFFFFu, rel_off, 0);
    if (code_off + tot_code > code_arena_cap || rel_off + tot_rel > reloc_arena_cap) {
        if (lane == 0u) fj.error_code = -99;
        return;
    }

    // Pass 1B: Parallel emit into exact disjoint slices!
    X64Asm a{d_code_arena + code_off, my_code_off, tot_code, d_reloc_arena + rel_off, my_rel_off, tot_rel, false};
    for (uint32_t i = c_s; i < c_e; i++) {
        ir_pos[i] = a.pos;
        emit_one_ir_op(ops[i], fm, a);
    }
    __syncwarp();

    // Pass 2: Parallel JMP / JCC patching!
    X64Asm pa{d_code_arena + code_off, tot_code, tot_code, nullptr, 0, 0, false};
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t tgt_ir = (uint32_t)ops[i].imm;
            uint32_t tgt_byte = (tgt_ir < n) ? ir_pos[tgt_ir] : tot_code;
            uint32_t disp_at = ir_pos[i] + ((op == IR_JMP) ? 1u : 2u);
            pa.patch_branch(disp_at, tgt_byte);
        }
    }
    __syncwarp();

    if (lane == 0u) {
        fj.code_off    = code_off;
        fj.code_len    = tot_code;
        fj.reloc_off   = rel_off;
        fj.reloc_count = tot_rel;
    }
}

