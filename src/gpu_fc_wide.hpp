// Part of FuncCompilerT (gpu_func_codegen.hpp includes this inside the class): machine code for
// values that don't fit a register, and the System V calling convention. The value of a long
// double, a 128-bit integer, a struct or a vector is its address in RAX. A computed one lives in a
// stack slot of its own, so no x87 or vector register is live between two operations.

    __device__ __forceinline__ void set_err(int32_t code) { if (err_code == 0) { err_code = code; err_pos = cur.pos; } }
    __device__ __forceinline__ const TypeRec& ty(uint32_t tid) const { return env->types[tid]; }

    // Whether an aggregate of one type can be copied to the other. Variants of a struct share its members.
    __device__ __noinline__ bool same_record(uint32_t from, uint32_t to) const {
        const TypeRec& f = ty(from);
        const TypeRec& t = ty(to);
        if (from == to) return true;
        if (!ty_is_record(f) || !ty_is_record(t)) return ty_is_agg(f) && !ty_is_record(f) && !ty_is_record(t);
        return f.kind == t.kind && f.size == t.size && f.members_start == t.members_start && f.members_count == t.members_count;
    }
    // An assignment, argument or return converts to this type; structs and arrays are only copied.
    __device__ __forceinline__ bool converts_to(uint32_t tid) const {
        const TypeRec& t = ty(tid);
        return !ty_is_record(t) && t.kind != TY_ARRAY;
    }

    __device__ __forceinline__ bool is_integer(uint32_t tid) const { return ty_is_int(ty(tid)) || ty_is_int128(ty(tid)); }

    // ---- Instructions without an IR opcode of their own ----
    __device__ __noinline__ void emit_code(const uint8_t* b, uint32_t n) {
        for (uint32_t p = 0; p < n; p += 8u) {
            const uint32_t len = (n - p < 8u) ? n - p : 8u;
            uint64_t v = 0;
            for (uint32_t k = 0; k < len; k++) v |= (uint64_t)b[p + k] << (k * 8u);
            a.code_bytes((uint8_t)len, v);
        }
    }
    __device__ __forceinline__ void emit_insn(uint8_t n, uint64_t le_bytes) { a.code_bytes(n, le_bytes); }

    // [prefix] [REX] [0F [38|3A]] opcode modrm, where opcode is 0xNN, 0x0FNN, 0x0F38NN or 0x0F3ANN.
    __device__ uint32_t encode_op(uint8_t* b, uint8_t pfx, bool w, uint32_t op, uint8_t reg, uint8_t rm, bool byte_regs) const {
        uint32_t n = 0;
        if (pfx) b[n++] = pfx;
        const uint8_t rex = 0x40 | (w ? 8 : 0) | ((reg >> 3) << 2) | (rm >> 3);
        if (rex != 0x40 || byte_regs) b[n++] = rex;
        if (op > 0xFFFFu) b[n++] = (uint8_t)(op >> 16);
        if (op > 0xFFu) b[n++] = (uint8_t)(op >> 8);
        b[n++] = (uint8_t)op;
        return n;
    }
    __device__ __noinline__ void emit_op_rr(uint8_t pfx, bool w, uint32_t op, uint8_t reg, uint8_t rm, int imm8 = -1) {
        uint8_t b[12];
        uint32_t n = encode_op(b, pfx, w, op, reg, rm, false);
        b[n++] = (uint8_t)(0xC0 | ((reg & 7) << 3) | (rm & 7));
        if (imm8 >= 0) b[n++] = (uint8_t)imm8;
        emit_code(b, n);
    }
    // The memory operand is [base + disp]. A stack slot needs an emit of IR_LEA first (see IR_CODE_BYTES),
    // so base is never RBP here.
    __device__ __noinline__ void emit_op_rm(uint8_t pfx, bool w, uint32_t op, uint8_t reg, uint8_t base, int32_t disp = 0,
                                            bool byte_reg = false, bool lock = false) {
        uint8_t b[16];
        uint32_t n = 0;
        if (lock) b[n++] = 0xF0;
        n += encode_op(b + n, pfx, w, op, reg, base, byte_reg && reg >= 4);
        const bool d32 = disp < -128 || disp > 127, d8 = !d32 && (disp != 0 || (base & 7) == 5);
        b[n++] = (uint8_t)((d32 ? 0x80 : d8 ? 0x40 : 0) | ((reg & 7) << 3) | (base & 7));
        if ((base & 7) == 4) b[n++] = 0x24;
        if (d8) b[n++] = (uint8_t)disp;
        if (d32) for (int k = 0; k < 4; k++) b[n++] = (uint8_t)((uint32_t)disp >> (k * 8));
        emit_code(b, n);
    }

    __device__ __forceinline__ void x87_load80(uint8_t base, int32_t disp = 0)  { emit_op_rm(0, false, 0xDB, 5, base, disp); }
    __device__ __forceinline__ void x87_store80(uint8_t base, int32_t disp = 0) { emit_op_rm(0, false, 0xDB, 7, base, disp); } // pops
    __device__ __forceinline__ void x87_drop() { emit_insn(2, 0xD8DD); } // fstp %st(0)

    // Address of a new 16-byte slot into `reg`.
    __device__ __forceinline__ int32_t wide_slot(uint8_t reg) {
        const int32_t s = alloc_stack(16, 16);
        a.lea(reg, RBP, s, 16);
        return s;
    }
    // Pops st(0) into a new slot and leaves its address in RAX. The 6 bytes of padding are zeroed.
    __device__ void x87_result() {
        const int32_t s = alloc_stack(16, 16);
        a.xor_rr32(RAX, RAX);
        a.mov_mr64(RBP, s + 8, RAX);
        a.lea(RAX, RBP, s, 16);
        x87_store80(RAX);
    }
    __device__ void int128_result(uint8_t lo, uint8_t hi) {
        const int32_t s = alloc_stack(16, 16);
        a.mov_mr64(RBP, s, lo);
        a.mov_mr64(RBP, s + 8, hi);
        a.lea(RAX, RBP, s, 16);
    }
    __device__ void emit_f80_imm(F80 v) {
        const int32_t s = alloc_stack(16, 16);
        a.mov_ri64(RAX, v.man);
        a.mov_mr64(RBP, s, RAX);
        a.mov_ri64(RAX, v.se);
        a.mov_mr64(RBP, s + 8, RAX);
        a.lea(RAX, RBP, s, 16);
    }

    // RSP can be anywhere while an expression is evaluated, so calls align it and keep the old value.
    __device__ void begin_aligned_call(uint32_t arg_bytes = 0, uint32_t align = 16) {
        a.mov_rr64(R11, RSP);
        a.sub_ri64(RSP, 16);
        a.and_ri64(RSP, -(int32_t)align);
        a.mov_mr64(RSP, 0, R11);
        if (arg_bytes > 0) a.sub_ri64(RSP, (int32_t)arg_bytes);
    }
    __device__ void end_aligned_call(uint32_t arg_bytes = 0) {
        if (arg_bytes > 0) a.add_ri64(RSP, (int32_t)arg_bytes);
        a.mov_rm64(RSP, RSP, 0);
    }
    // Calls a function of libgcc whose arguments are in place.
    __device__ void emit_libcall(const char* name) {
        const int32_t sid = find_or_add_extern_func(name, dev_strlen(name), TID_VOID);
        if (sid < 0) return;
        begin_aligned_call();
        a.call_sym((uint32_t)sid);
        end_aligned_call();
    }

    // ---- Conversions from or to a wide type ----
    __device__ __noinline__ void emit_wide_cast(uint32_t from_tid, uint32_t to_tid) {
        const TypeRec& f = ty(from_tid);
        const TypeRec& t = ty(to_tid);
        if (f.kind == t.kind || (ty_is_int128(f) && ty_is_int128(t))) return;
        const bool f_fp = ty_is_float(f), t_fp = ty_is_float(t);
        if (!ty_is_arith(f) && f.kind != TY_PTR) { set_err(ERR_OPERANDS); return; }
        if (f.kind == TY_F128 || t.kind == TY_F128) { emit_f128_cast(from_tid, to_tid); return; }
        if (t.kind == TY_F80) {
            if (f_fp) {
                const int32_t s = alloc_stack(8, 8);
                if (f.kind == TY_F32) a.movss_mx(RBP, s, XMM0); else a.movsd_mx(RBP, s, XMM0);
                a.lea(RAX, RBP, s, 8);
                emit_op_rm(0, false, f.kind == TY_F32 ? 0xD9 : 0xDD, 0, RAX); // fld
            } else if (ty_is_int128(f)) {
                a.mov_rm64(RDI, RAX, 0);
                a.mov_rm64(RSI, RAX, 8);
                emit_libcall(f.kind == TY_U128 ? "__floatuntixf" : "__floattixf");
            } else {
                const int32_t s = alloc_stack(8, 8);
                a.mov_mr64(RBP, s, RAX);
                a.lea(RCX, RBP, s, 8);
                emit_op_rm(0, false, 0xDF, 5, RCX); // fildll
                if (f.size == 8 && f.is_unsigned) {
                    a.test_rr64(RAX, RAX);
                    const uint32_t j = a.jcc_rel32(CC_NS);
                    a.mov_ri32(RAX, 0x5F800000u); // 2^64
                    a.mov_mr64(RBP, s, RAX);
                    emit_op_rm(0, false, 0xD8, 0, RCX); // fadds
                    a.patch_branch(j, a.pos);
                }
            }
            x87_result();
            return;
        }
        if (f.kind == TY_F80) {
            if (t.kind == TY_BOOL) {
                x87_load80(RAX);
                emit_insn(6, 0xD8DDE9DFEED9ULL); // fldz; fucomip %st(1), %st; fstp %st(0)
                a.setcc(CC_NE, RAX);
                a.setcc(CC_P, RCX);
                a.or_rr64(RAX, RCX);
                return;
            }
            if (t_fp) {
                x87_load80(RAX);
                const int32_t s = alloc_stack(8, 8);
                a.lea(RAX, RBP, s, 8);
                emit_op_rm(0, false, t.kind == TY_F32 ? 0xD9 : 0xDD, 3, RAX); // fstp
                if (t.kind == TY_F32) a.movss_xm(XMM0, RBP, s); else a.movsd_xm(XMM0, RBP, s);
                return;
            }
            if (ty_is_int128(t)) {
                const int32_t sid = find_or_add_extern_func(t.kind == TY_U128 ? "__fixunsxfti" : "__fixxfti", t.kind == TY_U128 ? 12u : 9u, TID_VOID);
                if (sid < 0) return;
                a.mov_rm64(RCX, RAX, 0);
                a.mov_rm64(RDX, RAX, 8);
                begin_aligned_call(16);
                a.mov_mr64(RSP, 0, RCX);
                a.mov_mr64(RSP, 8, RDX);
                a.call_sym((uint32_t)sid);
                end_aligned_call(16);
                int128_result(RAX, RDX);
                return;
            }
            if (!ty_is_int(t) && t.kind != TY_PTR) { set_err(ERR_OPERANDS); return; }
            const bool u64 = t.size == 8 && t.is_unsigned;
            x87_load80(RAX);
            const int32_t s = alloc_stack(16, 16);
            a.lea(RCX, RBP, s, 16);
            if (u64) {
                // From 2^63 on, convert x - 2^63 and flip the top bit afterwards.
                a.mov_ri32(RAX, 0x5F000000u);
                a.mov_mr64(RBP, s, RAX);
                a.xor_rr32(R8, R8);
                emit_op_rm(0, false, 0xD9, 0, RCX);  // flds 2^63
                emit_insn(2, 0xE9DB);                // fucomi %st(1), %st
                const uint32_t j = a.jcc_rel32(CC_A); // 2^63 > x, or unordered
                emit_insn(2, 0xE9DC);                // st(1) = st(1) - st(0)
                a.mov_ri64(R8, 1ULL << 63);
                a.patch_branch(j, a.pos);
                x87_drop();
            }
            // Rounding towards zero is a mode of the x87.
            emit_op_rm(0, false, 0xD9, 7, RCX, 8);   // fnstcw 8(%rcx)
            a.movzx_rm16(RAX, RCX, 8);
            a.or_ri32(RAX, 0xC00);
            a.mov_mr16(RCX, 10, RAX);
            emit_op_rm(0, false, 0xD9, 5, RCX, 10);  // fldcw 10(%rcx)
            emit_op_rm(0, false, 0xDF, 7, RCX);      // fistpll (%rcx)
            emit_op_rm(0, false, 0xD9, 5, RCX, 8);   // fldcw 8(%rcx)
            a.mov_rm64(RAX, RCX, 0);
            if (u64) a.xor_rr64(RAX, R8);
            emit_cast(TID_I64, to_tid);
            return;
        }
        if (ty_is_int128(t)) {
            if (f_fp) {
                const bool u = t.kind == TY_U128;
                emit_libcall(f.kind == TY_F32 ? (u ? "__fixunssfti" : "__fixsfti") : (u ? "__fixunsdfti" : "__fixdfti"));
            } else {
                // A register holds every integer extended to 64 bits.
                if (f.is_unsigned) a.xor_rr32(RDX, RDX); else a.cqo();
            }
            int128_result(RAX, RDX);
            return;
        }
        // From a 128-bit integer
        if (t.kind == TY_BOOL) {
            a.mov_rm64(RCX, RAX, 8);
            a.mov_rm64(RAX, RAX, 0);
            a.or_rr64(RAX, RCX);
            a.test_rr64(RAX, RAX);
            a.setcc(CC_NE, RAX);
        } else if (t_fp) {
            const bool u = f.kind == TY_U128;
            a.mov_rm64(RDI, RAX, 0);
            a.mov_rm64(RSI, RAX, 8);
            emit_libcall(t.kind == TY_F32 ? (u ? "__floatuntisf" : "__floattisf") : (u ? "__floatuntidf" : "__floattidf"));
        } else if (ty_is_int(t) || t.kind == TY_PTR) {
            a.mov_rm64(RAX, RAX, 0);
            emit_cast(TID_U64, to_tid);
        } else {
            set_err(ERR_OPERANDS);
        }
    }

    // ---- _Float128: every operation is a function of libgcc ----
    __device__ __forceinline__ void load_xmm(uint8_t x, uint8_t base)  { emit_op_rm(0, false, 0x0F10, x, base); } // movups
    __device__ __forceinline__ void store_xmm(uint8_t base, uint8_t x) { emit_op_rm(0, false, 0x0F11, x, base); }
    __device__ __forceinline__ void xmm_result() { wide_slot(RAX); store_xmm(RAX, XMM0); }

    __device__ __noinline__ void emit_f128_cast(uint32_t from_tid, uint32_t to_tid) {
        const TypeRec& f = ty(from_tid);
        const TypeRec& t = ty(to_tid);
        if (t.kind == TY_F128) {
            if (f.kind == TY_F32 || f.kind == TY_F64) {
                emit_libcall(f.kind == TY_F32 ? "__extendsftf2" : "__extenddftf2");
            } else if (f.kind == TY_F80) {
                a.mov_rm64(RCX, RAX, 0);
                a.mov_rm64(RDX, RAX, 8);
                const int32_t sid = find_or_add_extern_func("__extendxftf2", 13u, TID_VOID);
                if (sid < 0) return;
                begin_aligned_call(16);
                a.mov_mr64(RSP, 0, RCX);
                a.mov_mr64(RSP, 8, RDX);
                a.call_sym((uint32_t)sid);
                end_aligned_call(16);
            } else if (ty_is_int128(f)) {
                a.mov_rm64(RDI, RAX, 0);
                a.mov_rm64(RSI, RAX, 8);
                emit_libcall(f.kind == TY_U128 ? "__floatuntitf" : "__floattitf");
            } else {
                a.mov_rr64(RDI, RAX);
                emit_libcall(f.size == 8 && f.is_unsigned ? "__floatunditf" : "__floatditf");
            }
            xmm_result();
            return;
        }
        load_xmm(XMM0, RAX);
        if (t.kind == TY_F32) { emit_libcall("__trunctfsf2"); return; }
        if (t.kind == TY_F64) { emit_libcall("__trunctfdf2"); return; }
        if (t.kind == TY_F80) { emit_libcall("__trunctfxf2"); x87_result(); return; }
        if (ty_is_int128(t)) { emit_libcall(t.kind == TY_U128 ? "__fixunstfti" : "__fixtfti"); int128_result(RAX, RDX); return; }
        if (t.kind == TY_BOOL) {
            a.pxor_xx(XMM1, XMM1);
            emit_libcall("__netf2");
            a.test_rr32(RAX, RAX);
            a.setcc(CC_NE, RAX);
            return;
        }
        if (!ty_is_int(t)) { set_err(ERR_OPERANDS); return; }
        const bool u64 = t.size == 8 && t.is_unsigned;
        emit_libcall(u64 ? "__fixunstfdi" : "__fixtfdi");
        if (!u64) emit_cast(TID_I64, to_tid);
    }

    // Operands at R10 and R11
    __device__ __noinline__ uint32_t emit_f128_binop(uint8_t op) {
        load_xmm(XMM0, R10);
        load_xmm(XMM1, R11);
        const char* fn = nullptr;
        uint8_t cc = 0;
        switch (op) {
            case TK_PLUS:  fn = "__addtf3"; break;
            case TK_MINUS: fn = "__subtf3"; break;
            case TK_STAR:  fn = "__multf3"; break;
            case TK_SLASH: fn = "__divtf3"; break;
            case TK_EQ:    fn = "__eqtf2"; cc = CC_E; break;
            case TK_NE:    fn = "__netf2"; cc = CC_NE; break;
            case TK_LT:    fn = "__lttf2"; cc = CC_L; break;
            case TK_LE:    fn = "__letf2"; cc = CC_LE; break;
            case TK_GT:    fn = "__gttf2"; cc = CC_G; break;
            case TK_GE:    fn = "__getf2"; cc = CC_GE; break;
            default: set_err(ERR_OPERANDS); return TID_F128;
        }
        emit_libcall(fn);
        if (cc == 0) { xmm_result(); return TID_F128; }
        a.cmp_ri32(RAX, 0);
        a.setcc(cc, RAX);
        return TID_I32;
    }

    // Truth of the wide value at RAX, as 0 or 1.
    __device__ __forceinline__ void emit_wide_truth(uint32_t tid) { emit_wide_cast(tid, TID_BOOL); }

    // `-x` and `~x`
    __device__ __noinline__ ExprVal emit_wide_unary(uint8_t op, uint32_t tid) {
        if (ty(tid).kind == TY_F80) {
            if (op != TK_MINUS) { set_err(ERR_OPERANDS); return {tid, false, 0, 0}; }
            x87_load80(RAX);
            emit_insn(2, 0xE0D9); // fchs
            x87_result();
            return {tid, false, 0, 0};
        }
        a.mov_rm64(RDX, RAX, 8);
        a.mov_rm64(RAX, RAX, 0);
        if (ty(tid).kind == TY_F128) {
            if (op != TK_MINUS) set_err(ERR_OPERANDS);
            a.mov_ri64(RCX, 1ULL << 63);
            a.xor_rr64(RDX, RCX);
            int128_result(RAX, RDX);
            return {tid, false, 0, 0};
        }
        a.not64(RAX);
        a.not64(RDX);
        if (op == TK_MINUS) emit_insn(8, 0x00D2834801C08348ULL); // add $1, %rax; adc $0, %rdx
        int128_result(RAX, RDX);
        return {tid, false, 0, 0};
    }

    // Left operand in RCX or XMM1, right one in RAX or XMM0, as in emit_binary_op().
    __device__ __noinline__ uint32_t emit_wide_binop(uint8_t op, uint32_t ltid, uint32_t rtid) {
        const bool shift = op == TK_SHL || op == TK_SHR;
        if (!ty_is_arith(ty(ltid)) || !ty_is_arith(ty(rtid)) || (shift && (!is_integer(ltid) || !is_integer(rtid)))) {
            set_err(ERR_OPERANDS);
            return ltid;
        }
        if (shift && !ty_is_wide(ty(ltid))) { // only the count is wide
            a.mov_rm64(RAX, RAX, 0);
            return emit_binary_op(op, ltid, TID_I32);
        }
        const bool l_fp = ty_is_float(ty(ltid));
        const uint32_t ct = shift ? ltid : ty_usual_arith(*env, ltid, rtid);
        const int32_t ls = alloc_stack(8, 8), rs = alloc_stack(8, 8);
        if (l_fp) a.movsd_mx(RBP, ls, XMM1); else a.mov_mr64(RBP, ls, RCX);
        emit_cast(rtid, shift ? TID_I32 : ct);
        a.mov_mr64(RBP, rs, RAX);
        if (l_fp) a.movsd_xm(XMM0, RBP, ls); else a.mov_rm64(RAX, RBP, ls);
        emit_cast(ltid, ct);
        a.mov_rr64(R10, RAX);
        a.mov_rm64(R11, RBP, rs);
        // R10 = address of the left operand, R11 = address of the right one or the shift count
        const bool cmp = op >= TK_LT && op <= TK_NE;
        if (ty(ct).kind == TY_F80) {
            if (cmp) {
                // Compares so that "above" is the answer, which is false for NaNs.
                const bool swap = op == TK_LT || op == TK_LE;
                x87_load80(swap ? R10 : R11);
                x87_load80(swap ? R11 : R10);
                emit_insn(4, 0xD8DDE9DF); // fucomip %st(1), %st; fstp %st(0)
                if (op == TK_EQ)      { a.setcc(CC_E, RAX);  a.setcc(CC_NP, RCX); a.and_rr64(RAX, RCX); }
                else if (op == TK_NE) { a.setcc(CC_NE, RAX); a.setcc(CC_P, RCX);  a.or_rr64(RAX, RCX); }
                else a.setcc((op == TK_LT || op == TK_GT) ? CC_A : CC_AE, RAX);
                return TID_I32;
            }
            x87_load80(R10);
            x87_load80(R11);
            switch (op) {
                case TK_PLUS:  emit_insn(2, 0xC1DE); break; // faddp
                case TK_MINUS: emit_insn(2, 0xE9DE); break; // st(1) = st(1) - st(0), pop
                case TK_STAR:  emit_insn(2, 0xC9DE); break; // fmulp
                case TK_SLASH: emit_insn(2, 0xF9DE); break; // st(1) = st(1) / st(0), pop
                default: set_err(ERR_OPERANDS); break;
            }
            x87_result();
            return ct;
        }
        if (ty(ct).kind == TY_F128) return emit_f128_binop(op);
        const bool u = ty(ct).kind == TY_U128;
        if (cmp) {
            if (op == TK_EQ || op == TK_NE) {
                a.mov_rm64(RAX, R10, 0);
                a.mov_rm64(RCX, R11, 0);
                a.xor_rr64(RAX, RCX);
                a.mov_rm64(RDX, R10, 8);
                a.mov_rm64(RCX, R11, 8);
                a.xor_rr64(RDX, RCX);
                a.or_rr64(RAX, RDX);
                a.test_rr64(RAX, RAX);
                a.setcc(op == TK_EQ ? CC_E : CC_NE, RAX);
                return TID_I32;
            }
            const bool swap = op == TK_GT || op == TK_LE;
            const uint8_t x = swap ? R11 : R10, y = swap ? R10 : R11;
            a.mov_rm64(RAX, x, 0);
            a.mov_rm64(RDX, x, 8);
            emit_op_rm(0, true, 0x3B, RAX, y, 0); // cmp (y), %rax
            emit_op_rm(0, true, 0x1B, RDX, y, 8); // sbb 8(y), %rdx
            const bool less = op == TK_LT || op == TK_GT;
            a.setcc(less ? (u ? CC_B : CC_L) : (u ? CC_AE : CC_GE), RAX);
            return TID_I32;
        }
        if (op == TK_SLASH || op == TK_PERCENT) {
            a.mov_rm64(RDI, R10, 0);
            a.mov_rm64(RSI, R10, 8);
            a.mov_rm64(RDX, R11, 0);
            a.mov_rm64(RCX, R11, 8);
            emit_libcall(op == TK_SLASH ? (u ? "__udivti3" : "__divti3") : (u ? "__umodti3" : "__modti3"));
            int128_result(RAX, RDX);
            return ct;
        }
        if (shift) a.mov_rr64(RCX, R11);
        a.mov_rm64(RAX, R10, 0);
        a.mov_rm64(RDX, R10, 8);
        if (shift) {
            if (op == TK_SHL) emit_insn(7, 0xE0D348C2A50F48ULL);      // shld %cl, %rax, %rdx; shl %cl, %rax
            else emit_insn(7, u ? 0xEAD348D0AD0F48ULL : 0xFAD348D0AD0F48ULL); // shrd %cl, %rdx, %rax; shr or sar %cl, %rdx
            emit_insn(3, 0x40C1F6); // test $64, %cl
            const uint32_t j = a.jcc_rel32(CC_E);
            if (op == TK_SHL) { a.mov_rr64(RDX, RAX); a.xor_rr32(RAX, RAX); }
            else { a.mov_rr64(RAX, RDX); if (u) a.xor_rr32(RDX, RDX); else a.sar_i64(RDX, 63); }
            a.patch_branch(j, a.pos);
            int128_result(RAX, RDX);
            return ct;
        }
        switch (op) {
            case TK_PLUS:  emit_op_rm(0, true, 0x03, RAX, R11, 0); emit_op_rm(0, true, 0x13, RDX, R11, 8); break; // add, adc
            case TK_MINUS: emit_op_rm(0, true, 0x2B, RAX, R11, 0); emit_op_rm(0, true, 0x1B, RDX, R11, 8); break; // sub, sbb
            case TK_AMP:   emit_op_rm(0, true, 0x23, RAX, R11, 0); emit_op_rm(0, true, 0x23, RDX, R11, 8); break;
            case TK_PIPE:  emit_op_rm(0, true, 0x0B, RAX, R11, 0); emit_op_rm(0, true, 0x0B, RDX, R11, 8); break;
            case TK_CARET: emit_op_rm(0, true, 0x33, RAX, R11, 0); emit_op_rm(0, true, 0x33, RDX, R11, 8); break;
            case TK_STAR:
                a.mov_rm64(R8, R11, 0);
                a.mov_rm64(R9, R11, 8);
                a.imul_rr64(RDX, R8);  // high * low
                a.imul_rr64(R9, RAX);  // low * high
                a.mov_rr64(RCX, RDX);
                a.add_rr64(RCX, R9);
                a.mul64(R8);           // low * low
                a.add_rr64(RDX, RCX);
                break;
            default: set_err(ERR_OPERANDS); break;
        }
        int128_result(RAX, RDX);
        return ct;
    }

    // `++` and `--` on the wide lvalue whose address is in RAX. Leaves the address of the old or new value.
    __device__ __noinline__ ExprVal emit_wide_incdec(uint32_t tid, bool is_inc, bool post) {
        const int32_t addr = alloc_stack(8, 8), old = alloc_stack(16, 16);
        a.mov_mr64(RBP, addr, RAX);
        emit_store(tid, RBP, old);
        a.lea(RCX, RBP, old, 16);
        a.mov_ri32(RAX, 1);
        emit_cast(emit_wide_binop(is_inc ? TK_PLUS : TK_MINUS, tid, TID_I32), tid);
        a.mov_rm64(RCX, RBP, addr);
        emit_store(tid, RCX, 0);
        if (post) a.lea(RAX, RBP, old, 16);
        return {tid, false, 0, 0};
    }

    // ---- System V calling convention ----
    // Moves a value of class c between memory at base + disp and the registers that carry it.
    __device__ void emit_arg_regs(const SysvClass& c, bool load, uint8_t base, int32_t disp, int& gp, int& fp) {
        static constexpr uint8_t GP[6] = {RDI, RSI, RDX, RCX, R8, R9};
        emit_class_regs(c, load, base, disp, GP, gp, fp);
    }
    __device__ __noinline__ void emit_class_regs(const SysvClass& c, bool load, uint8_t base, int32_t disp, const uint8_t* gp_regs, int& gp, int& fp) {
        for (uint32_t k = 0; k < c.n_eightbytes; k++) {
            const uint8_t cl = k ? c.hi : c.lo;
            const int32_t d = disp + (int32_t)k * 8;
            if (cl == SYSV_INT) {
                const uint8_t r = gp_regs[gp++];
                if (load) a.mov_rm64(r, base, d); else a.mov_mr64(base, d, r);
            } else if (cl == SYSV_SSE) {
                const uint8_t x = (uint8_t)fp++;
                if (k == 0 && c.n_eightbytes == 2 && c.hi == SYSV_SSEUP) { // the whole register
                    a.lea(R11, base, d, 16);
                    emit_op_rm(0, false, load ? 0x0F10 : 0x0F11, x, R11); // movups
                    return;
                }
                if (load) a.movsd_xm(x, base, d); else a.movsd_mx(base, d, x);
            }
        }
    }
    // Stores what a call returned into the slot at rbp + slot.
    __device__ __noinline__ void emit_store_returned(uint32_t tid, int32_t slot) {
        const SysvClass c = classify_sysv_agg(*env, tid, true);
        if (c.lo == SYSV_X87) { a.lea(R11, RBP, slot, 16); x87_store80(R11); return; }
        static constexpr uint8_t GP[2] = {RAX, RDX};
        int gp = 0, fp = 0;
        // Slots are at least 8-byte aligned and rounded up to 8 bytes, so a short struct is safe to store whole.
        emit_class_regs(c, false, RBP, slot, GP, gp, fp);
    }
    // Loads the value at RAX into the registers that return it.
    __device__ __noinline__ void emit_load_returned(uint32_t tid) {
        a.mov_rr64(R10, RAX);
        if (sret_rbp_off != 0) {
            a.mov_rm64(RDI, RBP, sret_rbp_off);
            a.mov_rr64(RSI, RAX);
            a.mov_ri64(RCX, ty(tid).size);
            a.rep_movsb();
            a.mov_rm64(RAX, RBP, sret_rbp_off);
            return;
        }
        const SysvClass c = classify_sysv_agg(*env, tid, true);
        if (c.lo == SYSV_X87) { x87_load80(R10); return; }
        static constexpr uint8_t GP[2] = {RAX, RDX};
        int gp = 0, fp = 0;
        if (c.n_eightbytes == 1 && ty(tid).size < 8u) { // the object may end at the end of a page
            emit_load_partial(R10, 0, ty(tid).size);
            if (c.lo == SYSV_SSE) a.movq_xr(XMM0, RAX);
        } else if (c.n_eightbytes == 2 && ty(tid).size < 16u) {
            emit_load_partial(R10, 8, ty(tid).size - 8u);
            if (c.hi == SYSV_INT) { if (c.lo == SYSV_INT) a.mov_rr64(RDX, RAX); }
            else a.movq_xr(c.lo == SYSV_SSE ? XMM1 : XMM0, RAX);
            if (c.lo == SYSV_SSE) a.movsd_xm(XMM0, R10, 0);
            else a.mov_rm64(RAX, R10, 0);
        } else {
            emit_class_regs(c, true, R10, 0, GP, gp, fp);
        }
    }
    // The n < 8 bytes at base + disp into RAX. Clobbers RCX.
    __device__ void emit_load_partial(uint8_t base, int32_t disp, uint32_t n) {
        if (n == 1u) { a.movzx_rm8(RAX, base, disp); return; }
        if (n == 2u) { a.movzx_rm16(RAX, base, disp); return; }
        if (n == 4u) { a.mov_rm32(RAX, base, disp); return; }
        a.xor_rr32(RAX, RAX);
        for (uint32_t k = n; k > 0u; k--) {
            a.shl_i64(RAX, 8);
            a.movzx_rm8(RCX, base, disp + (int32_t)k - 1);
            a.or_rr64(RAX, RCX);
        }
    }

    // The 1 to 8 bytes at RAX into RAX.
    __device__ void emit_load_partial_or_whole(uint32_t n) {
        if (n == 8u) { a.mov_rm64(RAX, RAX, 0); return; }
        a.mov_rr64(R10, RAX);
        emit_load_partial(R10, 0, n);
    }

    __device__ __forceinline__ uint32_t stack_arg_align(const TypeRec& t) const { return t.align > 8u && ty_is_agg(t) ? t.align : 8u; }

    // Calls direct_sym, or the address on top of the stack. The cursor is at the `(`.
    // `()` and definitions in the old style say nothing about the arguments.
    __device__ __noinline__ void check_arg_count(const TypeRec& ft, uint32_t n) {
        if (ft.kind != TY_FUNC || ft.is_packed == FN_OLD_STYLE || (ft.members_count == 0u && ft.is_packed != FN_NO_PARAMS)) return;
        if (n < ft.members_count || (n > ft.members_count && !ft.is_variadic)) set_err(ERR_ARG_COUNT);
    }
    __device__ __noinline__ ExprVal emit_call(uint32_t fn_tid, int32_t direct_sym, int depth) {
        const TypeRec& ft = ty(fn_tid);
        const bool is_func = ft.kind == TY_FUNC;
        const uint32_t rtid = is_func ? ft.base : TID_I32;
        const uint32_t nparams = is_func ? ft.members_count : 0u;
        if (!is_func) set_err(ERR_OPERANDS);
        const TypeRec& rt = ty(rtid);
        const bool ret_agg = ty_is_agg(rt) && rt.size > 0;
        if (rt.kind == TY_COMPLEX && ty(rt.base).kind == TY_F80) set_err(ERR_COMPLEX); // comes back in %st(0) and %st(1)
        const bool ret_mem = ret_agg && classify_sysv_agg(*env, rtid, true).n_eightbytes == 0;
        const int32_t ret_slot = ret_agg ? alloc_stack((rt.size + 7u) & ~7u, rt.align) : 0;

        // Arguments are evaluated left to right into stack slots, so calls inside them can't collide.
        const uint32_t base = num_call_args;
        uint32_t nargs = 0;
        const int32_t f_before_args = frame_used;
        bool any_arg_expr_alloc = false;
        cur.match(TK_LPAREN);
        while (cur.pos < cur.end && cur.kind() != TK_RPAREN && cur.kind() != TK_EOF) {
            const uint32_t arg_before = cur.pos;
            const int32_t f_pre_arg = frame_used;
            const uint32_t to = nargs < nparams ? env->params[ft.members_start + nargs].type_id : TID_VOID;
            const ExprVal av = nargs < nparams && fork_value(to) ? ExprVal{to, false, 0, 0} : gen_call_arg(depth);
            if (frame_used != f_pre_arg) any_arg_expr_alloc = true;
            uint32_t atid = ty_decay(*env, av.type_id);
            if (nargs < nparams) {
                const uint32_t ptid = env->params[ft.members_start + nargs].type_id;
                if (converts_to(ptid)) { emit_cast(atid, ptid); atid = ptid; }
                else if (ty(ptid).kind != TY_UNION && !same_record(atid, ptid)) set_err(ERR_OPERANDS); // a transparent union takes its members
            } else if (ty(atid).kind == TY_F32) { // default argument promotions (C99 6.5.2.2p6)
                emit_cast(atid, TID_F64);
                atid = TID_F64;
            } else if (ty_is_int(ty(atid)) && ty(atid).size < 4) {
                const uint32_t p = ty_int_promote(*env, atid);
                emit_cast(atid, p);
                atid = p;
            }
            if (ty(atid).kind == TY_VOID) set_err(ERR_OPERANDS);
            if (room(base + nargs, FC_MAX_CALL_ARGS)) {
                CallArg& as = sc->call_args[base + nargs];
                const TypeRec& at = ty(atid);
                as.tid = atid;
                as.on_stack = false;
                if (ty_is_agg(at)) {
                    as.rbp_off = alloc_stack(at.size ? (at.size + 7u) & ~7u : 8u, 8);
                    emit_store(atid, RBP, as.rbp_off);
                    as.cls = classify_sysv_agg(*env, atid);
                    if (at.kind == TY_VECTOR && at.size > 16u) set_err(ERR_VECTOR);
                } else {
                    as.rbp_off = alloc_stack(8, 8);
                    as.cls = {(uint8_t)(ty_is_float(at) ? SYSV_SSE : SYSV_INT), SYSV_NO_CLASS, 1};
                    if (at.kind == TY_F32) a.movss_mx(RBP, as.rbp_off, XMM0);
                    else if (ty_is_float(at)) a.movsd_mx(RBP, as.rbp_off, XMM0);
                    else a.mov_mr64(RBP, as.rbp_off, RAX);
                }
                nargs++;
                num_call_args = base + nargs;
            }
            if (!cur.match(TK_COMMA) || cur.pos == arg_before) break;
        }
        need(TK_RPAREN);
        if (is_func) check_arg_count(ft, nargs);
        num_call_args = base;

        int32_t fn_ptr_slot = 0;
        if (direct_sym < 0) {
            fn_ptr_slot = alloc_stack(8, 8);
            a.pop(RAX);
            a.mov_mr64(RBP, fn_ptr_slot, RAX);
        }

        if (ty_is_ms_abi(ft)) {
            emit_ms_call(ft, base, nargs, direct_sym, fn_ptr_slot);
            if (!any_arg_expr_alloc && frame_used > f_before_args) frame_used = f_before_args;
            if (ret_agg) set_err(ERR_DECL_ATTR);
            emit_extend_returned(rtid);
            return {rtid, false, 0, 0};
        }

        int gp = ret_mem ? 1 : 0, fp = 0;
        uint32_t stack_bytes = 0, max_align = 16;
        for (uint32_t i = 0; i < nargs; i++) {
            CallArg& as = sc->call_args[base + i];
            const TypeRec& at = ty(as.tid);
            if (at.size == 0 && ty_is_agg(at)) continue;
            if (as.cls.n_eightbytes > 0 && gp + as.cls.gp_regs() <= 6 && fp + as.cls.fp_regs() <= 8) {
                gp += as.cls.gp_regs();
                fp += as.cls.fp_regs();
                continue;
            }
            const uint32_t al = stack_arg_align(at);
            if (al > max_align) max_align = al;
            as.on_stack = true;
            as.stack_off = (stack_bytes + al - 1u) & ~(al - 1u);
            stack_bytes = as.stack_off + (ty_is_agg(at) ? (at.size + 7u) & ~7u : 8u);
        }
        stack_bytes = (stack_bytes + max_align - 1u) & ~(max_align - 1u);
        begin_aligned_call(stack_bytes, max_align);
        for (uint32_t i = 0; i < nargs; i++) {
            const CallArg& as = sc->call_args[base + i];
            if (!as.on_stack) continue;
            const TypeRec& at = ty(as.tid);
            const uint32_t size = ty_is_agg(at) ? (at.size + 7u) & ~7u : 8u;
            if (size > 128u) {
                a.lea(RSI, RBP, as.rbp_off, size);
                a.lea(RDI, RSP, (int32_t)as.stack_off);
                a.mov_ri64(RCX, size);
                a.rep_movsb();
                continue;
            }
            for (uint32_t q = 0; q < size; q += 8u) {
                a.mov_rm64(RAX, RBP, as.rbp_off + (int32_t)q);
                a.mov_mr64(RSP, (int32_t)(as.stack_off + q), RAX);
            }
        }
        gp = fp = 0;
        if (ret_mem) { a.lea(RDI, RBP, ret_slot, rt.size); gp = 1; }
        for (uint32_t i = 0; i < nargs; i++) {
            const CallArg& as = sc->call_args[base + i];
            if (as.on_stack || (ty_is_agg(ty(as.tid)) && ty(as.tid).size == 0)) continue;
            if (ty(as.tid).kind == TY_F32) a.movss_xm((uint8_t)fp++, RBP, as.rbp_off);
            else emit_arg_regs(as.cls, true, RBP, as.rbp_off, gp, fp);
        }
        // A variadic function wants the number of XMM registers used in AL.
        const bool al = ft.is_variadic || nparams == 0;
        if (al) a.mov_ri32(RAX, (uint32_t)fp);
        if (direct_sym >= 0) {
            a.call_sym((uint32_t)direct_sym, (uint8_t)(1 + gp), al);
            if (optimizing() && (env->syms[direct_sym].marks & SM_NORETURN)) a.noreturn();
            end_aligned_call(stack_bytes);
        } else {
            a.mov_rm64(R10, RBP, fn_ptr_slot);
            a.call_r64(R10, (uint8_t)(1 + gp), al);
            end_aligned_call(stack_bytes);
        }
        if (!any_arg_expr_alloc && frame_used > f_before_args) frame_used = f_before_args;

        if (ret_agg) {
            if (!ret_mem) emit_store_returned(rtid, ret_slot);
            a.lea(RAX, RBP, ret_slot, rt.size);
        } else {
            emit_extend_returned(rtid);
        }
        return {rtid, false, 0, 0};
    }

    // __attribute__((ms_abi)), the calling convention of UEFI and Windows: argument n is in register n of the
    // first four or on the stack, behind 32 bytes that belong to the callee. A struct that doesn't fit a
    // register is passed as the address of a copy.
    __device__ __forceinline__ static bool ms_by_address(const TypeRec& t) {
        return ty_is_agg(t) && t.size != 1u && t.size != 2u && t.size != 4u && t.size != 8u;
    }
    __device__ __noinline__ void emit_ms_call(const TypeRec& ft, uint32_t base, uint32_t nargs, int32_t direct_sym, int32_t fn_ptr_slot) {
        static constexpr uint8_t GP[4] = {RCX, RDX, R8, R9};
        const uint32_t stack_bytes = (32u + (nargs > 4u ? 8u * (nargs - 4u) : 0u) + 15u) & ~15u;
        begin_aligned_call(stack_bytes, 16);
        for (uint32_t i = 0; i < nargs; i++) {
            const CallArg& as = sc->call_args[base + i];
            const TypeRec& at = ty(as.tid);
            if (at.kind == TY_F80 || at.kind == TY_F128 || at.kind == TY_VECTOR || (ty_is_wide(at) && !ty_is_agg(at)) || (ft.is_variadic && ty_is_float(at))) set_err(ERR_DECL_ATTR);
            const uint8_t to = i < 4u ? GP[i] : (uint8_t)RAX;
            if (ms_by_address(at)) a.lea(to, RBP, as.rbp_off, at.size ? at.size : 8u);
            else if (i < 4u && ty_is_float(at)) { a.movsd_xm((uint8_t)i, RBP, as.rbp_off); continue; }
            else a.mov_rm64(to, RBP, as.rbp_off);
            if (i >= 4u) a.mov_mr64(RSP, (int32_t)(32u + 8u * (i - 4u)), RAX);
        }
        if (direct_sym >= 0) a.call_sym((uint32_t)direct_sym);
        else { a.mov_rm64(R10, RBP, fn_ptr_slot); a.call_r64(R10); }
        end_aligned_call(stack_bytes);
    }
    // What an ms_abi function keeps for its caller, and other functions don't: RSI, RDI and XMM6 to XMM15.
    __device__ __noinline__ void ms_saved_registers(int32_t slot, bool restore) {
        if (restore) { a.mov_rm64(RSI, RBP, slot); a.mov_rm64(RDI, RBP, slot + 8); }
        else { a.mov_mr64(RBP, slot, RSI); a.mov_mr64(RBP, slot + 8, RDI); }
        if (env->compile_flags & CF_NO_SSE) return;
        a.lea(R11, RBP, slot + 16, 160u);
        for (int x = 6; x < 16; x++) emit_op_rm(0, false, restore ? 0x0F28 : 0x0F29, (uint8_t)x, R11, (x - 6) * 16); // movaps
    }
    __device__ __noinline__ void bind_ms_params(const TypeRec& ft) {
        static constexpr uint8_t GP[4] = {RCX, RDX, R8, R9};
        if (ft.is_variadic || (ty_is_agg(ty(ret_tid)) && ty(ret_tid).size > 0)) set_err(ERR_DECL_ATTR);
        for (uint32_t i = 0; i < ft.members_count && i < 4u; i++) {
            const TypeRec& pt = ty(env->params[ft.members_start + i].type_id);
            if (ty_is_float(pt)) a.movsd_mx(RBP, 16 + 8 * (int32_t)i, (uint8_t)i); else a.mov_mr64(RBP, 16 + 8 * (int32_t)i, GP[i]);
        }
        for (uint32_t i = 0; i < ft.members_count; i++) {
            const FuncParamRec& pr = env->params[ft.members_start + i];
            const TypeRec& pt = ty(pr.type_id);
            if (pt.kind == TY_F80 || pt.kind == TY_F128 || pt.kind == TY_VECTOR || (ty_is_wide(pt) && !ty_is_agg(pt))) set_err(ERR_DECL_ATTR);
            const uint32_t size = ty_is_agg(pt) ? (pt.size + 7u) & ~7u : 8u;
            const int32_t slot = alloc_stack(size ? size : 8u, pt.align ? pt.align : 8);
            if (ms_by_address(pt)) { a.mov_rm64(RAX, RBP, 16 + 8 * (int32_t)i); emit_store(pr.type_id, RBP, slot); }
            else if (pt.size == 4 && !ty_is_agg(pt)) { a.mov_rm32(RAX, RBP, 16 + 8 * (int32_t)i); a.mov_mr32(RBP, slot, RAX); }
            else { a.mov_rm64(RAX, RBP, 16 + 8 * (int32_t)i); a.mov_mr64(RBP, slot, RAX); }
            if (pr.name_len > 0) add_local(pr.name_hash, pr.name_off, pr.name_len, pr.type_id, slot, 0);
        }
    }

    // The callee leaves the upper bits of RAX undefined.
    __device__ void emit_extend_returned(uint32_t tid) {
        const TypeRec& t = ty(tid);
        if (t.kind == TY_BOOL) a.movzx_rr8(RAX, RAX);
        else if (ty_is_int(t)) emit_cast_slow(TID_I64, tid);
    }

    // Binds the named parameters to stack slots at the start of a function.
    __device__ __noinline__ void bind_params(const TypeRec& ft) {
        int gp = 0, fp = 0;
        uint32_t stack_off = 0; // of the next argument on the caller's stack, which starts at rbp + 16
        if (ty_is_agg(ty(ret_tid)) && ty(ret_tid).size > 0 && classify_sysv_agg(*env, ret_tid, true).n_eightbytes == 0) {
            sret_rbp_off = alloc_stack(8, 8);
            a.mov_mr64(RBP, sret_rbp_off, RDI);
            gp = 1;
        }
        for (uint32_t i = 0; i < ft.members_count; i++) {
            const FuncParamRec& pr = env->params[ft.members_start + i];
            const TypeRec& pt = ty(pr.type_id);
            const bool agg = ty_is_agg(pt);
            const uint32_t size = agg ? (pt.size + 7u) & ~7u : 8u;
            const int32_t slot = alloc_stack(size ? size : 8u, pt.align ? pt.align : 8);
            if (!agg || pt.size > 0) {
                const SysvClass c = agg ? classify_sysv_agg(*env, pr.type_id)
                                        : SysvClass{(uint8_t)(ty_is_float(pt) ? SYSV_SSE : SYSV_INT), SYSV_NO_CLASS, 1};
                if (pt.kind == TY_VECTOR && pt.size > 16u) set_err(ERR_VECTOR);
                if (c.n_eightbytes > 0 && gp + c.gp_regs() <= 6 && fp + c.fp_regs() <= 8) {
                    if (pt.kind == TY_F32) a.movss_mx(RBP, slot, (uint8_t)fp++);
                    else if (!agg && pt.size == 4) { static constexpr uint8_t GP[6] = {RDI, RSI, RDX, RCX, R8, R9}; a.mov_mr32(RBP, slot, GP[gp++]); }
                    else emit_arg_regs(c, false, RBP, slot, gp, fp);
                } else {
                    const uint32_t al = stack_arg_align(pt);
                    stack_off = (stack_off + al - 1u) & ~(al - 1u);
                    for (uint32_t q = 0; q < size; q += 8u) {
                        a.mov_rm64(R10, RBP, (int32_t)(16u + stack_off + q));
                        if (!agg && pt.size == 4 && !ty_is_float(pt)) a.mov_mr32(RBP, slot, R10);
                        else a.mov_mr64(RBP, slot + (int32_t)q, R10);
                    }
                    stack_off += size;
                }
            }
            if (pr.name_len > 0) add_local(pr.name_hash, pr.name_off, pr.name_len, pr.type_id, slot, 0);
        }
        va_gp_start = (uint32_t)(gp * 8);
        va_fp_start = (uint32_t)(48 + fp * 16);
        va_overflow_off = (int32_t)(16u + stack_off);
    }

    // Keeps the argument registers of a variadic function for va_arg.
    __device__ void save_arg_registers() {
        rsa_rbp_off = alloc_stack(176, 16);
        static constexpr uint8_t GP[6] = {RDI, RSI, RDX, RCX, R8, R9};
        for (int k = 0; k < 6; k++) a.mov_mr64(RBP, rsa_rbp_off + k * 8, GP[k]);
        if (env->compile_flags & CF_NO_SSE) return;
        a.lea(R11, RBP, rsa_rbp_off, 176u);
        for (int x = 0; x < 8; x++) emit_op_rm(0, false, 0x0F29, (uint8_t)x, R11, 48 + x * 16); // movaps
    }

    // `__builtin_va_arg(ap, type)` with the address of the va_list in R10
    __device__ __noinline__ ExprVal emit_va_arg(uint32_t tid) {
        const TypeRec& t = ty(tid);
        const bool agg = ty_is_agg(t);
        const SysvClass c = agg ? classify_sysv_agg(*env, tid)
                                : SysvClass{(uint8_t)(ty_is_float(t) ? SYSV_SSE : SYSV_INT), SYSV_NO_CLASS, 1};
        const uint32_t size = agg ? (t.size + 7u) & ~7u : 8u;
        const int gp = c.gp_regs(), fp = c.fp_regs();
        if (agg && t.size == 0) { wide_slot(RAX); return {tid, false, 0, 0}; }
        if (t.kind == TY_VECTOR && t.size > 16u) set_err(ERR_VECTOR);
        const bool in_regs = c.n_eightbytes > 0;
        uint32_t j_gp = 0, j_fp = 0, j_done = 0;
        int32_t slot = 0;
        if (in_regs) {
            if (gp) {
                a.mov_rm32(RCX, R10, 0);
                a.cmp_ri32(RCX, 48 - gp * 8);
                j_gp = a.jcc_rel32(CC_A);
            }
            if (fp) {
                a.mov_rm32(R8, R10, 4);
                a.cmp_ri32(R8, 176 - fp * 16);
                j_fp = a.jcc_rel32(CC_A);
            }
            a.mov_rm64(R9, R10, 16); // reg_save_area
            if (agg) {
                // The eightbytes are not next to each other in the save area, so put them together.
                slot = alloc_stack(16, 16);
                if (gp) a.add_rr64(RCX, R9);
                if (fp) a.add_rr64(R8, R9);
                int32_t gp_off = 0, fp_off = 0;
                for (uint32_t k = 0; k < c.n_eightbytes; k++) {
                    const uint8_t cl = k ? c.hi : c.lo;
                    if (cl == SYSV_INT) { a.mov_rm64(RAX, RCX, gp_off); gp_off += 8; }
                    else if (cl == SYSV_SSE) { a.mov_rm64(RAX, R8, fp_off); fp_off += 16; }
                    else a.mov_rm64(RAX, R8, 8); // second half of the register
                    a.mov_mr64(RBP, slot + (int32_t)k * 8, RAX);
                }
                a.lea(RDX, RBP, slot, 16);
            } else {
                a.mov_rr64(RDX, gp ? RCX : R8);
                a.add_rr64(RDX, R9);
            }
            if (gp) { a.mov_rm32(RCX, R10, 0); a.add_ri32(RCX, gp * 8);  a.mov_mr32(R10, 0, RCX); }
            if (fp) { a.mov_rm32(RCX, R10, 4); a.add_ri32(RCX, fp * 16); a.mov_mr32(R10, 4, RCX); }
            j_done = a.jmp_rel32();
            if (gp) a.patch_branch(j_gp, a.pos);
            if (fp) a.patch_branch(j_fp, a.pos);
        }
        a.mov_rm64(RDX, R10, 8); // overflow_arg_area
        const uint32_t al = stack_arg_align(t);
        if (al > 8u) { a.add_ri64(RDX, (int32_t)al - 1); a.and_ri64(RDX, -(int32_t)al); }
        a.lea(RCX, RDX, (int32_t)size);
        a.mov_mr64(R10, 8, RCX);
        if (in_regs) a.patch_branch(j_done, a.pos);
        emit_load(tid, RDX, 0);
        return {tid, false, 0, 0};
    }

    // Stack slots are only aligned to 16 bytes, like the frame. A variable that wants more lies
    // somewhere in a larger slot. The cursor is after the `=`, if there is one.
    __device__ __noinline__ void gen_overaligned_local(uint32_t name, uint32_t tid, uint32_t align, bool has_init, int32_t cleanup_sid, int depth) {
        const uint32_t size = ty(tid).size ? ty(tid).size : 8u;
        const int32_t raw = alloc_stack(size + align, 16), at = alloc_stack(8, 8);
        a.lea(RAX, RBP, raw, size + align);
        a.add_ri64(RAX, (int32_t)align - 1);
        a.and_ri64(RAX, -(int32_t)align);
        a.mov_mr64(RBP, at, RAX);
        add_local(cur.vals[name], cur.offs[name], cur.lens[name], tid, at, LOCAL_AT_POINTER);
        if (cleanup_sid >= 0 && num_locals > 0) {
            LocalVar& lv = sc->locals[num_locals - 1u];
            lv.cleanup_sid = cleanup_sid;
            lv.decl_tok    = name;
            lv.scope_end   = find_scope_end(name);
            has_any_cleanup = true;
        }
        if (!has_init) return;
        const int32_t init = alloc_stack(size, 16);
        gen_local_init(tid, init, false, depth + 1);
        uint32_t copy = tid;
        if (ty(tid).kind == TY_ARRAY) { // copied like a struct
            TypeRec t{};
            t.kind = TY_STRUCT; t.is_complete = 1; t.size = size; t.align = 16;
            copy = tu_alloc_type(*env, t);
        }
        if (ty_is_agg(ty(copy))) a.lea(RAX, RBP, init, size);
        else emit_load(copy, RBP, init);
        a.mov_rm64(RCX, RBP, at);
        emit_store(copy, RCX, 0);
    }

    // Copies the value in RAX or XMM0 to a slot, and gets it back from there.
    __device__ __noinline__ int32_t keep_value(uint32_t tid) {
        const TypeRec& t = ty(tid);
        const int32_t slot = alloc_stack(t.size > 8u ? t.size : 8u, t.align);
        if (ty_is_agg(t) || ty_is_float(t)) emit_store(tid, RBP, slot);
        else a.mov_mr64(RBP, slot, RAX);
        return slot;
    }
    __device__ void reload_value(uint32_t tid, int32_t slot) {
        const TypeRec& t = ty(tid);
        if (ty_is_agg(t) || ty_is_float(t)) emit_load(tid, RBP, slot);
        else a.mov_rm64(RAX, RBP, slot);
    }

    // ---- Cleanup functions (GNU `__attribute__((cleanup(f)))`) ----
    __device__ __forceinline__ static bool starts_statement(uint8_t prev) {
        return prev == TK_LBRACE || prev == TK_SEMI || prev == TK_RBRACE || prev == TK_COLON || prev == TK_RPAREN || prev == TK_ELSE || prev == TK_DO;
    }
    // Token position of the label `name:` in the function being compiled, or UINT32_MAX.
    __device__ __noinline__ uint32_t find_label_token(uint64_t hash, uint32_t len, uint32_t from = 0) const {
        for (uint32_t p = from > fn_tok_s ? from : fn_tok_s; p + 1u < fn_tok_e; p++) {
            if (__ldg(cur.kinds + p) != TK_IDENT || __ldg(cur.vals + p) != hash || __ldg(cur.lens + p) != len ||
                __ldg(cur.kinds + p + 1u) != TK_COLON) continue;
            const uint8_t prev = p > fn_tok_s ? __ldg(cur.kinds + p - 1u) : (uint8_t)TK_LBRACE;
            if (starts_statement(prev)) return p;
        }
        return UINT32_MAX;
    }
    // A goto leaves the scope of every variable whose declaration and end of block don't enclose the label.
    __device__ __noinline__ void emit_goto_cleanups(uint64_t hash, uint32_t len) {
        const uint32_t id = label_id(hash);
        const uint32_t label = find_label_token(hash, len, (id & 0x80000000u) ? id & 0x7FFFFFFFu : fn_tok_s);
        uint32_t target = num_locals;
        for (uint32_t i = num_locals; i > fn_local_base; i--) {
            const LocalVar& lv = sc->locals[i - 1u];
            if (lv.cleanup_sid == -1) continue;
            if (label > lv.decl_tok && label < lv.scope_end) break;
            target = i - 1u;
        }
        if (target < num_locals) emit_cleanups_down_to(target);
    }

    // ---- Labels as values (GNU `&&label` and `goto *`) ----
    // The value of a label is a number made of its name, tu_label_value(), which `goto *` searches for.
    // So tables of labels are constants, and values are only good for a `goto *` in the same function,
    // as GNU C demands.
    __device__ __noinline__ bool has_computed_goto() {
        if (cgoto.key == fn_tok_s && fn_tok_s != 0u) return cgoto.used;
        cgoto = {fn_tok_s, false, 0u, 0};
        TokenWalk kinds(cur.kinds);
        for (uint32_t p = fn_tok_s; (p = kinds.find(p, fn_tok_e, TK_GOTO)) + 1u < fn_tok_e && !cgoto.used; p++) cgoto.used = kinds[p + 1u] == TK_STAR;
        return cgoto.used;
    }
    __device__ __noinline__ int32_t goto_slot() {
        if (!cgoto.slot) {
            // The slot has to survive the end of every block that is open now.
            cgoto.slot = alloc_stack(8, 8);
            for (uint32_t i = 0; i < scope_depth; i++) if (sc->scope_frame_base[i] < frame_used) sc->scope_frame_base[i] = frame_used;
        }
        return cgoto.slot;
    }
    // The jump at `jmp` goes to gen_goto_search() of the function itself. Its label has the name of the first token, which no other can have.
    __device__ __forceinline__ GotoPatch shared_goto(uint32_t jmp) const {
        return {0x2A6F746F67ull, __ldg(cur.offs + fn_tok_s), __ldg(cur.lens + fn_tok_s), jmp, 0u};
    }
    __device__ __noinline__ void gen_label_address() {
        cur.pos++;
        const uint64_t h = cur.tok_val();
        const uint32_t p = cur.pos++;
        if (has_computed_goto()) { a.mov_ri64(RAX, tu_label_value(h)); return; }
        // Without a `goto *` the address itself matters: Linux's _THIS_IP_ puts the label right before.
        uint32_t l = p;
        while (l > fn_tok_s && p - l < 12u && (cur.kinds[l] != TK_COLON || cur.vals[l - 1u] != h)) l--;
        if (cur.kinds[l] != TK_COLON || cur.vals[l - 1u] != h) set_err(find_label_token(h, cur.lens[p]) == UINT32_MAX ? ERR_NO_LABEL : ERR_EXPRESSION);
        a.own_address();
    }
    // True if a table of labels in [s, e) is not for a `goto *` in this function.
    __device__ __noinline__ bool has_stray_labels(uint32_t s, uint32_t e) {
        for (uint32_t p = s; p + 1u < e && __ldg(cur.kinds + p) != TK_SEMI; p++) {
            if (__ldg(cur.kinds + p) != TK_LAND || __ldg(cur.kinds + p + 1u) != TK_IDENT) continue;
            const uint8_t prev = __ldg(cur.kinds + p - 1u);
            if (prev == TK_LBRACE || prev == TK_COMMA || prev == TK_ASSIGN || prev == TK_LPAREN || prev == TK_RPAREN) return !has_computed_goto();
        }
        return false;
    }
    __device__ __noinline__ void gen_computed_goto(int depth) {
        cur.pos++;
        const uint32_t t = ty_decay(*env, gen_expr(depth + 1).type_id);
        if (!ty_is_int(ty(t)) && ty(t).kind != TY_PTR) set_err(ERR_OPERANDS);
        if (shared_goto_slot && inline_depth == 0u) { // one search serves all tasks of the function
            a.mov_mr64(RBP, shared_goto_slot, RAX);
            add_goto(shared_goto(a.jmp_rel32()));
            return;
        }
        has_computed_goto();
        a.mov_mr64(RBP, goto_slot(), RAX);
        // One search serves the whole function. After a dry run its code can be gone.
        if (cgoto.dispatch && cgoto.dispatch < a.pos && a.loads_slot(cgoto.dispatch, cgoto.slot)) {
            a.patch_branch(a.jmp_rel32(), cgoto.dispatch);
            return;
        }
        cgoto.dispatch = a.pos;
        gen_goto_search(cgoto.slot);
    }
    // Jumps to the label whose value is in the slot.
    __device__ __noinline__ void gen_goto_search(int32_t slot) {
        struct Lab { uint32_t value, tok; };
        static constexpr uint32_t CAP = sizeof(sc->asm_tpl) / sizeof(Lab);
        Lab* labs = reinterpret_cast<Lab*>(sc->asm_tpl);
        uint32_t n = 0;
        TokenWalk kinds(cur.kinds);
        for (uint32_t colon = fn_tok_s + 1u; (colon = kinds.find(colon, fn_tok_e, TK_COLON)) < fn_tok_e; colon++) {
            const uint32_t p = colon - 1u;
            if (__ldg(cur.kinds + p) != TK_IDENT) continue;
            const uint8_t prev = p > fn_tok_s ? __ldg(cur.kinds + p - 1u) : (uint8_t)TK_LBRACE;
            if (!starts_statement(prev)) continue;
            if (n >= CAP) { set_err(-98); break; }
            const uint32_t v = tu_label_value(__ldg(cur.vals + p));
            uint32_t i = n++;
            while (i > 0u && labs[i - 1u].value > v) { labs[i] = labs[i - 1u]; i--; }
            labs[i] = {v, p};
        }
        for (uint32_t i = 1; i < n; i++) if (labs[i].value == labs[i - 1u].value) set_err(ERR_EXPRESSION); // two names with the same value
        if (n == 0u) { set_err(ERR_NO_LABEL); return; }
        a.mov_rm64(RAX, RBP, slot);
        struct Part { uint32_t lo, hi, patch; };
        Part todo[12];
        uint32_t nt = 0;
        todo[nt++] = {0u, n, UINT32_MAX};
        while (nt > 0u) {
            const Part r = todo[--nt];
            if (r.patch != UINT32_MAX) a.patch_branch(r.patch, a.pos);
            if (r.hi - r.lo == 1u) {
                const uint32_t p = labs[r.lo].tok, j = a.jmp_rel32();
                add_goto({cur.vals[p], cur.offs[p], cur.lens[p], j, cur_inline_id});
                continue;
            }
            const uint32_t mid = (r.lo + r.hi) / 2u;
            a.cmp_ri64(RAX, (int32_t)labs[mid].value);
            const uint32_t j = a.jcc_rel32(CC_AE);
            todo[nt++] = {mid, r.hi, j};
            todo[nt++] = {r.lo, mid, UINT32_MAX};
        }
        // A label that only exists as a value would never be found.
        for (uint32_t p = fn_tok_s + 1u; (p = kinds.find(p, fn_tok_e, TK_LAND)) + 1u < fn_tok_e; p++) {
            if (__ldg(cur.kinds + p + 1u) != TK_IDENT) continue;
            const uint8_t prev = __ldg(cur.kinds + p - 1u);
            if (prev != TK_LBRACE && prev != TK_COMMA && prev != TK_ASSIGN) continue;
            const uint32_t v = tu_label_value(__ldg(cur.vals + p + 1u));
            uint32_t lo = 0, hi = n;
            while (lo < hi) { const uint32_t m = (lo + hi) / 2u; if (labs[m].value < v) lo = m + 1u; else hi = m; }
            if (lo == n || labs[lo].value != v) set_err(ERR_NO_LABEL);
        }
    }

    // End of the innermost block or statement around token `pos`, where the variables of the scope that starts there die.
    __device__ __noinline__ uint32_t find_scope_end(uint32_t pos) const {
        int nest = 0;
        for (uint32_t p = pos; p < fn_tok_e; p++) {
            const uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LBRACE || k == TK_LPAREN) nest++;
            else if (k == TK_RBRACE && nest-- == 0) return p;
            else if (k == TK_RPAREN && nest-- == 0) { // `for (T x = ...; ...) statement`
                TokCursor body = cur;
                body.pos = p + 1u;
                body.end = fn_tok_e;
                return skip_statement(body);
            }
        }
        return fn_tok_e;
    }
    // Token after the statement at the cursor.
    __device__ __noinline__ uint32_t skip_statement(TokCursor c) const {
        while (c.pos < c.end) {
            const uint8_t k = c.kind();
            if (k == TK_LBRACE) { c.skip_balanced(TK_LBRACE, TK_RBRACE); if (c.kind() == TK_ELSE) { c.pos++; continue; } return c.pos; }
            if (k == TK_LPAREN) { c.skip_balanced(TK_LPAREN, TK_RPAREN); continue; }
            c.pos++;
            if (k == TK_SEMI && c.kind() != TK_ELSE) return c.pos;
        }
        return c.end;
    }
