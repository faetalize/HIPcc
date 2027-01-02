// Part of FuncCompilerT (gpu_func_codegen.hpp includes this inside the class): `__builtin_*`,
// `__sync_*` and `__atomic_*` functions that are no tokens of their own.

    __device__ static constexpr uint64_t bh(const char* s) { return decl_fnv1a_cstr(s); }

    // Library functions that exist as __builtin_<name> too. The signature is the return type and the
    // parameters: v void, i int, l long, u unsigned long, p pointer, d double, f float, e long double,
    // `.` variadic. The math functions follow with their f and l variants.
    struct LibFunc { const char* name; const char* sig; };
    __device__ static const LibFunc* lib_funcs(uint32_t& n) {
        static constexpr LibFunc F[] = {
            {"abort", "v"}, {"exit", "vi"}, {"_exit", "vi"}, {"_Exit", "vi"}, {"malloc", "pu"}, {"calloc", "puu"}, {"realloc", "ppu"}, {"free", "vp"},
            {"aligned_alloc", "puu"}, {"posix_memalign", "ipuu"},
            {"strcmp", "ipp"}, {"strncmp", "ippu"}, {"strcasecmp", "ipp"}, {"strncasecmp", "ippu"}, {"strcpy", "cpp"}, {"strncpy", "cppu"}, {"stpcpy", "cpp"},
            {"stpncpy", "cppu"}, {"strcat", "cpp"}, {"strncat", "cppu"}, {"strchr", "cpi"}, {"strrchr", "cpi"}, {"strstr", "cpp"}, {"strspn", "upp"},
            {"strcspn", "upp"}, {"strpbrk", "cpp"}, {"strdup", "cp"}, {"strndup", "cpu"}, {"strnlen", "upu"}, {"memchr", "ppiu"}, {"mempcpy", "pppu"},
            {"bcmp", "ippu"}, {"bcopy", "vppu"}, {"bzero", "vpu"}, {"index", "cpi"}, {"rindex", "cpi"},
            {"printf", "ip."}, {"fprintf", "ipp."}, {"sprintf", "ipp."}, {"snprintf", "ipup."}, {"vprintf", "ipp"}, {"vfprintf", "ippp"}, {"vsprintf", "ippp"},
            {"vsnprintf", "ipupp"}, {"scanf", "ip."}, {"sscanf", "ipp."}, {"fscanf", "ipp."}, {"vscanf", "ipp"}, {"vsscanf", "ippp"}, {"vfscanf", "ippp"},
            {"puts", "ip"}, {"putchar", "ii"}, {"fputs", "ipp"}, {"fputc", "iip"}, {"fwrite", "upuup"},
            {"isalnum", "ii"}, {"isalpha", "ii"}, {"isblank", "ii"}, {"iscntrl", "ii"}, {"isdigit", "ii"}, {"isgraph", "ii"}, {"islower", "ii"}, {"isprint", "ii"},
            {"ispunct", "ii"}, {"isspace", "ii"}, {"isupper", "ii"}, {"isxdigit", "ii"}, {"tolower", "ii"}, {"toupper", "ii"},
            {"__memcpy_chk", "pppuu"}, {"__memmove_chk", "pppuu"}, {"__memset_chk", "ppiuu"}, {"__mempcpy_chk", "pppuu"}, {"__strcpy_chk", "cppu"},
            {"__strncpy_chk", "cppuu"}, {"__stpcpy_chk", "cppu"}, {"__stpncpy_chk", "cppuu"}, {"__strcat_chk", "cppu"}, {"__strncat_chk", "cppuu"},
            {"__sprintf_chk", "ipiup."}, {"__snprintf_chk", "ipuiup."}, {"__vsprintf_chk", "ipiupp"}, {"__vsnprintf_chk", "ipuiupp"},
            {"__printf_chk", "iip."}, {"__fprintf_chk", "ipip."}, {"__vprintf_chk", "iipp"}, {"__vfprintf_chk", "ipipp"}, {"__clear_cache", "vpp"},
        };
        n = sizeof(F) / sizeof(F[0]);
        return F;
    }
    __device__ static const LibFunc* math_funcs(uint32_t& n) { // d stands for the type of the variant
        static constexpr LibFunc F[] = {
            {"acos", "dd"}, {"acosh", "dd"}, {"asin", "dd"}, {"asinh", "dd"}, {"atan", "dd"}, {"atan2", "ddd"}, {"atanh", "dd"}, {"cbrt", "dd"}, {"ceil", "dd"},
            {"cos", "dd"}, {"cosh", "dd"}, {"erf", "dd"}, {"erfc", "dd"}, {"exp", "dd"}, {"exp10", "dd"}, {"exp2", "dd"}, {"expm1", "dd"}, {"fdim", "ddd"}, {"floor", "dd"},
            {"fma", "dddd"}, {"fmax", "ddd"}, {"fmin", "ddd"}, {"fmod", "ddd"}, {"frexp", "ddp"}, {"hypot", "ddd"}, {"ilogb", "id"}, {"ldexp", "ddi"}, {"lgamma", "dd"},
            {"llrint", "ld"}, {"llround", "ld"}, {"log", "dd"}, {"log10", "dd"}, {"log1p", "dd"}, {"log2", "dd"}, {"logb", "dd"}, {"lrint", "ld"}, {"lround", "ld"},
            {"modf", "ddp"}, {"nearbyint", "dd"}, {"nextafter", "ddd"}, {"nexttoward", "dde"}, {"pow", "ddd"}, {"remainder", "ddd"}, {"remquo", "dddp"}, {"rint", "dd"}, {"round", "dd"},
            {"roundeven", "dd"}, {"scalbln", "ddl"}, {"scalbn", "ddi"}, {"sin", "dd"}, {"sincos", "vdpp"}, {"sinh", "dd"}, {"sqrt", "dd"}, {"tan", "dd"}, {"tanh", "dd"},
            {"tgamma", "dd"}, {"trunc", "dd"},
        };
        n = sizeof(F) / sizeof(F[0]);
        return F;
    }

    __device__ __noinline__ uint32_t sig_type(char c, uint32_t variant) const {
        switch (c) {
            case 'v': return TID_VOID;   case 'i': return TID_I32;  case 'l': return TID_I64; case 'u': return TID_U64;
            case 'p': return TID_VOIDPTR; case 'c': return TID_CHARPTR; case 'f': return TID_F32; case 'e': return TID_F80;
            default:  return variant;
        }
    }

    // Calls the library function behind `__builtin_<name>`; the cursor is at the `(`.
    __device__ __noinline__ bool gen_library_builtin(const char* nm, uint32_t nl, int depth, ExprVal& out) {
        uint32_t n = 0, variant = TID_F64;
        const LibFunc* hit = nullptr;
        const LibFunc* f = lib_funcs(n);
        for (uint32_t i = 0; i < n && !hit; i++) if (dev_streq_cstr(nm, nl, f[i].name)) hit = &f[i];
        if (!hit) {
            f = math_funcs(n);
            for (uint32_t i = 0; i < n && !hit; i++) {
                const uint32_t fl = dev_strlen(f[i].name);
                if (nl < fl || nl > fl + 1u || !dev_streq(nm, fl, f[i].name, fl)) continue;
                if (nl == fl) hit = &f[i];
                else if (nm[fl] == 'f') { hit = &f[i]; variant = TID_F32; }
                else if (nm[fl] == 'l') { hit = &f[i]; variant = TID_F80; }
            }
        }
        if (!hit) return false;
        const uint64_t h = fnv1a_hash(nm, nl);
        int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, h, nm, nl);
        if (sid < 0 || env->syms[sid].kind != SYM_FUNC || is_gnu_inline(env->syms[sid])) sid = find_or_add_extern_func(nm, nl, sig_type(hit->sig[0], variant));
        if (sid < 0) return true; // the table is full, and the batch is compiled again
        // The arguments convert to the known parameters, whether or not the file declares the function.
        uint32_t np = 0;
        bool variadic = false;
        while (hit->sig[1u + np] && hit->sig[1u + np] != '.') np++;
        variadic = hit->sig[1u + np] == '.';
        TypeRec ft{};
        ft.kind = TY_FUNC; ft.is_complete = 1; ft.size = 8; ft.align = 8;
        ft.base = sig_type(hit->sig[0], variant);
        ft.is_variadic = variadic;
        ft.members_count = np;
        ft.members_start = atomicAdd(&env->num_params, np);
        if (ft.members_start + np > env->max_params) return true;
        for (uint32_t i = 0; i < np; i++) {
            FuncParamRec pr{};
            pr.type_id = sig_type(hit->sig[1u + i], variant);
            env->params[ft.members_start + i] = pr;
        }
        out = emit_call(tu_alloc_type(*env, ft), sid, depth);
        return true;
    }

    // One argument converted to tid, or left alone if that is UINT32_MAX. Also eats the `,` after it.
    __device__ __noinline__ uint32_t gen_arg_as(uint32_t tid, int depth) {
        const uint32_t from = ty_decay(*env, gen_assign(depth + 1).type_id);
        cur.match(TK_COMMA);
        if (tid == UINT32_MAX) return from;
        emit_cast(from, tid);
        return tid;
    }
    __device__ __forceinline__ void close_args() { if (!cur.match(TK_RPAREN)) set_err(ERR_BUILTIN); }
    __device__ __forceinline__ bool ends_with(const char* nm, uint32_t nl, const char* s) const {
        const uint32_t n = dev_strlen(s);
        return nl >= n && dev_streq(nm + nl - n, n, s, n);
    }

    // The floating argument of a classification builtin. A long double becomes its address in RAX;
    // the others get widened to double, which keeps every property except being subnormal.
    __device__ uint32_t gen_fp_arg(int depth, bool widen = true) {
        uint32_t t = gen_arg_as(UINT32_MAX, depth);
        if (!ty_is_float(ty(t)) && ty(t).kind != TY_F80 && ty(t).kind != TY_F128) { emit_cast(t, TID_F64); t = TID_F64; }
        if (t == TID_F128 || ty(t).kind == TY_F128) { set_err(ERR_BUILTIN); return TID_F64; }
        if (widen && ty(t).kind == TY_F32) { emit_cast(t, TID_F64); t = TID_F64; }
        return t;
    }
    // Leaves the magnitude's bits so that comparing with those of infinity classifies the number:
    // RAX = bits without the sign, RCX = bits of infinity, RDX = 1 if negative.
    __device__ void emit_fp_bits(uint32_t t) {
        if (ty(t).kind == TY_F80) {
            // exponent in the upper part, and "mantissa not empty" in the lowest bit
            a.mov_rm64(R8, RAX, 0);
            a.movzx_rm16(RAX, RAX, 8);
            a.mov_rr64(RDX, RAX);
            a.shr_i64(RDX, 15);
            a.and_ri64(RAX, 0x7FFF);
            a.shl_i64(RAX, 1);
            a.shl_i64(R8, 1);
            a.test_rr64(R8, R8);
            a.setcc(CC_NE, RCX);
            a.or_rr64(RAX, RCX);
            a.mov_ri32(RCX, 0xFFFE);
        } else {
            const bool f32 = ty(t).kind == TY_F32;
            if (f32) a.movd_rx(RAX, XMM0); else a.movq_rx(RAX, XMM0);
            a.mov_rr64(RDX, RAX);
            a.shr_i64(RDX, f32 ? 31 : 63);
            a.shl_i64(RAX, f32 ? 33 : 1);
            a.shr_i64(RAX, f32 ? 33 : 1);
            a.mov_ri64(RCX, f32 ? 0x7F800000ULL : 0x7FF0000000000000ULL);
        }
    }
    // Bits of the smallest normal number, in the same form.
    __device__ uint64_t fp_min_normal(uint32_t t) const {
        return ty(t).kind == TY_F80 ? 2ULL : ty(t).kind == TY_F32 ? 0x00800000ULL : 0x0010000000000000ULL;
    }

    __device__ __noinline__ bool gen_float_builtin(uint64_t h, const char* nm, uint32_t nl, int depth, ExprVal& out) {
        const bool f_var = nl > 1u && nm[nl - 1u] == 'f', l_var = nl > 1u && nm[nl - 1u] == 'l';
        auto is = [&](const char* base) { // name, optionally with f or l behind it
            const uint32_t n = dev_strlen(base);
            return dev_streq_cstr(nm, nl, base) || (nl == n + 1u && (f_var || l_var) && dev_streq(nm, n, base, n));
        };
        out = {TID_I32, false, 0, 0};
        if (is("isnan") || is("isinf") || is("finite") || is("isfinite") || is("isnormal") || is("isinf_sign") || is("signbit") || is("issubnormal") || is("iszero")) {
            const uint32_t t = gen_fp_arg(depth, false);
            close_args();
            emit_fp_bits(t);
            if (is("isinf_sign")) {
                a.cmp_rr64(RAX, RCX);
                a.setcc(CC_E, RAX);
                a.shl_i64(RDX, 1);
                a.imul_rr64(RDX, RAX);
                a.sub_rr64(RAX, RDX); // 1 or -1
                return true;
            }
            if (is("signbit")) { a.mov_rr64(RAX, RDX); return true; }
            if (is("isnormal") || is("issubnormal")) {
                const bool sub = is("issubnormal");
                a.mov_ri64(RDX, sub ? 1ULL : fp_min_normal(t));
                a.sub_rr64(RAX, RDX);
                if (sub) a.mov_ri64(RCX, fp_min_normal(t));
                a.sub_rr64(RCX, RDX);
                a.cmp_rr64(RAX, RCX);
                a.setcc(CC_B, RAX);
                return true;
            }
            if (is("iszero")) { a.test_rr64(RAX, RAX); a.setcc(CC_E, RAX); return true; }
            a.cmp_rr64(RAX, RCX);
            a.setcc(is("isnan") ? CC_A : is("isinf") ? CC_E : CC_B, RAX);
            return true;
        }
        if (h == bh("__builtin_fpclassify")) { // (nan, infinite, normal, subnormal, zero, x)
            int32_t slot[5];
            for (int k = 0; k < 5; k++) { gen_arg_as(TID_I32, depth); slot[k] = alloc_stack(8, 8); a.mov_mr64(RBP, slot[k], RAX); }
            const uint32_t t = gen_fp_arg(depth, false);
            close_args();
            emit_fp_bits(t);
            uint32_t j[4];
            a.cmp_rr64(RAX, RCX);       a.mov_rm64(R8, RBP, slot[0]); j[0] = a.jcc_rel32(CC_A);
            a.mov_rm64(R8, RBP, slot[1]); j[1] = a.jcc_rel32(CC_E);
            a.mov_ri64(RCX, fp_min_normal(t));
            a.cmp_rr64(RAX, RCX);       a.mov_rm64(R8, RBP, slot[2]); j[2] = a.jcc_rel32(CC_AE);
            a.test_rr64(RAX, RAX);      a.mov_rm64(R8, RBP, slot[3]); j[3] = a.jcc_rel32(CC_NE);
            a.mov_rm64(R8, RBP, slot[4]);
            for (int k = 0; k < 4; k++) a.patch_branch(j[k], a.pos);
            a.mov_rr64(RAX, R8);
            return true;
        }
        const uint32_t vt = l_var ? TID_F80 : f_var ? TID_F32 : TID_F64;
        if (is("fabs")) {
            gen_arg_as(vt, depth);
            close_args();
            out.type_id = vt;
            if (l_var) { x87_load80(RAX); emit_insn(2, 0xE1D9); x87_result(); return true; }
            a.mov_ri64(RAX, f_var ? 0x7FFFFFFFULL : 0x7FFFFFFFFFFFFFFFULL);
            a.movq_xr(XMM1, RAX);
            emit_op_rr(0x66, false, 0x0FDB, XMM0, XMM1); // pand
            return true;
        }
        if (is("copysign")) {
            gen_arg_as(vt, depth);
            const int32_t s = keep_value(vt);
            gen_arg_as(vt, depth);
            close_args();
            out.type_id = vt;
            if (l_var) {
                a.mov_rm64(RCX, RAX, 8);
                a.and_ri32(RCX, 0x8000);
                a.mov_rm64(RDX, RBP, s + 8);
                a.and_ri32(RDX, 0x7FFF);
                a.or_rr64(RDX, RCX);
                a.mov_mr64(RBP, s + 8, RDX);
                a.lea(RAX, RBP, s, 16);
                return true;
            }
            const uint64_t sign = f_var ? 0x80000000ULL : 1ULL << 63;
            a.movq_rx(RAX, XMM0);
            a.mov_ri64(RCX, sign);
            a.and_rr64(RAX, RCX);
            a.movq_xr(XMM1, RAX);
            reload_value(vt, s);
            a.mov_ri64(RAX, f_var ? 0x7FFFFFFFULL : ~sign);
            a.movq_xr(XMM2, RAX);
            emit_op_rr(0x66, false, 0x0FDB, XMM0, XMM2); // pand
            emit_op_rr(0x66, false, 0x0FEB, XMM0, XMM1); // por
            return true;
        }
        if (is("inf") || is("huge_val") || is("nan") || is("nans")) {
            const bool inf = is("inf") || is("huge_val");
            if (!inf && !(cur.kind() == TK_STR && cur.tok_len() == 2u && cur.kind(1) == TK_RPAREN)) set_err(ERR_BUILTIN); // a payload
            if (!inf) cur.pos++;
            close_args();
            out.type_id = vt;
            const bool quiet = is("nan");
            if (l_var) emit_f80_imm(inf ? f80::inf(false) : F80{quiet ? 3ULL << 62 : 5ULL << 61, 0x7FFF});
            else if (f_var) { a.mov_ri32(RAX, inf ? 0x7F800000u : quiet ? 0x7FC00000u : 0x7FA00000u); a.movd_xr(XMM0, RAX); }
            else { a.mov_ri64(RAX, inf ? 0x7FF0000000000000ULL : quiet ? 0x7FF8000000000000ULL : 0x7FF4000000000000ULL); a.movq_xr(XMM0, RAX); }
            return true;
        }
        const uint8_t op = dev_streq_cstr(nm, nl, "isgreater") ? TK_GT : dev_streq_cstr(nm, nl, "isgreaterequal") ? TK_GE : dev_streq_cstr(nm, nl, "isless") ? TK_LT :
                           dev_streq_cstr(nm, nl, "islessequal") ? TK_LE : dev_streq_cstr(nm, nl, "islessgreater") ? TK_NE : dev_streq_cstr(nm, nl, "isunordered") ? TK_EQ : TK_EOF;
        if (op != TK_EOF) {
            const uint32_t lt = gen_arg_as(UINT32_MAX, depth);
            const int32_t ls = keep_value(lt);
            const uint32_t rt = gen_arg_as(UINT32_MAX, depth);
            const int32_t rs = keep_value(rt);
            close_args();
            auto compare = [&](uint8_t o) {
                reload_value(lt, ls);
                if (ty_is_float(ty(lt))) a.movsd_rr(XMM1, XMM0); else a.mov_rr64(RCX, RAX);
                reload_value(rt, rs); // leaves RCX and XMM1 alone
                emit_binary_op(o, lt, rt);
            };
            if (op == TK_NE || op == TK_EQ) { // x < y || x > y, and !(x <= y || x > y)
                compare(op == TK_NE ? TK_LT : TK_LE);
                a.push(RAX);
                compare(TK_GT);
                a.pop(RCX);
                a.or_rr64(RAX, RCX);
                if (op == TK_EQ) a.xor_ri64(RAX, 1);
            } else compare(op);
            return true;
        }
        return false;
    }

    // The frame address of the caller as many levels up as the argument says; every function keeps %rbp.
    __device__ __noinline__ void gen_outer_frame() {
        cur.pos++; cur.match(TK_LPAREN);
        const int64_t level = parse_const_expr(cur, *env, 0);
        close_args();
        if (level < 0 || level > 64) { set_err(ERR_BUILTIN); return; }
        a.mov_rr64(RAX, RBP);
        for (int64_t i = 0; i < level; i++) a.mov_rm64(RAX, RAX, 0);
    }

    // `__builtin_add_overflow` and its kin compute as if in unlimited precision and then store the
    // result in the type of the third argument, or of the function. `check_only`: the _p variants.
    __device__ __noinline__ ExprVal gen_overflow_builtin(uint8_t op, uint32_t arg_tid, bool check_only, int depth) {
        uint32_t t[2]; int32_t s[2];
        for (int k = 0; k < 2; k++) { t[k] = gen_arg_as(arg_tid, depth); s[k] = keep_value(t[k]); if (!ty_is_int(ty(t[k]))) set_err(ERR_BUILTIN); }
        uint32_t rt = gen_arg_as(UINT32_MAX, depth); // address of the result, or a value of its type
        close_args();
        if (!check_only) { if (ty(rt).kind != TY_PTR) set_err(ERR_OPERANDS); rt = ty(rt).base; }
        const TypeRec& r = ty(rt);
        if (!ty_is_int(r)) { set_err(ERR_BUILTIN); return {TID_BOOL, false, 0, 0}; }
        a.mov_rr64(R10, RAX);
        a.mov_rm64(RAX, RBP, s[0]);
        a.mov_rm64(R11, RBP, s[1]);
        const bool u0 = ty(t[0]).is_unsigned, u1 = ty(t[1]).is_unsigned;
        // RDX:RAX = the exact result
        if (op == TK_STAR) {
            a.mov_rr64(R8, RAX);
            a.mul64(R11); // as unsigned; a negative factor counts 2^64 too much
            if (!u0) { a.mov_rr64(R9, R8);  a.sar_i64(R9, 63); a.and_rr64(R9, R11); a.sub_rr64(RDX, R9); }
            if (!u1) { a.mov_rr64(R9, R11); a.sar_i64(R9, 63); a.and_rr64(R9, R8);  a.sub_rr64(RDX, R9); }
        } else {
            if (u0) a.xor_rr32(RDX, RDX); else a.cqo();
            if (u1) a.xor_rr32(R9, R9); else { a.mov_rr64(R9, R11); a.sar_i64(R9, 63); }
            emit_op_rr(0, true, op == TK_PLUS ? 0x01 : 0x29, R11, RAX);
            emit_op_rr(0, true, op == TK_PLUS ? 0x11 : 0x19, R9, RDX);
        }
        // It fits if extending the stored bits gives the same number. The product of two unsigned
        // numbers is the only one whose top bit is no sign.
        a.mov_rr64(RCX, RAX);
        a.mov_rr64(R8, RDX);
        emit_cast_slow(TID_I64, rt);
        if (!check_only) emit_store(rt, R10, 0);
        if (r.is_unsigned) a.xor_rr32(R9, R9); else { a.mov_rr64(R9, RAX); a.sar_i64(R9, 63); }
        a.xor_rr64(RAX, RCX);
        a.xor_rr64(R9, R8);
        a.or_rr64(RAX, R9);
        if (op == TK_STAR && u0 && u1 && !r.is_unsigned) { a.sar_i64(R8, 63); a.or_rr64(RAX, R8); }
        a.test_rr64(RAX, RAX);
        a.setcc(CC_NE, RAX);
        return {TID_BOOL, false, 0, 0};
    }

    __device__ __noinline__ bool gen_int_builtin(uint64_t h, const char* nm, uint32_t nl, int depth, ExprVal& out) {
        out = {TID_I32, false, 0, 0};
        const bool l = nm[nl - 1u] == 'l'; // l and ll variants
        if (h == bh("__builtin_abs") || h == bh("__builtin_labs") || h == bh("__builtin_llabs")) {
            const uint32_t t = dev_streq_cstr(nm, nl, "abs") ? TID_I32 : TID_I64;
            gen_arg_as(t, depth);
            close_args();
            a.mov_rr64(RDX, RAX);
            a.sar_i64(RDX, 63);
            a.xor_rr64(RAX, RDX);
            a.sub_rr64(RAX, RDX);
            emit_cast_slow(TID_I64, t);
            out.type_id = t;
            return true;
        }
        if (h == bh("__builtin_parity") || h == bh("__builtin_parityl") || h == bh("__builtin_parityll")) {
            gen_arg_as(l ? TID_U64 : TID_U32, depth);
            close_args();
            for (int s = 32; s >= 8; s >>= 1) { a.mov_rr64(RCX, RAX); a.shr_i64(RCX, (uint8_t)s); a.xor_rr64(RAX, RCX); }
            emit_insn(2, 0xC084); // test %al, %al: the flag is the parity of the lowest byte
            a.setcc(CC_NP, RAX);
            return true;
        }
        if (h == bh("__builtin_popcountl")) {
            gen_arg_as(TID_U64, depth);
            close_args();
            a.popcnt64(RAX, RAX);
            return true;
        }
        if (h == bh("__builtin_clrsb") || h == bh("__builtin_clrsbl") || h == bh("__builtin_clrsbll")) {
            gen_arg_as(l ? TID_I64 : TID_I32, depth);
            close_args();
            a.mov_rr64(RCX, RAX); // equal leading bits: clz((x ^ x >> 63) * 2 + 1)
            a.sar_i64(RCX, 63);
            a.xor_rr64(RAX, RCX);
            a.shl_i64(RAX, 1);
            a.or_ri64(RAX, 1);
            a.bsr64(RCX, RAX);
            a.mov_ri32(RAX, l ? 63 : 31);
            a.sub_rr64(RAX, RCX);
            return true;
        }
        if (h == bh("__builtin_bswap128")) {
            gen_arg_as(TID_U128, depth);
            close_args();
            a.mov_rm64(RCX, RAX, 0);
            a.mov_rm64(RAX, RAX, 8);
            a.bswap64(RAX);
            a.bswap64(RCX);
            int128_result(RAX, RCX);
            out.type_id = TID_U128;
            return true;
        }
        if (ends_with(nm, nl, "_overflow") || ends_with(nm, nl, "_overflow_p")) {
            const bool p = nm[nl - 1u] == 'p';
            // [s|u](add|sub|mul)[l|ll]_overflow, or without the first letter for operands of any type
            uint32_t i = 0;
            uint32_t arg = UINT32_MAX;
            const bool sized = (nm[0] == 's' && nm[1] != 'u') || nm[0] == 'u' || (nm[0] == 's' && nm[1] == 's' && nm[2] == 'u');
            if (sized) i = 1;
            const char c = nm[i];
            const uint8_t op = c == 'a' ? TK_PLUS : c == 's' ? TK_MINUS : TK_STAR;
            if (sized) arg = nm[i + 3u] == 'l' ? (nm[0] == 'u' ? TID_U64 : TID_I64) : (nm[0] == 'u' ? TID_U32 : TID_I32);
            out = gen_overflow_builtin(op, arg, p, depth);
            return true;
        }
        return false;
    }

    // Reads the target of an atomic builtin: its address is left in RAX. Returns the type of the object.
    __device__ __noinline__ uint32_t gen_atomic_ptr(int depth) {
        const uint32_t t = gen_arg_as(UINT32_MAX, depth);
        if (ty(t).kind != TY_PTR) { set_err(ERR_OPERANDS); return TID_I32; }
        return ty(t).base;
    }
    // The builtins take numbers and pointers by value, and move other objects as integers of their size.
    __device__ uint32_t atomic_value_type(uint32_t obj) const {
        const TypeRec& t = ty(obj);
        if (ty_is_int(t) || t.kind == TY_PTR) return obj;
        return t.size == 1 ? TID_U8 : t.size == 2 ? TID_U16 : t.size == 4 ? TID_U32 : t.size == 8 ? TID_U64 : UINT32_MAX;
    }
    // An instruction `op r, (base)` for objects of 1, 2, 4 or 8 bytes; op is the 8-bit form.
    __device__ void emit_sized_mem(uint32_t size, uint32_t op, uint8_t reg, uint8_t base, bool lock) {
        if (size == 2) emit_insn(1, 0x66);
        emit_op_rm(0, size == 8, size == 1 ? op : op + 1u, reg, base, 0, size == 1, lock);
    }
    __device__ void skip_orders() { // memory orders are constants without side effects as a rule, and x86 needs none but the strongest
        while (cur.kind() != TK_RPAREN && cur.pos < cur.end) { const uint32_t p = cur.pos; gen_assign(0); cur.match(TK_COMMA); if (cur.pos == p) break; }
        close_args();
    }

    // Atomic `*R10 op= RAX`; leaves the old or the new value in RAX.
    __device__ __noinline__ void emit_atomic_op(uint8_t op, uint32_t vt, bool want_new) {
        const uint32_t size = ty(vt).size;
        if (op == TK_PLUS || op == TK_MINUS) {
            if (op == TK_MINUS) a.neg64(RAX);
            a.mov_rr64(R11, RAX);
            emit_sized_mem(size, 0x0FC0, RAX, R10, true); // lock xadd
            if (want_new) a.add_rr64(RAX, R11);
        } else {
            a.mov_rr64(R11, RAX);
            if (size == 8) a.mov_rm64(RAX, R10, 0); else emit_load(size == 1 ? TID_U8 : size == 2 ? TID_U16 : TID_U32, R10, 0);
            const uint32_t loop = a.pos;
            a.mov_rr64(RDX, RAX);
            if (op == TK_AMP || op == TK_BANG) a.and_rr64(RDX, R11);
            else if (op == TK_PIPE) a.or_rr64(RDX, R11);
            else a.xor_rr64(RDX, R11);
            if (op == TK_BANG) a.not64(RDX); // nand
            emit_sized_mem(size, 0x0FB0, RDX, R10, true); // lock cmpxchg
            a.patch_branch(a.jcc_rel32(CC_NE), loop);
            if (want_new) a.mov_rr64(RAX, RDX);
        }
        emit_cast_slow(TID_I64, vt);
    }
    __device__ static uint8_t atomic_op_named(const char* s, uint32_t n) {
        if (dev_streq_cstr(s, n, "add")) return TK_PLUS;
        if (dev_streq_cstr(s, n, "sub")) return TK_MINUS;
        if (dev_streq_cstr(s, n, "and")) return TK_AMP;
        if (dev_streq_cstr(s, n, "or")) return TK_PIPE;
        if (dev_streq_cstr(s, n, "xor")) return TK_CARET;
        if (dev_streq_cstr(s, n, "nand")) return TK_BANG;
        return TK_EOF;
    }
    // Compares *R10 with RAX and stores RDX if they are equal. The old value is in RAX and the result in RCX.
    __device__ void emit_cas(uint32_t size) {
        emit_sized_mem(size, 0x0FB0, RDX, R10, true);
        a.setcc(CC_E, RCX);
    }

    // `nm` is what follows `__sync_` or `__atomic_`; the cursor is after the `(`.
    __device__ __noinline__ bool gen_atomic_builtin(const char* nm, uint32_t nl, bool sync, int depth, ExprVal& out) {
        out = {TID_VOID, false, 0, 0};
        if (dev_streq_cstr(nm, nl, "synchronize") || dev_streq_cstr(nm, nl, "thread_fence") || dev_streq_cstr(nm, nl, "signal_fence")) {
            skip_orders();
            if (nm[1] != 'i') emit_insn(3, 0xF0AE0F); // mfence
            return true;
        }
        if (dev_streq_cstr(nm, nl, "always_lock_free") || dev_streq_cstr(nm, nl, "is_lock_free")) {
            gen_arg_as(TID_U64, depth);
            a.push(RAX);
            skip_orders();
            a.pop(RCX);
            // 1, 2, 4 or 8 bytes: x & (x - 1) is 0, and x - 1 below 8
            a.lea(RDX, RCX, -1);
            a.mov_rr64(RAX, RDX);
            a.and_rr64(RAX, RCX);
            a.and_ri64(RDX, -8);
            a.or_rr64(RAX, RDX);
            a.test_rr64(RAX, RAX);
            a.setcc(CC_E, RAX);
            out.type_id = TID_BOOL;
            return true;
        }
        // __sync_*_4 and the like name the size as well
        if (sync && nl > 2u && nm[nl - 2u] == '_' && nm[nl - 1u] >= '0' && nm[nl - 1u] <= '9') nl -= 2u;
        uint8_t op = TK_EOF;
        bool want_new = false;
        if (sync && nl > 10u && dev_streq(nm, 10, "fetch_and_", 10)) op = atomic_op_named(nm + 10, nl - 10u);
        else if (sync && ends_with(nm, nl, "_and_fetch")) { op = atomic_op_named(nm, nl - 10u); want_new = true; }
        else if (!sync && nl > 6u && dev_streq(nm, 6, "fetch_", 6)) op = atomic_op_named(nm + 6, nl - 6u);
        else if (!sync && ends_with(nm, nl, "_fetch")) { op = atomic_op_named(nm, nl - 6u); want_new = true; }
        const bool is_load = dev_streq_cstr(nm, nl, "load") || dev_streq_cstr(nm, nl, "load_n"), is_store = dev_streq_cstr(nm, nl, "store") || dev_streq_cstr(nm, nl, "store_n");
        const bool is_xchg = dev_streq_cstr(nm, nl, "exchange") || dev_streq_cstr(nm, nl, "exchange_n");
        const bool is_cas = dev_streq_cstr(nm, nl, "compare_exchange") || dev_streq_cstr(nm, nl, "compare_exchange_n");
        const bool by_ref = !sync && (is_load || is_store || is_xchg || is_cas) && !(nm[nl - 2u] == '_' && nm[nl - 1u] == 'n');
        const bool sync_xchg = sync && dev_streq_cstr(nm, nl, "lock_test_and_set"), sync_release = sync && dev_streq_cstr(nm, nl, "lock_release");
        const bool sync_bool = sync && dev_streq_cstr(nm, nl, "bool_compare_and_swap"), sync_val = sync && dev_streq_cstr(nm, nl, "val_compare_and_swap");
        const bool tas = !sync && dev_streq_cstr(nm, nl, "test_and_set"), clear = !sync && dev_streq_cstr(nm, nl, "clear");
        if (op == TK_EOF && !(sync ? sync_xchg || sync_release || sync_bool || sync_val : is_load || is_store || is_xchg || is_cas || tas || clear)) return false;

        uint32_t obj = gen_atomic_ptr(depth);
        const int32_t ptr = alloc_stack(8, 8);
        a.mov_mr64(RBP, ptr, RAX);
        if (tas || clear) {
            skip_orders();
            a.mov_rm64(R10, RBP, ptr);
            a.mov_ri32(RAX, tas ? 1 : 0);
            emit_sized_mem(1, 0x86, RAX, R10, false); // xchg
            if (!tas) return true;
            a.movzx_rr8(RAX, RAX);
            out.type_id = TID_BOOL;
            return true;
        }
        const uint32_t vt = atomic_value_type(obj);
        if (vt == UINT32_MAX) { // libatomic takes objects of any size
            if (!by_ref) { set_err(ERR_BUILTIN); return true; }
            return gen_libatomic_call(is_load ? "__atomic_load" : is_store ? "__atomic_store" : is_xchg ? "__atomic_exchange" : "__atomic_compare_exchange",
                                      ty(obj).size, ptr, is_xchg || is_cas ? 2 : 1, is_cas, depth, out);
        }
        const uint32_t size = ty(vt).size;
        if (op != TK_EOF) {
            // Pointers count in bytes here.
            gen_arg_as(ty(vt).kind == TY_PTR ? TID_I64 : vt, depth);
            const int32_t v = keep_value(TID_U64);
            skip_orders();
            a.mov_rm64(R10, RBP, ptr);
            a.mov_rm64(RAX, RBP, v);
            emit_atomic_op(op, vt, want_new);
            out.type_id = vt;
            return true;
        }
        if (by_ref) {
            // Pointers to the operand, the expected value and the result
            int32_t p[2] = {0, 0};
            const int n = (is_xchg || is_cas) ? 2 : 1;
            for (int k = 0; k < n; k++) { gen_arg_as(UINT32_MAX, depth); p[k] = alloc_stack(8, 8); a.mov_mr64(RBP, p[k], RAX); }
            skip_orders();
            a.mov_rm64(R10, RBP, ptr);
            a.mov_rm64(R11, RBP, p[0]);
            if (is_load) { emit_load(vt, R10, 0); emit_store(vt, R11, 0); return true; }
            if (is_cas) {
                a.mov_rm64(RCX, RBP, p[1]);
                emit_load(vt, RCX, 0);
                a.mov_rr64(RDX, RAX);
                emit_cas_expected(vt);
                out.type_id = TID_BOOL;
                return true;
            }
            emit_load(vt, R11, 0);
            emit_sized_mem(size, 0x86, RAX, R10, false); // xchg, which locks by itself
            if (is_xchg) { a.mov_rm64(R11, RBP, p[1]); emit_store(vt, R11, 0); }
            return true;
        }
        if (is_load) {
            skip_orders();
            a.mov_rm64(R10, RBP, ptr);
            emit_load(vt, R10, 0);
            out.type_id = vt;
            return true;
        }
        if (is_cas) { // (ptr, expected pointer, desired, weak, success, failure)
            gen_arg_as(UINT32_MAX, depth);
            const int32_t e = keep_value(TID_U64);
            gen_arg_as(vt, depth);
            const int32_t d = keep_value(TID_U64);
            skip_orders();
            a.mov_rm64(R10, RBP, ptr);
            a.mov_rm64(R11, RBP, e);
            a.mov_rm64(RDX, RBP, d);
            emit_cas_expected(vt);
            out.type_id = TID_BOOL;
            return true;
        }
        if (sync_release) {
            skip_orders();
            a.mov_rm64(R10, RBP, ptr);
            a.xor_rr32(RAX, RAX);
            emit_store(vt, R10, 0);
            return true;
        }
        gen_arg_as(vt, depth);
        const int32_t v1 = keep_value(TID_U64);
        if (sync_bool || sync_val) {
            gen_arg_as(vt, depth);
            const int32_t v2 = keep_value(TID_U64);
            skip_orders();
            a.mov_rm64(R10, RBP, ptr);
            a.mov_rm64(RAX, RBP, v1);
            a.mov_rm64(RDX, RBP, v2);
            emit_cas(size);
            if (sync_bool) { a.mov_rr64(RAX, RCX); out.type_id = TID_BOOL; }
            else { emit_cast_slow(TID_I64, vt); out.type_id = vt; }
            return true;
        }
        skip_orders(); // store_n, exchange_n, __sync_lock_test_and_set
        a.mov_rm64(R10, RBP, ptr);
        a.mov_rm64(RAX, RBP, v1);
        emit_sized_mem(size, 0x86, RAX, R10, false);
        if (is_store) return true;
        emit_cast_slow(TID_I64, vt);
        out.type_id = vt;
        return true;
    }
    // compare_exchange of *R10 with *R11 and RDX; writes the value found to *R11 if they differ.
    __device__ void emit_cas_expected(uint32_t vt) {
        emit_load(vt, R11, 0);
        emit_cas(ty(vt).size);
        a.test_rr64(RCX, RCX);
        const uint32_t j = a.jcc_rel32(CC_NE);
        emit_store(vt, R11, 0);
        a.patch_branch(j, a.pos);
        a.mov_rr64(RAX, RCX);
    }
    // __atomic_load(size, ptr, ret, order) and the like, for `n` pointers after the first
    __device__ __noinline__ bool gen_libatomic_call(const char* fn, uint32_t size, int32_t ptr, int n, bool cas, int depth, ExprVal& out) {
        int32_t p[2] = {0, 0};
        for (int k = 0; k < n; k++) { gen_arg_as(UINT32_MAX, depth); p[k] = keep_value(TID_U64); }
        skip_orders();
        a.mov_ri64(RDI, size);
        a.mov_rm64(RSI, RBP, ptr);
        a.mov_rm64(RDX, RBP, p[0]);
        a.mov_ri32(R8, 5);
        a.mov_ri32(R9, 5);
        if (n == 2) a.mov_rm64(RCX, RBP, p[1]); else a.mov_ri32(RCX, 5);
        emit_libcall(fn);
        if (cas) { a.movzx_rr8(RAX, RAX); out.type_id = TID_BOOL; }
        return true;
    }

    // A call of `nm`, which is not declared. False if it is no builtin; a `__builtin_` name that
    // nobody knows is an error, since it can't be a function either. The cursor is at the `(`.
    __device__ __noinline__ bool gen_named_builtin(uint64_t h, const char* nm, uint32_t nl, int depth, ExprVal& out) {
        const bool builtin = nl > 10u && dev_streq(nm, 10, "__builtin_", 10);
        const bool sync = nl > 7u && dev_streq(nm, 7, "__sync_", 7), atomic = nl > 9u && dev_streq(nm, 9, "__atomic_", 9);
        if (!builtin && !sync && !atomic) return false;
        const uint32_t open = cur.pos;
        out = {TID_I32, false, 0, 0};
        if (!builtin) {
            cur.pos++;
            if (gen_atomic_builtin(nm + (sync ? 7 : 9), nl - (sync ? 7u : 9u), sync, depth, out)) return true;
            cur.pos = open;
            set_err(ERR_BUILTIN);
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            return true;
        }
        const char* s = nm + 10;
        const uint32_t sl = nl - 10u;
        cur.pos++;
        if (gen_float_builtin(h, s, sl, depth, out) || gen_int_builtin(h, s, sl, depth, out)) return true;
        if (h == bh("__builtin_assume_aligned")) {
            const uint32_t t = gen_arg_as(UINT32_MAX, depth);
            const int32_t v = keep_value(t);
            skip_orders();
            reload_value(t, v);
            out.type_id = TID_VOIDPTR;
            return true;
        }
        if (h == bh("__builtin_expect_with_probability")) {
            gen_arg_as(TID_I64, depth);
            const int32_t v = keep_value(TID_I64);
            skip_orders();
            reload_value(TID_I64, v);
            out.type_id = TID_I64;
            return true;
        }
        if (h == bh("__builtin_classify_type")) {
            const uint32_t code = a.pos, rel = a.num_relocs;
            const TypeRec& t = ty(gen_arg_as(UINT32_MAX, depth));
            a.pos = code; a.num_relocs = rel;
            close_args();
            a.mov_ri32(RAX, t.kind == TY_VOID ? 0 : t.kind == TY_PTR ? 5 : (ty_is_float(t) || t.kind == TY_F80 || t.kind == TY_F128) ? 8 : t.kind == TY_COMPLEX ? 9 :
                            t.kind == TY_STRUCT ? 12 : t.kind == TY_UNION ? 13 : t.kind == TY_VECTOR ? 19 : 1);
            return true;
        }
        if (h == bh("__builtin_ia32_emms")) { close_args(); emit_insn(2, 0x770F); out.type_id = TID_VOID; return true; }
        if (h == bh("__builtin_ia32_pause")) { close_args(); emit_insn(2, 0x90F3); out.type_id = TID_VOID; return true; }
        if (h == bh("__builtin_ia32_mfence")) { close_args(); emit_insn(3, 0xF0AE0F); out.type_id = TID_VOID; return true; }
        if (h == bh("__builtin_ia32_lfence")) { close_args(); emit_insn(3, 0xE8AE0F); out.type_id = TID_VOID; return true; }
        if (h == bh("__builtin_ia32_sfence")) { close_args(); emit_insn(3, 0xF8AE0F); out.type_id = TID_VOID; return true; }
        if (h == bh("__builtin_ia32_rdtsc")) {
            close_args();
            emit_insn(2, 0x310F);
            a.shl_i64(RDX, 32);
            a.or_rr64(RAX, RDX);
            out.type_id = TID_U64;
            return true;
        }
        if (gen_vector_builtin(h, s, sl, depth, out)) return true;
        if (sl > 5u && dev_streq_cstr(s, 5u, "ia32_") && gen_ia32_builtin(s + 5, sl - 5u, depth, out)) return true;
        cur.pos = open;
        if (gen_library_builtin(s, sl, depth, out)) return true;
        set_err(ERR_BUILTIN);
        cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        return true;
    }

    // ---- _Atomic objects ----
    // Stores the value in RAX or XMM0 to the object at RCX; the value stays where it is.
    __device__ __noinline__ void emit_atomic_store(uint32_t tid) {
        const TypeRec& t = ty(tid);
        const uint32_t vt = atomic_value_type(tid);
        if (vt == UINT32_MAX) { set_err(ERR_BUILTIN); return; }
        a.mov_rr64(R10, RCX);
        const int32_t s = keep_value(tid);
        a.mov_rm64(RAX, RBP, s);
        emit_sized_mem(t.size, 0x86, RAX, R10, false); // xchg
        reload_value(tid, s);
        a.mov_rr64(RCX, R10);
    }
    // Atomic `x op= y`, `x++` and the like. The address of x is in RCX and y in RAX or XMM0, or, if
    // `step`, the address is in RAX and y is 1. Leaves the new or the old value.
    __device__ __noinline__ ExprVal emit_atomic_update(uint32_t tid, uint8_t op, uint32_t rtid, bool step, bool want_new) {
        const TypeRec& t = ty(tid);
        const ExprVal res = {tid, false, 0, 0};
        const uint32_t vt = atomic_value_type(tid);
        if (vt == UINT32_MAX || ty_is_agg(t)) { set_err(ERR_BUILTIN); return res; }
        if (step) { a.mov_rr64(RCX, RAX); a.mov_ri32(RAX, 1); }
        const int32_t p = alloc_stack(8, 8), rhs = alloc_stack(ty(rtid).size > 8u ? ty(rtid).size : 8u, 16);
        a.mov_mr64(RBP, p, RCX);
        if (ty_is_agg(ty(rtid)) || ty_is_float(ty(rtid))) emit_store(rtid, RBP, rhs); else a.mov_mr64(RBP, rhs, RAX);
        // Any operator: compute from the value read, and start over if the object changed meanwhile.
        const int32_t old = alloc_stack(8, 8), neu = alloc_stack(8, 8);
        a.mov_rm64(R10, RBP, p);
        emit_load(vt, R10, 0);
        const uint32_t loop = a.pos;
        a.mov_mr64(RBP, old, RAX);
        emit_load(tid, RBP, old);
        const bool l_fp = ty_is_float(t);
        const int32_t lhs = l_fp ? keep_value(tid) : old;
        if (l_fp) emit_load(tid, RBP, lhs);
        reload_value(rtid, rhs);
        if (l_fp) { a.movsd_xm(XMM1, RBP, lhs); } else { a.mov_rr64(R11, RAX); emit_load_int_to_rcx(tid, old); a.mov_rr64(RAX, R11); }
        emit_cast(emit_binary_op(op, tid, rtid), tid);
        if (l_fp) emit_store(tid, RBP, neu); else a.mov_mr64(RBP, neu, RAX);
        a.mov_rm64(R10, RBP, p);
        a.mov_rm64(RDX, RBP, neu);
        a.mov_rm64(RAX, RBP, old);
        emit_sized_mem(t.size, 0x0FB0, RDX, R10, true); // lock cmpxchg
        a.patch_branch(a.jcc_rel32(CC_NE), loop);
        emit_load(tid, RBP, want_new ? neu : old);
        return res;
    }
    __device__ __forceinline__ void emit_load_int_to_rcx(uint32_t tid, int32_t slot) { emit_load(tid, RBP, slot); a.mov_rr64(RCX, RAX); }
