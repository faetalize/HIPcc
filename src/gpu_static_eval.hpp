#pragma once
// Evaluates initializers of objects with static storage: integers, floating point numbers, and
// addresses with an offset (C99 6.6p7-9). Included by gpu_decl_pass.hpp.

struct StaticVal {
    uint32_t tid;    // type of the value, or of the object if lval
    bool     lval;   // an object at the address below; it has no value here, but `&`, `[]` and `.` work on it
    bool     has_sym;
    uint8_t  tkind;  // REL_*: what `target` is
    uint32_t target;
    int64_t  i;      // integer, or address: an offset from the symbol if has_sym
    double   f;
    uint64_t hi;     // upper half of a 128-bit integer
    F80      x;      // a long double
};

// What `&&label` is worth, see gen_computed_goto(). Never null, and differences fit in an int.
__device__ __forceinline__ uint32_t tu_label_value(uint64_t name_hash) {
    return ((uint32_t)(name_hash ^ (name_hash >> 32)) & 0x3FFFFFFFu) | 0x40000000u;
}

struct StaticEval {
    TokCursor&               cur;
    TuEnv&                   env;
    const LocalTypedefTable* ltabs;
    bool                     failed;
    bool                     in_function = false; // variables count too, as long as their value is known (LocalVar::known_kind)
    uint32_t                 through = 0;         // how many constant variables led here

    __device__ StaticVal fail() { failed = true; return integer(0, TID_I32); }
    __device__ StaticVal integer(int64_t v, uint32_t tid) const { return {tid, false, false, 0, 0, v, 0.0}; }
    __device__ const TypeRec& type(uint32_t tid) const { return env.types[tid]; }
    __device__ bool is_ptr(const StaticVal& v) const { return type(v.tid).kind == TY_PTR; }

    __device__ static uint32_t type_of_ct(uint8_t ct) {
        static constexpr uint32_t types[4] = {TID_I32, TID_U32, TID_I64, TID_U64};
        return types[ct & 3u];
    }

    // Arrays and functions become pointers. Any other object would have to be read, which is not constant.
    __device__ StaticVal value(StaticVal v) {
        const uint8_t k = type(v.tid).kind;
        if (v.lval && v.has_sym && k == TY_VOID) { v.tid = TID_VOIDPTR; v.lval = false; return v; } // a function
        if (k == TY_ARRAY || k == TY_FUNC) { v.tid = ty_decay(env, v.tid); v.lval = false; return v; }
        return v.lval ? read_variable(v) : v;
    }
    // Apart from value(), which is part of every level of the recursion: one more StaticVal there, and a file of Linux runs out of stack
    __device__ __noinline__ StaticVal read_variable(const StaticVal& v) {
        StaticVal c;
        return constant_variable(v, c) ? c : fail();
    }

    // GNU C and clang: the value of a `const` number whose initializer is constant. For variables of a file, the initializer is
    // evaluated again, because others may be writing the data at the same time. Names in it mean the same everywhere in the file.
    // Static variables of a function are done one after the other, so their value is in the data.
    __device__ __noinline__ bool constant_variable(const StaticVal& v, StaticVal& out) {
        if (in_function || !v.has_sym || v.tkind != REL_SYM || v.i != 0 || v.target >= env.max_syms || through >= 16u) return false;
        const SymRec& s = env.syms[v.target];
        if (s.kind != SYM_VAR || s.body_end == 0u || s.type_id != v.tid) return false;
        if (s.body_end == VALUE_IN_DATA) {
            const TypeRec& t = type(v.tid);
            uint64_t bits = 0u;
            if (t.size > 8u || (uint64_t)s.val + t.size > env.data_cap) return false;
            for (uint32_t b = 0; b < t.size; b++) bits |= (uint64_t)env.data[s.val + b] << (b * 8u);
            out = integer(0, v.tid);
            if (t.kind == TY_F32) { const uint32_t low = (uint32_t)bits; float f; memcpy(&f, &low, 4); out.f = f; }
            else if (t.kind == TY_F64) memcpy(&out.f, &bits, 8);
            else out = convert(integer((int64_t)bits, TID_U64), v.tid);
            return true;
        }
        TokCursor c{cur.ts, s.body_start, s.body_end, cur.dscr};
        StaticEval ev{c, env, nullptr, false, false, through + 1u};
        out = ev.convert(ev.ternary(0), v.tid);
        return !ev.failed && !out.has_sym && (c.pos == c.end || c.kind() == TK_COMMA || c.kind() == TK_SEMI);
    }

    __device__ static f80::u128 bits128(const StaticVal& v) { return ((f80::u128)v.hi << 64) | (uint64_t)v.i; }
    __device__ StaticVal int128(f80::u128 b, uint32_t tid) const {
        StaticVal v = integer((int64_t)(uint64_t)b, tid);
        v.hi = (uint64_t)(b >> 64);
        return v;
    }
    __device__ StaticVal ldouble(F80 x) const { StaticVal v = integer(0, TID_F80); v.x = x; return v; }

    // Conversions from or to long double and 128-bit integers.
    __device__ __noinline__ StaticVal convert_wide(const StaticVal& v, uint32_t tid) {
        const TypeRec& from = type(v.tid);
        const TypeRec& to = type(tid);
        if (from.kind == TY_F128) return (v.tid == tid) ? v : fail(); // kept as bits, there is no arithmetic
        if (to.kind == TY_F128) {
            const StaticVal w = convert(v, TID_F80);
            const f80::Parts p = f80::unpack(w.x);
            if (failed || p.inf || p.nan || p.exp < -16382) return fail();
            const uint64_t frac = p.man << 1; // without the leading bit
            const uint64_t top = ((uint64_t)p.neg << 63) | (p.zero ? 0ull : ((uint64_t)(p.exp + 16383) << 48) | (frac >> 16));
            return int128(((f80::u128)top << 64) | (p.zero ? 0ull : frac << 48), tid);
        }
        if (v.has_sym || !(ty_is_arith(from) || from.kind == TY_PTR) || !(ty_is_arith(to) || to.kind == TY_PTR)) return fail();
        const bool from_fp = from.kind == TY_F80 || ty_is_float(from);
        f80::u128 b = 0;
        F80 x{};
        bool neg = false;
        if (from_fp) {
            x = from.kind == TY_F80 ? v.x : f80::from_double(v.f);
        } else { // an integer, extended to 128 bits
            b = ty_is_int128(from) ? bits128(v) : (from.is_unsigned ? (f80::u128)(uint64_t)v.i : (f80::u128)(__int128)v.i);
            neg = !from.is_unsigned && (b >> 127) != 0;
        }
        if (to.kind == TY_BOOL) return integer(from_fp ? !f80::is_zero(x) : b != 0, tid);
        if (to.kind == TY_F80 || ty_is_float(to)) {
            StaticVal r = integer(0, tid);
            if (!from_fp) {
                f80::u128 m = neg ? (f80::u128)0 - b : b;
                if (to.kind != TY_F80) { // keeps "a bit more" in the last bit, so that rounding twice does no harm
                    int s = 0;
                    while (m >> (64 + s)) s++;
                    m = ((m >> s) | ((m & (((f80::u128)1 << s) - 1)) != 0)) << s;
                }
                x = f80::from_u128(neg, m);
            }
            if (to.kind == TY_F80) r.x = x;
            else r.f = (to.kind == TY_F32) ? (double)f80::to_float(x) : f80::to_double(x);
            return r;
        }
        if (from_fp) {
            b = f80::magnitude(x);
            if (x.se >> 15) b = (f80::u128)0 - b;
        }
        if (ty_is_int128(to)) return int128(b, tid);
        return convert(integer((int64_t)(uint64_t)b, TID_I64), tid);
    }

    __device__ StaticVal convert(StaticVal v, uint32_t tid) {
        v = value(v);
        const TypeRec& to = type(tid);
        if (to.kind != TY_VOID && (ty_is_wide(to) || ty_is_wide(type(v.tid)))) return convert_wide(v, tid);
        const bool from_f = ty_is_float(type(v.tid));
        if (to.kind == TY_VOID) { v.tid = tid; return v; }
        if (ty_is_float(to)) {
            if (v.has_sym) return fail();
            if (!from_f) v.f = (type(v.tid).size == 8 && type(v.tid).is_unsigned) ? (double)(uint64_t)v.i : (double)v.i;
            if (to.kind == TY_F32) v.f = (double)(float)v.f;
            v.tid = tid;
            return v;
        }
        if (to.kind == TY_BOOL) return integer(from_f ? v.f != 0.0 : (v.has_sym || v.i != 0), tid);
        if (!ty_is_int(to) && to.kind != TY_PTR) return (v.tid == tid) ? v : fail();
        if (from_f) v.i = (to.is_unsigned && to.size == 8 && v.f >= 9223372036854775808.0) ? (int64_t)(uint64_t)v.f : (int64_t)v.f;
        v.f = 0.0;
        v.tid = tid;
        if (v.has_sym) {
            if (to.size < 4) return fail();
            return v;
        }
        if (to.size == 1) v.i = to.is_unsigned ? (int64_t)(uint8_t)v.i : (int64_t)(int8_t)v.i;
        else if (to.size == 2) v.i = to.is_unsigned ? (int64_t)(uint16_t)v.i : (int64_t)(int16_t)v.i;
        else if (to.size == 4) v.i = to.is_unsigned ? (int64_t)(uint32_t)v.i : (int64_t)(int32_t)v.i;
        return v;
    }

    __device__ uint32_t pointee_size(uint32_t ptr_tid) {
        const uint32_t base = type(ptr_tid).base;
        ensure_type_complete(env, cur.ts, base, cur.dscr, 0);
        const TypeRec& t = type(base);
        return (t.kind == TY_VOID || t.kind == TY_FUNC) ? 1u : t.size; // GNU C counts these in bytes
    }

    __device__ StaticVal deref(StaticVal v) {
        v = value(v);
        if (!is_ptr(v)) return fail();
        v.tid = type(v.tid).base;
        v.lval = true;
        return v;
    }

    __device__ StaticVal member(StaticVal v) {
        if (!v.lval || cur.kind() != TK_IDENT) return fail();
        ensure_type_complete(env, cur.ts, v.tid, cur.dscr, 0);
        FieldRec f{}; uint32_t ex = 0;
        if (!tu_find_field(env, cur.ts->d_src, v.tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex) || f.bit_width != 0) return fail();
        cur.pos++;
        v.i += (int64_t)(f.offset + ex);
        v.tid = f.type_id;
        return v;
    }

    __device__ __noinline__ StaticVal compound_literal(uint32_t tid, int depth) {
        if (type(tid).kind == TY_ARRAY && !type(tid).is_complete) {
            const uint32_t n = count_init_array_len(cur, env, type(tid).base);
            tid = tu_make_array(env, type(tid).base, n, true);
        }
        ensure_type_complete(env, cur.ts, tid, cur.dscr, 0);
        const TypeRec& t = type(tid);
        if (ty_is_scalar(t)) {
            cur.pos++;
            StaticVal v = convert(ternary(depth + 1), tid);
            cur.match(TK_COMMA);
            return cur.match(TK_RBRACE) ? v : fail();
        }
        const uint32_t size = t.size ? t.size : 1u;
        const uint32_t off = tu_alloc_data(env, size, t.align ? t.align : 8u);
        for (uint32_t b = 0; b < size && off + b < env.data_cap; b++) env.data[off + b] = 0;
        emit_global_init(cur, env, off, tid, depth + 1, SEC_DATA, ltabs);
        return {tid, true, true, REL_DATA, off, 0, 0.0};
    }

    __device__ __noinline__ StaticVal primary(int depth) {
        const uint8_t k = cur.kind();
        if (k == TK_INT) {
            const uint64_t v = cur.tok_val();
            const uint32_t tid = type_of_ct(ConstEval::ce_int_lit_ct(v, cur.tok_flags()));
            cur.pos++;
            return integer((int64_t)v, tid);
        }
        if (k == TK_FLOAT && (cur.tok_flags() & TF_LDOUBLE)) {
            const StaticVal v = ldouble(f80::parse(cur.tok_str(), cur.tok_len()));
            cur.pos++;
            return v;
        }
        if (k == TK_FLOAT) {
            StaticVal v = integer(0, (cur.tok_flags() & TF_FLOAT32) ? TID_F32 : TID_F64);
            const uint64_t bits = cur.tok_val();
            memcpy(&v.f, &bits, 8);
            if (v.tid == TID_F32) v.f = (double)(float)v.f;
            cur.pos++;
            return v;
        }
        if (k == TK_STR) {
            uint32_t len = 0;
            uint32_t elem = TID_I8;
            const uint32_t off = emit_string_to_rodata(cur, env, len, elem);
            return {elem == TID_I8 ? (uint32_t)TID_CHARPTR : tu_make_ptr(env, elem), false, true, REL_RODATA, off, 0, 0.0};
        }
        if (k == TK_IDENT) {
            int32_t sid = -1;
            if (ltabs) {
                const int32_t li = ltabs->find_local_var(cur.ts->d_src, cur.tok_val(), cur.tok_str(), cur.tok_len());
                if (li >= 0) {
                    const LocalVar& lv = ltabs->locals[li];
                    if (lv.kind == 3) { cur.pos++; return integer(lv.enum_val, type_of_ct(ConstEval::ce_enum_ct(lv.enum_val, lv.type_id))); }
                    if (in_function && lv.kind == 0 && (lv.known_kind == 1 || lv.known_kind == 2)) {
                        const uint8_t to = type(lv.type_id).kind;
                        if (lv.known_kind == 1 ? !(ty_is_int(type(lv.type_id)) || to == TY_PTR) : to != TY_PTR) return fail();
                        cur.pos++;
                        if (lv.known_kind == 1) return integer(lv.enum_val, lv.type_id);
                        return {lv.type_id, false, true, REL_SYM, (uint32_t)lv.known_sym_id, lv.enum_val, 0.0};
                    }
                    if (lv.kind != 1) return fail();
                    sid = lv.rbp_off;
                }
            }
            if (sid < 0) sid = tu_find_sym(env, cur.ts->d_src, env.sym_hash, cur.tok_val(), cur.tok_str(), cur.tok_len());
            if (sid < 0) {
                const LocalNames* ln = LocalNames::of(cur);
                if (!ln || !is_func_name(cur.tok_val(), cur.tok_str(), cur.tok_len())) return fail();
                cur.pos++;
                return {TID_CHARPTR, false, true, REL_RODATA, tu_func_name(env, cur.ts->d_src, *ln->func_sym), 0, 0.0};
            }
            const SymRec& s = env.syms[sid];
            if (s.kind == SYM_ENUMVAL) { cur.pos++; return integer(s.val, type_of_ct(ConstEval::ce_enum_ct(s.val, s.type_id))); }
            if (s.kind == SYM_FUNC && cur.kind(1) == TK_LPAREN) return delegate(); // a helper that returns a constant
            if ((s.kind != SYM_VAR && s.kind != SYM_FUNC) || s.is_tls) return fail(); // each thread has its own address
            cur.pos++;
            // The type of a function is parsed on demand, maybe by another core right now. Its address is all that counts here.
            const uint32_t tid = s.kind == SYM_FUNC ? (uint32_t)TID_VOID : s.type_id;
            if (tid >= env.max_types) return fail();
            return {tid, true, true, REL_SYM, (uint32_t)sid, 0, 0.0};
        }
        if (k == TK_LPAREN) {
            cur.pos++;
            StaticVal v = ternary(depth + 1);
            return cur.match(TK_RPAREN) ? v : fail();
        }
        if (k == TK_GENERIC || k == TK_BUILTIN_CHOOSE_EXPR) {
            uint32_t s, e;
            ExprTyper t{cur, env, ltabs, false};
            if (!t.chosen_arg(depth + 1, s, e)) return fail();
            const uint32_t after = t.cur.pos, end = cur.end;
            cur.pos = s;
            cur.end = e;
            const StaticVal v = ternary(depth + 1);
            if (cur.pos != e) failed = true;
            cur.pos = after;
            cur.end = end;
            return v;
        }
        return delegate();
    }

    // Integer constants that are no arithmetic: sizeof, __builtin_*, _Generic, character constants...
    __device__ __noinline__ StaticVal delegate() {
        const uint32_t start = cur.pos;
        ConstEval ev{cur, env, 0, ltabs};
        const int64_t v = ev.eval_primary();
        if (ev.failed || cur.pos == start) return fail();
        return integer(v, type_of_ct(ev.last_ct));
    }

    __device__ __noinline__ StaticVal postfix(int depth) {
        StaticVal v = primary(depth);
        while (!failed) {
            if (cur.match(TK_LBRACK)) {
                StaticVal idx = value(ternary(depth + 1));
                if (!cur.match(TK_RBRACK)) return fail();
                v = value(v);
                if (!is_ptr(v)) { const StaticVal t = v; v = idx; idx = t; } // 2[array]
                if (!is_ptr(v) || idx.has_sym || !ty_is_int(type(idx.tid))) return fail();
                v.i += idx.i * (int64_t)pointee_size(v.tid);
                v = deref(v);
            } else if (cur.match(TK_DOT)) {
                v = member(v);
            } else if (cur.match(TK_ARROW)) {
                v = member(deref(v));
            } else break;
        }
        return v;
    }

    __device__ __noinline__ StaticVal unary(int depth) {
        if (failed) return integer(0, TID_I32);
        if (gpu_stack_low(env.stack_bytes)) {
            tu_too_deep(env);
            return fail();
        }
        const uint8_t k = cur.kind();
        if (k == TK_EXTENSION) { cur.pos++; return unary(depth + 1); }
        if (k == TK_LPAREN) {
            TokCursor inner{cur.ts, cur.pos + 1u, cur.end, cur.dscr};
            if (is_type_start(inner, env, ltabs)) {
                const uint32_t tid = parse_type_name(inner, env, depth + 1, ltabs);
                if (!inner.match(TK_RPAREN)) return fail();
                cur.pos = inner.pos;
                if (cur.kind() != TK_LBRACE) return convert(unary(depth + 1), tid);
                StaticVal v = compound_literal(tid, depth);
                while (!failed && (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK)) {
                    if (cur.match(TK_DOT)) { v = member(v); continue; }
                    cur.pos++;
                    const StaticVal idx = value(ternary(depth + 1));
                    v = value(v);
                    if (!cur.match(TK_RBRACK) || !is_ptr(v) || idx.has_sym) return fail();
                    v.i += idx.i * (int64_t)pointee_size(v.tid);
                    v = deref(v);
                }
                return v;
            }
        }
        if (k == TK_AMP) {
            cur.pos++;
            StaticVal v = unary(depth + 1);
            if (!v.lval) return (v.has_sym && v.tkind == REL_RODATA) ? v : fail(); // &"abc"
            v.tid = tu_make_ptr(env, v.tid);
            v.lval = false;
            return v;
        }
        if (k == TK_LAND && ltabs && cur.kind(1) == TK_IDENT) { // the value of a label
            cur.pos++;
            const uint32_t v = tu_label_value(cur.tok_val());
            cur.pos++;
            return integer(v, TID_VOIDPTR);
        }
        if (k == TK_STAR) { cur.pos++; return deref(unary(depth + 1)); }
        if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
            cur.pos++;
            StaticVal v = value(unary(depth + 1));
            const TypeRec& t = type(v.tid);
            if (k == TK_BANG) return integer(!truth(v), TID_I32);
            if (t.kind == TY_F128) {
                if (k == TK_MINUS) v.hi ^= 1ull << 63;
                return k == TK_TILDE ? fail() : v;
            }
            if (t.kind == TY_F80) {
                if (k == TK_TILDE) return fail();
                return k == TK_MINUS ? ldouble(f80::neg(v.x)) : v;
            }
            if (ty_is_int128(t)) return k == TK_PLUS ? v : int128(k == TK_MINUS ? (f80::u128)0 - bits128(v) : ~bits128(v), v.tid);
            if (v.has_sym || is_ptr(v)) return fail();
            if (ty_is_float(t)) {
                if (k == TK_TILDE) return fail();
                if (k == TK_MINUS) v.f = -v.f;
                return v;
            }
            uint8_t ct = ConstEval::ce_type_ct(t);
            if (k != TK_PLUS) ConstEval::ce_apply_unary(k == TK_MINUS ? 31 : 32, v.i, ct);
            v.tid = type_of_ct(ct);
            return v;
        }
        return postfix(depth);
    }

    __device__ static uint8_t binary_op(uint8_t k, int& prec) { // numbers as in ConstEval::ce_apply_binary
        switch (k) {
            case TK_STAR:    prec = 10; return 2;
            case TK_SLASH:   prec = 10; return 3;
            case TK_PERCENT: prec = 10; return 4;
            case TK_PLUS:    prec = 9;  return 5;
            case TK_MINUS:   prec = 9;  return 6;
            case TK_SHL:     prec = 8;  return 7;
            case TK_SHR:     prec = 8;  return 8;
            case TK_LT:      prec = 7;  return 9;
            case TK_LE:      prec = 7;  return 10;
            case TK_GT:      prec = 7;  return 11;
            case TK_GE:      prec = 7;  return 12;
            case TK_EQ:      prec = 6;  return 13;
            case TK_NE:      prec = 6;  return 14;
            case TK_AMP:     prec = 5;  return 15;
            case TK_CARET:   prec = 4;  return 16;
            case TK_PIPE:    prec = 3;  return 17;
            case TK_LAND:    prec = 2;  return 18;
            case TK_LOR:     prec = 1;  return 19;
            default:         prec = 0;  return 0;
        }
    }

    __device__ bool truth(const StaticVal& v) const {
        if (type(v.tid).kind == TY_F80) return !f80::is_zero(v.x);
        if (ty_is_int128(type(v.tid))) return bits128(v) != 0;
        if (type(v.tid).kind == TY_F128) return (bits128(v) << 1) != 0;
        return ty_is_float(type(v.tid)) ? v.f != 0.0 : (v.has_sym || v.i != 0);
    }

    // Operators on long double or 128-bit integers.
    __device__ __noinline__ StaticVal apply_wide(uint8_t op, StaticVal l, StaticVal r) {
        if (type(l.tid).kind == TY_F128 || type(r.tid).kind == TY_F128) return fail();
        if (!ty_is_arith(type(l.tid)) || !ty_is_arith(type(r.tid))) return fail();
        if (op == 7 || op == 8) { // shifts
            if (type(l.tid).kind == TY_F80 || type(r.tid).kind == TY_F80 || ty_is_float(type(l.tid)) || ty_is_float(type(r.tid))) return fail();
            if (!ty_is_wide(type(l.tid))) { r.tid = TID_I64; return apply(op, l, r); }
            if (r.i < 0 || r.i > 127) return fail();
            const f80::u128 b = bits128(l);
            if (op == 7) return int128(b << (int)r.i, l.tid);
            return int128(type(l.tid).is_unsigned ? b >> (int)r.i : (f80::u128)((__int128)b >> (int)r.i), l.tid);
        }
        const uint32_t tid = ty_usual_arith(env, l.tid, r.tid);
        l = convert(l, tid);
        r = convert(r, tid);
        if (failed) return l;
        if (type(tid).kind == TY_F80) {
            const int c = f80::cmp(l.x, r.x);
            switch (op) {
                case 2:  return ldouble(f80::mul(l.x, r.x));
                case 3:  return ldouble(f80::div(l.x, r.x));
                case 5:  return ldouble(f80::add(l.x, r.x));
                case 6:  return ldouble(f80::sub(l.x, r.x));
                case 9:  return integer(c == -1, TID_I32);
                case 10: return integer(c == -1 || c == 0, TID_I32);
                case 11: return integer(c == 1, TID_I32);
                case 12: return integer(c == 1 || c == 0, TID_I32);
                case 13: return integer(c == 0, TID_I32);
                case 14: return integer(c != 0, TID_I32);
                default: return fail();
            }
        }
        const f80::u128 a = bits128(l), b = bits128(r);
        const bool u = type(tid).is_unsigned != 0;
        const bool less = u ? a < b : (__int128)a < (__int128)b;
        switch (op) {
            case 2: return int128(a * b, tid);
            case 3: case 4: {
                if (b == 0) return fail();
                const bool an = !u && (a >> 127) != 0, bn = !u && (b >> 127) != 0;
                const f80::u128 n = an ? (f80::u128)0 - a : a, d = bn ? (f80::u128)0 - b : b;
                f80::u128 q = 0, rem = 0;
                for (int k = 127; k >= 0; k--) {
                    const bool carry = (rem >> 127) != 0;
                    rem = (rem << 1) | ((n >> k) & 1);
                    if (carry || rem >= d) { rem -= d; q |= (f80::u128)1 << k; }
                }
                if (op == 3) return int128(an != bn ? (f80::u128)0 - q : q, tid);
                return int128(an ? (f80::u128)0 - rem : rem, tid);
            }
            case 5:  return int128(a + b, tid);
            case 6:  return int128(a - b, tid);
            case 9:  return integer(less, TID_I32);
            case 10: return integer(less || a == b, TID_I32);
            case 11: return integer(!less && a != b, TID_I32);
            case 12: return integer(!less, TID_I32);
            case 13: return integer(a == b, TID_I32);
            case 14: return integer(a != b, TID_I32);
            case 15: return int128(a & b, tid);
            case 16: return int128(a ^ b, tid);
            case 17: return int128(a | b, tid);
            default: return fail();
        }
    }

    __device__ __noinline__ StaticVal apply(uint8_t op, StaticVal l, StaticVal r) {
        if (op == 18) return integer(truth(l) && truth(r), TID_I32);
        if (op == 19) return integer(truth(l) || truth(r), TID_I32);
        if (ty_is_wide(type(l.tid)) || ty_is_wide(type(r.tid))) return apply_wide(op, l, r);
        const bool lf = ty_is_float(type(l.tid)), rf = ty_is_float(type(r.tid));
        if (lf || rf) {
            if (l.has_sym || r.has_sym) return fail();
            const uint32_t tid = ty_usual_arith(env, l.tid, r.tid);
            const double a = convert(l, tid).f, b = convert(r, tid).f;
            StaticVal v = integer(0, tid);
            switch (op) {
                case 2:  v.f = a * b; break;
                case 3:  v.f = a / b; break;
                case 5:  v.f = a + b; break;
                case 6:  v.f = a - b; break;
                case 9:  return integer(a < b, TID_I32);
                case 10: return integer(a <= b, TID_I32);
                case 11: return integer(a > b, TID_I32);
                case 12: return integer(a >= b, TID_I32);
                case 13: return integer(a == b, TID_I32);
                case 14: return integer(a != b, TID_I32);
                default: return fail();
            }
            if (tid == TID_F32) v.f = (double)(float)v.f;
            return v;
        }
        if (op == 5 && !is_ptr(l) && (is_ptr(r) || (r.has_sym && !l.has_sym))) { const StaticVal t = l; l = r; r = t; }
        if (is_ptr(l) && !is_ptr(r) && (op == 5 || op == 6)) {
            if (r.has_sym) return fail();
            const int64_t n = r.i * (int64_t)pointee_size(l.tid);
            l.i += (op == 5) ? n : -n;
            return l;
        }
        if (l.has_sym || r.has_sym) {
            const bool same = l.has_sym && r.has_sym && l.target == r.target && l.tkind == r.tkind;
            if (same && op == 6) {
                const int64_t n = l.i - r.i;
                if (!is_ptr(l)) return integer(n, l.tid);
                const uint32_t size = pointee_size(l.tid);
                return size ? integer(n / (int64_t)size, TID_I64) : fail();
            }
            if (op == 13 || op == 14) { // an object is never at address 0
                if (!same && l.has_sym == r.has_sym) return fail();
                return integer((same && l.i == r.i) == (op == 13), TID_I32);
            }
            if (!is_ptr(l) && (op == 5 || op == 6) && !r.has_sym) { l.i += (op == 5) ? r.i : -r.i; return l; } // (long)&x + 4
            return fail();
        }
        if (is_ptr(l) && is_ptr(r) && op == 6) {
            const uint32_t size = pointee_size(l.tid);
            return size ? integer((l.i - r.i) / (int64_t)size, TID_I64) : fail();
        }
        if (r.i == 0 && (op == 3 || op == 4)) return fail();
        uint8_t ct = ConstEval::ce_type_ct(type(l.tid));
        int64_t v = l.i;
        ConstEval::ce_apply_binary(op, v, ct, r.i, ConstEval::ce_type_ct(type(r.tid)));
        return integer(v, type_of_ct(ct));
    }

    __device__ __noinline__ StaticVal binary(int min_prec, int depth) {
        StaticVal l = unary(depth);
        while (!failed) {
            int prec = 0;
            const uint8_t op = binary_op(cur.kind(), prec);
            if (prec == 0 || prec < min_prec) break;
            cur.pos++;
            l = value(l);
            if ((op == 18 && !truth(l)) || (op == 19 && truth(l))) { // the right side need not be constant
                skip_to(prec);
                l = integer(op == 19, TID_I32);
                continue;
            }
            const StaticVal r = value(binary(prec + 1, depth + 1));
            if (!failed) l = apply(op, l, r);
        }
        return l;
    }

    // Skips an operand of && or ||, up to an operator that binds no tighter or the end of the expression.
    __device__ void skip_to(int prec) {
        while (cur.pos < cur.end) {
            const uint8_t k = cur.kind();
            if (k == TK_LPAREN) { cur.skip_balanced(TK_LPAREN, TK_RPAREN); continue; }
            if (k == TK_LBRACK) { cur.skip_balanced(TK_LBRACK, TK_RBRACK); continue; }
            if (k == TK_LBRACE) { cur.skip_balanced(TK_LBRACE, TK_RBRACE); continue; }
            if (k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE || k == TK_COMMA || k == TK_SEMI || k == TK_QUEST || k == TK_COLON || k == TK_EOF) return;
            if (k == TK_LAND || k == TK_LOR) { int p = 0; binary_op(k, p); if (p <= prec) return; }
            cur.pos++;
        }
    }

    __device__ void skip_side() { // of a `? :`
        uint32_t nested = 0;
        while (cur.pos < cur.end) {
            const uint8_t k = cur.kind();
            if (k == TK_LPAREN) { cur.skip_balanced(TK_LPAREN, TK_RPAREN); continue; }
            if (k == TK_LBRACK) { cur.skip_balanced(TK_LBRACK, TK_RBRACK); continue; }
            if (k == TK_LBRACE) { cur.skip_balanced(TK_LBRACE, TK_RBRACE); continue; }
            if (k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE || k == TK_COMMA || k == TK_SEMI || k == TK_EOF) return;
            if (k == TK_QUEST) nested++;
            if (k == TK_COLON) { if (nested == 0) return; nested--; }
            cur.pos++;
        }
    }

    __device__ __noinline__ StaticVal ternary(int depth) {
        StaticVal c = binary(1, depth);
        if (failed || !cur.match(TK_QUEST)) return c;
        c = value(c);
        const bool yes = truth(c);
        StaticVal v = c;
        // Only the side that counts has to be constant. The other one still has a say in the type
        // if it is a number.
        StaticVal other = integer(0, TID_VOID);
        auto dead = [&]() {
            const uint32_t s = cur.pos;
            other = value(ternary(depth + 1));
            const uint8_t k = cur.kind();
            if (failed || !(k == TK_COLON || k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE || k == TK_COMMA || k == TK_SEMI || k == TK_EOF)) {
                failed = false;
                other = integer(0, TID_VOID);
                cur.pos = s;
                skip_side();
            }
        };
        if (yes) { if (cur.kind() != TK_COLON) v = value(ternary(depth + 1)); }
        else if (cur.kind() != TK_COLON) dead();
        if (failed || !cur.match(TK_COLON)) return fail();
        if (yes) dead();
        else v = value(ternary(depth + 1));
        if (!failed && ty_is_arith(type(v.tid)) && ty_is_arith(type(other.tid))) v = convert(v, ty_usual_arith(env, v.tid, other.tid));
        return v;
    }
};

static __device__ __noinline__ bool has_constant_float(const TokCursor& cur, TuEnv& env, const LocalTypedefTable* ltabs, uint32_t s, uint32_t e, int64_t& out_val) {
    uint32_t p = s;
    while (p < e && __ldg(cur.kinds + p) != TK_FLOAT) p++;
    if (p >= e) return false;
    TokCursor c{cur.ts, s, e, cur.dscr};
    StaticEval ev{c, env, ltabs, false};
    const StaticVal v = ev.value(ev.ternary(0));
    if (ev.failed || c.pos != e || v.has_sym || !ty_is_arith(ev.type(v.tid))) return false;
    out_val = ev.convert(v, TID_I64).i;
    return !ev.failed;
}

static __device__ __noinline__ int64_t eval_with_floats(TokCursor& cur, TuEnv& env, const LocalTypedefTable* ltabs, bool& failed, uint8_t& ct) {
    StaticEval ev{cur, env, ltabs, false};
    const StaticVal v = ev.value(ev.ternary(0));
    failed = ev.failed || v.has_sym || !ty_is_int(ev.type(v.tid));
    ct = failed ? 0 : ConstEval::ce_type_ct(ev.type(v.tid));
    return failed ? 0 : v.i;
}

static __device__ __noinline__ bool tu_known_constant(TokCursor cur, TuEnv& env, const LocalTypedefTable* ltabs, uint8_t stop, int64_t& out) {
    StaticEval ev{cur, env, ltabs, false};
    const StaticVal v = ev.value(ev.ternary(0));
    if (ev.failed || v.has_sym || !ty_is_int(ev.type(v.tid)) || (cur.pos < cur.end && cur.kind() != stop && cur.kind() != TK_COMMA)) return false;
    out = v.i;
    return !ev.type(v.tid).is_unsigned || v.i >= 0; // a huge unsigned number is not negative
}
