#pragma once
#include "common.hpp"
#include <map>
#include <stdint.h>
#include <string>
#include <string_view>
#include <time.h>
#include <vector>

// ============================================================
// Host-Side Source Text: Rare Constructs and Predefined Macros
// ============================================================

// The options that decide which macros exist and how source text is read.
struct LangOpts {
    long version       = 201710; // __STDC_VERSION__; 0 for C89, which does not define it
    bool strict        = false;  // -std=c*: no GNU extensions, trigraphs on
    bool freestanding  = false;
    bool trigraphs     = false;
    bool unsigned_char = false;
    bool short_wchar   = false;  // wchar_t is unsigned short
    bool m32           = false;  // -m32 or -m16, which only assembly can be compiled with
    bool assembler     = false;  // assembly: $ is not a part of names
    bool optimize      = false;  // __OPTIMIZE__, see init()
    bool small         = false;  // -Os or -Oz
    int  pic           = 2;      // __PIC__ and
    int  pie           = 2;      // __PIE__: 0 (not defined), 1 or 2
    bool operator==(const LangOpts& o) const {
        return version == o.version && strict == o.strict && freestanding == o.freestanding && trigraphs == o.trigraphs &&
               unsigned_char == o.unsigned_char && short_wchar == o.short_wchar && m32 == o.m32 && assembler == o.assembler && optimize == o.optimize && small == o.small && pic == o.pic && pie == o.pie;
    }
};

inline bool src_is_blank(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\f' || c == '\v'; }
inline bool src_is_name(char c) { return is_ident_cont_ch((unsigned char)c) || (unsigned char)c >= 0x80; }

// Rewrites a file that has constructs the GPU preprocessor does not look for, because they are so
// rare that testing for them on every byte is a waste: a line splice inside a token or a comment,
// `%:`, trigraphs, \u escapes, a comment before the # of a directive, #elifdef. The result means the
// same and has the same line numbers, without comments, and with no splice inside a token.
struct SourceRewriter {
    const char* s;
    size_t      n;
    bool        tri;
    std::string out;
    uint32_t    pend = 0; // splices to write at the next space or before the next word

    // Skips line splices. gcc also takes a backslash with spaces between it and the end of the line.
    void skip_splices(size_t& i, uint32_t& nl) const {
        while (i < n) {
            size_t j;
            if (s[i] == '\\') j = i + 1;
            else if (tri && i + 2 < n && s[i] == '?' && s[i + 1] == '?' && s[i + 2] == '/') j = i + 3;
            else return;
            while (j < n && src_is_blank(s[j])) j++;
            if (j >= n || s[j] != '\n') return;
            nl++;
            i = j + 1;
        }
    }
    // The next character of the logical line; '\0' at the end of the file.
    char next(size_t& i, uint32_t& nl) const {
        skip_splices(i, nl);
        if (i >= n) return '\0';
        if (tri && i + 2 < n && s[i] == '?' && s[i + 1] == '?') {
            static const char from[] = "=/'()!<>-", to[] = "#\\^[]|{}~";
            for (int k = 0; from[k]; k++) if (s[i + 2] == from[k]) { i += 3; return to[k]; }
        }
        return s[i++];
    }
    char peek(size_t i) const { uint32_t nl = 0; return next(i, nl); }

    void flush() { for (; pend; pend--) out += "\\\n"; }

    // i is after the backslash. Appends the character of \uXXXX or \UXXXXXXXX as UTF-8.
    bool universal_name(size_t& i) {
        size_t j = i;
        uint32_t nl = 0, v = 0;
        const char u = next(j, nl);
        if (u != 'u' && u != 'U') return false;
        for (int k = 0; k < (u == 'u' ? 4 : 8); k++) {
            const char c = next(j, nl);
            if (!is_xdigit_ch((unsigned char)c)) return false;
            v = v * 16 + (uint32_t)(c <= '9' ? c - '0' : (c | 32) - 'a' + 10);
        }
        if (v < 0x80 || v > 0x10FFFF || (v >= 0xD800 && v < 0xE000)) return false;
        if (v < 0x800) out += (char)(0xC0 | (v >> 6));
        else {
            if (v < 0x10000) out += (char)(0xE0 | (v >> 12));
            else { out += (char)(0xF0 | (v >> 18)); out += (char)(0x80 | ((v >> 12) & 63)); }
            out += (char)(0x80 | ((v >> 6) & 63));
        }
        out += (char)(0x80 | (v & 63));
        pend += nl;
        i = j;
        return true;
    }

    std::string run() {
        out.reserve(n + 64);
        bool bol = true, dir = false, dir_name = false; // start of the line, in a directive, before its name
        size_t i = 0;
        while (true) {
            const char c = next(i, pend);
            if (c == '\0' && i >= n) break;
            if (c == '\n') { flush(); out += '\n'; bol = true; dir = false; continue; }
            if (src_is_blank(c) || c == '\0') { flush(); out += ' '; continue; }
            // A word on a new line gets its __LINE__ right this way. `.5` and `L"a"` stay in one piece.
            if (pend && !out.empty() && (src_is_blank(out.back()) || (src_is_name(c) && !src_is_name(out.back()) && out.back() != '.'))) flush();
            const char c1 = peek(i);
            if (c == '/' && c1 == '/') {
                flush();
                uint32_t nl = 0;
                size_t j = i;
                while (true) { const size_t k = j; const char d = next(j, nl); if (d == '\n' || (d == '\0' && j >= n)) { i = d == '\n' ? k : j; break; } }
                // `i` may be at splices that were counted already.
                uint32_t again = 0;
                skip_splices(i, again);
                out += ' ';
                if (nl) { out.append(nl, '\n'); bol = true; dir = false; }
                continue;
            }
            if (c == '/' && c1 == '*') {
                flush();
                uint32_t nl = 0;
                next(i, nl);
                bool closed = false;
                while (i < n) {
                    const char d = next(i, nl);
                    if (d == '\n') nl++;
                    if (d == '*' && peek(i) == '/') { next(i, nl); closed = true; break; }
                }
                out += closed ? " " : "/*"; // the GPU reports the open one
                if (dir) { pend += nl; flush(); } else out.append(nl, '\n');
                continue;
            }
            if (c == '"' || c == '\'') {
                out += c;
                bol = false;
                while (true) {
                    size_t j = i;
                    uint32_t nl = 0;
                    const char d = next(j, nl);
                    if (d == '\n' || (d == '\0' && j >= n)) break; // not closed: the GPU reports it
                    i = j; pend += nl;
                    if (d == '\\') {
                        if (universal_name(i)) continue;
                        size_t k = i;
                        const char e = next(k, pend);
                        out += d;
                        if (e != '\n' && k <= n && !(e == '\0' && k >= n)) { out += e; i = k; }
                        continue;
                    }
                    out += d;
                    if (d == c) break;
                }
                continue;
            }
            if (c == '%' && c1 == ':') {
                next(i, pend);
                out += '#';
                size_t j = i;
                uint32_t nl = 0;
                if (next(j, nl) == '%' && next(j, nl) == ':') { out += '#'; i = j; pend += nl; }
                else if (bol) dir = dir_name = true;
                bol = false;
                continue;
            }
            if (c == '#') { out += '#'; if (bol) dir = dir_name = true; bol = false; continue; }
            bol = false;
            if (c == '\\' && universal_name(i)) { name(i, false); continue; }
            if (src_is_name(c)) {
                const size_t start = out.size();
                out += c;
                name(i, c >= '0' && c <= '9');
                if (dir_name) {
                    const std::string_view w(out.data() + start, out.size() - start);
                    if (w == "elifdef") out.replace(start, std::string::npos, "elif defined ");
                    else if (w == "elifndef") out.replace(start, std::string::npos, "elif !defined ");
                    dir_name = false;
                }
                continue;
            }
            if (c == '.' && c1 >= '0' && c1 <= '9') { out += c; name(i, true); continue; }
            out += c;
        }
        while (pend) { out += '\n'; pend--; }
        if (out.empty() || out.back() != '\n') out += '\n';
        return std::move(out);
    }

    // The rest of a name or number.
    void name(size_t& i, bool number) {
        while (true) {
            size_t j = i;
            uint32_t nl = 0;
            const char d = next(j, nl);
            if (d == '\\') { size_t k = j; if (!universal_name(k)) return; pend += nl; i = k; continue; }
            const bool sign = number && (d == '+' || d == '-') && !out.empty() && ((out.back() | 32) == 'e' || (out.back() | 32) == 'p');
            if (!src_is_name(d) && !(number && d == '.') && !sign) return;
            out += d; pend += nl; i = j;
        }
    }
};

inline bool src_has_name(std::string_view text, const char* name) { return text.find(name) != std::string_view::npos; }

// ============================================================
// Predefined Macros
// ============================================================
// Those of gcc 13 -O0 for x86-64, in the order `-D` and `-U` may change them. Without __GNUC__ glibc
// would erase every __attribute__, `packed` too.
struct Predefines {
    struct Macro { std::string name, text; }; // text: "NAME[(params)] body"
    std::vector<Macro> list;

    static size_t name_len(const std::string& t) { size_t k = 0; while (k < t.size() && src_is_name(t[k])) k++; return k; }
    void undef(const std::string& name) {
        for (size_t i = list.size(); i-- > 0;) if (list[i].name == name) list.erase(list.begin() + (long)i);
    }
    void add(const std::string& text) {
        std::string name = text.substr(0, name_len(text));
        undef(name);
        list.push_back({std::move(name), text});
    }
    void add_all(const char* lines) {
        for (const char* p = lines; *p;) {
            const char* e = strchr(p, '\n');
            std::string t(p, (size_t)(e - p));
            list.push_back({t.substr(0, name_len(t)), t});
            p = e + 1;
        }
    }

    // Is t[i...] a list of parameters and the ")"?
    static bool params_ok(const std::string& t, size_t i) {
        for (bool first = true;; first = false) {
            while (t[i] == ' ') i++;
            if (first && t[i] == ')') return true;
            const size_t s = i;
            if (src_is_name(t[i]) && !(t[i] >= '0' && t[i] <= '9')) while (src_is_name(t[i])) i++;
            const bool rest = t.compare(i, 3, "...") == 0;
            if (rest) i += 3;
            if (i == s) return false;
            while (t[i] == ' ') i++;
            if (t[i] == ')') return true;
            if (rest || t[i++] != ',') return false;
        }
    }

    // Applies one -D (its text) or -U ("-UNAME") option. Returns an error message, or "".
    std::string apply(const std::string& opt) {
        const bool und = opt.rfind("-U", 0) == 0;
        std::string t = und ? opt.substr(2) : opt;
        const size_t k = name_len(t);
        if (k == 0 || (t[0] >= '0' && t[0] <= '9')) return "macro names must be identifiers";
        const std::string name = t.substr(0, k);
        if (name == "defined") return "\"defined\" cannot be used as a macro name";
        if (und) {
            if (k != t.size()) return "extra tokens at end of -U" + name;
            undef(name);
            return "";
        }
        t = t.substr(0, t.find('\n'));
        if (t[k] == '(' && !params_ok(t, k + 1)) return "the parameters of the macro \"" + name + "\" are malformed";
        const size_t eq = t.find('=');
        if (eq != std::string::npos) {
            t[eq] = ' ';
            if (t[k] != '(' && eq != k) return "ISO C99 requires whitespace after the macro name \"" + name + "\"";
        } else t += " 1";
        add(t);
        return "";
    }

    // The macro that a -D (its text) or -U ("-UNAME") option is about
    static std::string option_name(const std::string& opt) {
        const std::string t = opt.rfind("-U", 0) == 0 ? opt.substr(2) : opt;
        return t.substr(0, name_len(t));
    }
    // The options that turn the macros `from` into `to`. Only for macros without parameters.
    static std::vector<std::string> options_between(const Predefines& from, const Predefines& to) {
        std::map<std::string, std::string> a, b;
        for (const Macro& m : from.list) a[m.name] = m.text;
        for (const Macro& m : to.list) b[m.name] = m.text;
        std::vector<std::string> r;
        for (const auto& [name, text] : a) if (!b.count(name)) r.push_back("-U" + name);
        for (const auto& [name, text] : b) if (const auto it = a.find(name); it == a.end() || it->second != text) r.push_back(name + "=" + text.substr(std::min(text.size(), name.size() + 1)));
        return r;
    }

    std::string source() const {
        std::string r;
        for (const Macro& m : list) { r += "#define "; r += m.text; r += '\n'; }
        return r;
    }

    void init(const LangOpts& o, bool kernel) {
        char b[256];
        list.clear();
        add_all(
            // The preprocessor computes these itself. The definitions make `#ifdef`, `#undef` and a new
            // definition work as for any other macro.
            "__LINE__ __LINE__\n__FILE__ __FILE__\n__COUNTER__ __COUNTER__\n__BASE_FILE__ __BASE_FILE__\n"
            "__FILE_NAME__ __FILE_NAME__\n__INCLUDE_LEVEL__ __INCLUDE_LEVEL__\n"
            "__has_include __has_include\n__has_include_next __has_include_next\n"
            "__has_attribute __has_attribute\n__has_cpp_attribute __has_cpp_attribute\n__has_c_attribute __has_c_attribute\n"
            "__has_builtin __has_builtin\n"
            // The line of the outermost call, as for __LINE__.
            "__builtin_LINE() __LINE__\n__builtin_FILE() __FILE__\n"
            "__STDC__ 1\n__STDC_UTF_16__ 1\n__STDC_UTF_32__ 1\n__STDC_IEC_559__ 1\n__STDC_ISO_10646__ 201706L\n"
            "__HIP_CC__ 1\n__VERSION__ \"13.3.0\"\n__GNUC__ 13\n__GNUC_MINOR__ 3\n__GNUC_PATCHLEVEL__ 0\n"
            "__linux__ 1\n__linux 1\n__gnu_linux__ 1\n__unix__ 1\n__unix 1\n__ELF__ 1\n"
            "__MMX__ 1\n__SSE__ 1\n__SSE2__ 1\n__SSE_MATH__ 1\n__SSE2_MATH__ 1\n__FXSR__ 1\n"
            "__GCC_ASM_FLAG_OUTPUTS__ 1\n__GCC_HAVE_DWARF2_CFI_ASM 1\n__PRAGMA_REDEFINE_EXTNAME 1\n"
            "__REGISTER_PREFIX__ \n__USER_LABEL_PREFIX__ \n__GXX_ABI_VERSION 1018\n__FINITE_MATH_ONLY__ 0\n__GCC_IEC_559 2\n"
            "__GNUC_EXECUTION_CHARSET_NAME \"UTF-8\"\n__GNUC_WIDE_EXECUTION_CHARSET_NAME \"UTF-32LE\"\n"
            "__ORDER_LITTLE_ENDIAN__ 1234\n__ORDER_BIG_ENDIAN__ 4321\n__ORDER_PDP_ENDIAN__ 3412\n"
            "__BYTE_ORDER__ __ORDER_LITTLE_ENDIAN__\n__FLOAT_WORD_ORDER__ __ORDER_LITTLE_ENDIAN__\n__BIGGEST_ALIGNMENT__ 16\n"
            "__SIZEOF_LONG_LONG__ 8\n__SIZEOF_INT__ 4\n__SIZEOF_SHORT__ 2\n"
            "__SIZEOF_FLOAT__ 4\n__SIZEOF_DOUBLE__ 8\n__SIZEOF_LONG_DOUBLE__ 16\n__SIZEOF_FLOAT80__ 16\n__SIZEOF_INT128__ 16\n"
            "__SIZEOF_SIZE_T__ 8\n__SIZEOF_PTRDIFF_T__ 8\n__SIZEOF_WINT_T__ 4\n"
            "__CHAR_BIT__ 8\n__SCHAR_WIDTH__ 8\n__SHRT_WIDTH__ 16\n__INT_WIDTH__ 32\n__LONG_WIDTH__ 64\n__LONG_LONG_WIDTH__ 64\n"
            "__PTRDIFF_WIDTH__ 64\n__SIZE_WIDTH__ 64\n__WINT_WIDTH__ 32\n__SIG_ATOMIC_WIDTH__ 32\n"
            "__INTMAX_WIDTH__ 64\n__INTPTR_WIDTH__ 64\n"
            "__SCHAR_MAX__ 0x7f\n__SHRT_MAX__ 0x7fff\n__INT_MAX__ 0x7fffffff\n__LONG_MAX__ 0x7fffffffffffffffL\n"
            "__LONG_LONG_MAX__ 0x7fffffffffffffffLL\n"
            "__WINT_MAX__ 0xffffffffU\n__WINT_MIN__ 0U\n__PTRDIFF_MAX__ 0x7fffffffffffffffL\n__SIZE_MAX__ 0xffffffffffffffffUL\n"
            "__SIG_ATOMIC_MAX__ 0x7fffffff\n__SIG_ATOMIC_MIN__ (-__SIG_ATOMIC_MAX__ - 1)\n"
            "__SIZE_TYPE__ long unsigned int\n__PTRDIFF_TYPE__ long int\n__WINT_TYPE__ unsigned int\n"
            "__INTMAX_TYPE__ long int\n__UINTMAX_TYPE__ long unsigned int\n__INTPTR_TYPE__ long int\n__UINTPTR_TYPE__ long unsigned int\n"
            "__INTMAX_MAX__ 0x7fffffffffffffffL\n__UINTMAX_MAX__ 0xffffffffffffffffUL\n__INTPTR_MAX__ 0x7fffffffffffffffL\n"
            "__UINTPTR_MAX__ 0xffffffffffffffffUL\n__INTMAX_C(c) c ## L\n__UINTMAX_C(c) c ## UL\n"
            "__CHAR16_TYPE__ short unsigned int\n__CHAR32_TYPE__ unsigned int\n__SIG_ATOMIC_TYPE__ int\n"
            "__FLT_RADIX__ 2\n__FLT_EVAL_METHOD__ 0\n__FLT_EVAL_METHOD_TS_18661_3__ 0\n__DEC_EVAL_METHOD__ 2\n__DECIMAL_DIG__ 21\n");
        // __INT8_TYPE__ and its relatives, and the exact, least and fast kinds of them.
        for (int w : {8, 16, 32, 64}) for (int kind = 0; kind < 3; kind++) {
            const int  f = (kind == 2 && w > 8) ? 64 : w; // the fast types of 16 and 32 bits are long
            const char* k = kind == 0 ? "" : kind == 1 ? "_LEAST" : "_FAST";
            const char* t = f == 8 ? "char" : f == 16 ? "short" : f == 32 ? "int" : "long";
            const char* m = f == 8 ? "7f" : f == 16 ? "7fff" : f == 32 ? "7fffffff" : "7fffffffffffffff";
            const char* u = f == 8 ? "ff" : f == 16 ? "ffff" : f == 32 ? "ffffffff" : "ffffffffffffffff";
            const char* in = f == 16 || f == 64 ? " int" : "", *us = f == 32 ? "U" : f == 64 ? "UL" : "";
            const bool post = f == 16 || f == 64; // gcc spells these `short unsigned int`
            snprintf(b, sizeof b, "__INT%s%d_TYPE__ %s%s%s\n__UINT%s%d_TYPE__ %s%s%s\n", k, w, f == 8 ? "signed " : "", t, in, k, w,
                     post ? t : "unsigned ", post ? " unsigned int" : t, "");
            add_all(b);
            snprintf(b, sizeof b, "__INT%s%d_MAX__ 0x%s%s\n__UINT%s%d_MAX__ 0x%s%s\n", k, w, m, f == 64 ? "L" : "", k, w, u, us);
            add_all(b);
            if (kind) { snprintf(b, sizeof b, "__INT%s%d_WIDTH__ %d\n", k, w, f); add_all(b); }
            else {
                snprintf(b, sizeof b, "__INT%d_C(c) c%s\n__UINT%d_C(c) c%s%s\n", w, w == 64 ? " ## L" : "", w, w >= 32 ? " ## " : "", w >= 32 ? us : "");
                add_all(b);
            }
        }
        struct F { const char *pre, *open, *close, *max, *min, *eps, *den; int mant, dig, dec, e10, e2; };
        for (const F& f : {
                 F{"FLT", "", "F", "3.40282346638528859811704183484516925e+38", "1.17549435082228750796873653722224568e-38", "1.19209289550781250000000000000000000e-7", "1.40129846432481707092372958328991613e-45", 24, 6, 9, 38, 128},
                 F{"DBL", "((double)", "L)", "1.79769313486231570814527423731704357e+308", "2.22507385850720138309023271733240406e-308", "2.22044604925031308084726333618164062e-16", "4.94065645841246544176568792868221372e-324", 53, 15, 17, 308, 1024},
                 F{"LDBL", "", "L", "1.18973149535723176502126385303097021e+4932", "3.36210314311209350626267781732175260e-4932", "1.08420217248550443400745280086994171e-19", "3.64519953188247460252840593361941982e-4951", 64, 18, 21, 4932, 16384}}) {
            auto num = [&](const char* what, int v) { snprintf(b, sizeof b, v < 0 ? "__%s_%s__ (%d)\n" : "__%s_%s__ %d\n", f.pre, what, v); add_all(b); };
            auto val = [&](const char* what, const char* v) { snprintf(b, sizeof b, "__%s_%s__ %s%s%s\n", f.pre, what, f.open, v, f.close); add_all(b); };
            num("MANT_DIG", f.mant); num("DIG", f.dig); num("DECIMAL_DIG", f.dec);
            num("MAX_EXP", f.e2); num("MIN_EXP", 3 - f.e2); num("MAX_10_EXP", f.e10); num("MIN_10_EXP", 1 - f.e10);
            num("HAS_DENORM", 1); num("HAS_INFINITY", 1); num("HAS_QUIET_NAN", 1); num("IS_IEC_60559", 2);
            val("MAX", f.max); val("NORM_MAX", f.max); val("MIN", f.min); val("EPSILON", f.eps); val("DENORM_MIN", f.den);
        }
        for (int w : {1, 2, 4, 8}) { snprintf(b, sizeof b, "__GCC_HAVE_SYNC_COMPARE_AND_SWAP_%d 1\n", w); add_all(b); }
        for (const char* t : {"BOOL", "CHAR", "CHAR16_T", "CHAR32_T", "WCHAR_T", "SHORT", "INT", "LONG", "LLONG", "POINTER"}) {
            snprintf(b, sizeof b, "__GCC_ATOMIC_%s_LOCK_FREE 2\n", t);
            add_all(b);
        }
        add_all("__GCC_ATOMIC_TEST_AND_SET_TRUEVAL 1\n__ATOMIC_RELAXED 0\n__ATOMIC_CONSUME 1\n__ATOMIC_ACQUIRE 2\n__ATOMIC_RELEASE 3\n"
                "__ATOMIC_ACQ_REL 4\n__ATOMIC_SEQ_CST 5\n__ATOMIC_HLE_ACQUIRE 65536\n__ATOMIC_HLE_RELEASE 131072\n");

        add(o.freestanding ? "__STDC_HOSTED__ 0" : "__STDC_HOSTED__ 1");
        if (o.version) { snprintf(b, sizeof b, "__STDC_VERSION__ %ldL", o.version); add(b); }
        add(o.version >= 199901 ? "__GNUC_STDC_INLINE__ 1" : "__GNUC_GNU_INLINE__ 1");
        if (o.strict) add("__STRICT_ANSI__ 1"); else { add("linux 1"); add("unix 1"); }
        add_all(o.m32 ? "__i386__ 1\n__i386 1\n__ILP32__ 1\n_ILP32 1\n__SIZEOF_POINTER__ 4\n__SIZEOF_LONG__ 4\n"
                      : "__x86_64__ 1\n__x86_64 1\n__amd64__ 1\n__amd64 1\n__k8 1\n__k8__ 1\n__LP64__ 1\n_LP64 1\n__SIZEOF_POINTER__ 8\n__SIZEOF_LONG__ 8\n");
        if (o.unsigned_char) add("__CHAR_UNSIGNED__ 1");
        add_all(o.short_wchar ? "__WCHAR_TYPE__ short unsigned int\n__SIZEOF_WCHAR_T__ 2\n__WCHAR_WIDTH__ 16\n__WCHAR_MAX__ 0xffff\n__WCHAR_MIN__ 0\n"
                              : "__WCHAR_TYPE__ int\n__SIZEOF_WCHAR_T__ 4\n__WCHAR_WIDTH__ 32\n__WCHAR_MAX__ 0x7fffffff\n__WCHAR_MIN__ (-__WCHAR_MAX__ - 1)\n");
        if (o.pic) for (const char* m : {"__pic__", "__PIC__"}) add(std::string(m) + " " + std::to_string(o.pic));
        if (o.pie) for (const char* m : {"__pie__", "__PIE__"}) add(std::string(m) + " " + std::to_string(o.pie));
        // Linux checks conditions and sizes with calls that an optimizer removes, if this is defined. Only kernel code gets it: with
        // _FORTIFY_SOURCE, glibc's headers would use __builtin_va_arg_pack, which is not supported.
        add(o.optimize ? "__OPTIMIZE__ 1" : "__NO_INLINE__ 1");
        if (o.optimize && o.small) add("__OPTIMIZE_SIZE__ 1");
        add(kernel ? "__code_model_kernel__ 1" : "__code_model_small__ 1");
        if (o.version >= 202311)
            add_all("bool _Bool\ntrue 1\nfalse 0\nstatic_assert _Static_assert\nalignas _Alignas\nalignof _Alignof\n"
                    "thread_local _Thread_local\nnullptr ((void *)0)\n");

        time_t now = time(nullptr);
        struct tm t{};
        if (const char* e = getenv("SOURCE_DATE_EPOCH")) { now = (time_t)strtoll(e, nullptr, 10); gmtime_r(&now, &t); }
        else localtime_r(&now, &t);
        static const char* const mon[] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
        snprintf(b, sizeof b, "__DATE__ \"%s %2d %d\"", mon[t.tm_mon], t.tm_mday, 1900 + t.tm_year); add(b);
        snprintf(b, sizeof b, "__TIME__ \"%02d:%02d:%02d\"", t.tm_hour, t.tm_min, t.tm_sec); add(b);
    }
};
