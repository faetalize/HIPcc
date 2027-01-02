#!/usr/bin/env python3
"""Checks the preprocessor, the lexer and the options that belong to them: frontend_test.py [name...]
HIP_CC names the compiler. gcc has to agree with every case, so that a wrong one doesn't stay unnoticed."""
import os, re, shutil, signal, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
compiler = os.path.abspath(os.environ.get("HIP_CC", root + "/build/hip-cc"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fuzz_pp import tokens  # noqa: E402

MAIN = "int main(void) { return 0; }\n"
RUN, ERROR, TEXT = [], [], []


def run(name, text, *opts, **files): RUN.append((name, text, opts, files))  # a program that returns 0
def error(name, message, text, *opts): ERROR.append((name, message, text, opts))  # has to be rejected with this message
def same(name, text, *opts, **files): TEXT.append((name, text, opts, files))  # -E -P gives the same tokens


run("carriage_returns", "#define ADD(a, b) \\\r\n  ((a) + \\\r\n (b))\r\nint main(void) { return ADD(1, 2) - 3; }\r\n")
run("comment_before_directive", "/* c */ #define FOO 3\nint main(void) { return FOO - 3; }\n")
run("computed_include", "#define HDR <stdio.h>\n#include HDR\n#define S_(x) #x\n#define S(x) S_(x)\n#define P v_h\n#include S(P)\nint main(void) { return printf(\"\") + V - 5; }\n", v_h="#define V 5\n")
run("conditions_with_calls", '#define ADD(a, b) ((a) + (b))\n' + "".join(f'#undef X\n#define X {i}\n#undef N\n#define N(a) a##{i}\n#include "pick_h"\n' for i in range(5)) +
    '#include "once_h"\n#undef X\n#define X 2\n#include "once_h"\nint main(void) { return v0 - 3 || v1 - 4 || v2 - 7 || v3 - 9 || v4 - 1 || once - 4; }\n',
    pick_h="#if ADD(X, 1) == 3 /* two */ && \\\n  ADD(__INCLUDE_LEVEL__, 0) == 1\nint N(v) = 7;\n#elif ADD(X, __LINE__) == 7\nint N(v) = 9;\n#elif ADD(X, X) < 4\nint N(v) = X + 3;\n#else\nint N(v) = 1;\n#endif\n",
    once_h="#ifndef ONCE\n#define ONCE\n#if ADD(X, X) == 8\nint once = X;\n#endif\n#endif\n")
run("computed_include_in_header", '#define FILE_ b_h\n#include "a_h"\nint main(void) { return b - 1 || c - 2; }\n', **{
    "a_h": "#define PATH .\n#define TEXT_(x) #x\n#define TEXT(x) TEXT_(x)\n#define NAME(x) TEXT(PATH/x)\n#define INC(x) NAME(x)\n#include INC(FILE_)\n#undef FILE_\n#define FILE_ c_h\n#include INC(FILE_)\n",
    "b_h": "int b = 1;\n", "c_h": "int c = 2;\n"})
# Each call takes a part of a worker's memory that grows with its arguments, until nothing is left for the name of a name.
same("calls_fill_memory", "#define C(a, ...) a A\n#define A B\n#define B 7\n" + "".join("C(" * k + "A" + f", {'long_argument ' * 60})" * k + "\n#define X\n" for k in range(1, 10)))
run("split_name", "#define FOO 3\nint main(void) { return FO\\\nO - 3; }\n")
run("split_operators", "int main(void) { int a = 1; a +\\\n+; a <<\\\n= 2; return a - 8; }\n")
run("file_macro", 'int strcmp(const char *, const char *);\nint main(void) { return strcmp(__FILE__, "file_macro.c") || strcmp(__BASE_FILE__, __FILE__) || __INCLUDE_LEVEL__; }\n')
run("numbers", "#define e 1\n#define cat(a, b) a##b\nint main(void) { return !(0x1e == 30 && cat(1, 2) == 12 && .5e+1 == 5.0 && 0b101 == 5 && 0x1.8p1 == 3.0); }\n")
run("redefined_builtin", '#undef __FILE__\n#define __FILE__ "x"\nint main(void) { return sizeof(__FILE__) - 2; }\n')
run("universal_name", "int \\u00e9 = 3; int main(void) { return é - 3; }\n")
run("wide_characters", "int main(void) { return !(L'\\x1234' == 0x1234 && L'é' == 0xe9 && u'é' == 0xe9 && 'ab' == 0x6162 && '\\377' == -1); }\n")
run("unsigned_characters", "#if '\\377' < 0\n#error sign\n#endif\nint main(void) { return '\\377' - 255; }\n", "-funsigned-char")
run("deep_includes", '#include "d1"\nint main(void) { return deep - 7; }\n', **{f"d{i}": f'#include "d{i + 1}"\n' for i in range(1, 150)}, d150="int deep = 7;\n")
run("deep_conditionals", "#if 1\n" * 500 + "int x;\n" + "#endif\n" * 500 + MAIN)
run("includes_itself", "#ifndef N\n#define N 1\n#include \"includes_itself.c\"\nint main(void) { return a + b - 3; }\n#elif N == 1\n#undef N\n#define N 2\nint a = 1;\n#include \"includes_itself.c\"\n#else\nint b = 2;\n#endif\n")
GAPS = ["\n", "\n\n", " /* c */\n", "\n/* ; */\n", " // ;\n", " /*;*/\n  ", " \\\n\n", "\n\\\n", "\n\n\n    \n", "\n/* a\n b; */ ", "\\\n"]
run("calls_across_lines", "#define ADD(a, b) a + b\n#define SAME(x) x\nint n[] = {\n" + "".join( # long enough to be cut into pieces, but not there
    ["ADD", "SAME(ADD)", "AD\\\nD"][i % 3] + GAPS[i % len(GAPS)] + f"({i}, 1), {'2' * (i % 9 + 1)}\n, " for i in range(4000)) + "0 };\n"
    "int main(void) { for (int i = 0; i < 4000; i++) if (n[2 * i] != i + 1) return 1; return 0; }\n")
run("attribute_in_text", "int main(void) { return !__has_attribute(cleanup) + __has_attribute(no_such_thing) + (__builtin_LINE() != 1); }\n")
run("long_double_limits", "#include <float.h>\n#include <limits.h>\nint main(void) { return !(LDBL_MANT_DIG == 64 && LDBL_MAX_EXP == 16384 && DBL_MAX > 1e308 && FLT_EPSILON == 0x1p-23f && CHAR_MIN == -128 && INT_MIN < 0); }\n")
run("rounding", """int main(void) {
    union { float f; unsigned u; } a = { 1.00000017881393432617187499f }, b = { 16777217.0f }, c = { 1e-45f }, d = { 7.006492321624085e-46f };
    union { double d; unsigned long long u; } e = { 9007199254740993.0 }, f = { 2.2250738585072011e-308 }, g = { 0x1.fffffffffffff8p0 }, h = { 1.7976931348623158e308 };
    if (a.u != 0x3f800001 || b.u != 0x4b800000 || c.u != 1 || d.u != 0) return 1;
    if (e.u != 0x4340000000000000 || f.u != 0x000fffffffffffff || g.u != 0x4000000000000000 || h.u != 0x7fefffffffffffff) return 2;
    return 0.1f == 0.1 || (float)0.1 != 0.1f;
}
""")

error("missing_header", "no/such.h: No such file", "#include <no/such.h>\n" + MAIN)
error("missing_computed_header", "no/such.h: No such file", "#define H <no/such.h>\n#include H\n" + MAIN)
error("computed_include_form", "#include expects", "#define H 5\n#include H\n" + MAIN)
error("condition_with_open_call", "unterminated argument list", "#define F(x) x\n#if F(1\n#endif\n" + MAIN)
error("condition_after_expansion", "invalid expression", "#define F(x) x +\n#if F(1)\n#endif\n" + MAIN)
error("error_directive", "#error can't go on", "#error can't go on\n" + MAIN)
error("unknown_directive", "invalid preprocessing directive", "#foo\n" + MAIN)
error("open_conditional", "unterminated conditional", MAIN + "#if 1\nint x;\n")
error("stray_endif", "#endif without #if", MAIN + "#endif\n")
error("else_after_else", "after #else", MAIN + "#if 0\n#else\n#else\n#endif\n")
error("open_string", "missing terminating \"", "char *s = \"abc;\n" + MAIN)
error("open_character", "missing terminating '", "int c = 'a;\n" + MAIN)
error("empty_character", "empty character", "int c = '';\n" + MAIN)
error("open_comment", "unterminated comment", MAIN + "/* x\n")
error("stray_character", "stray character", "int a = 1 @ 2;\n" + MAIN)
error("octal_digit", "invalid digit", "int a = 08;\n" + MAIN)
error("integer_suffix", "invalid suffix", "int a = 12abc;\n" + MAIN)
error("float_suffix", "invalid suffix", "double a = 1.5fx;\n" + MAIN)
error("no_digits", "no digits", "double a = 1e;\n" + MAIN)
error("few_arguments", "too few arguments", "#define F(a, b) a\nint a = F(0);\n" + MAIN)
error("many_arguments", "too many arguments", "#define F(a) a\nint a = F(0, 1);\n" + MAIN)
error("open_call", "unterminated argument list", "#define F(a) a\nint a = F(0;\n" + MAIN)
error("bad_paste", "pasting", "#define F(a, b) a ## b\nint a = F(+, 1);\n" + MAIN)
for i, e in enumerate(["1 +", "FOO(1) == 2", "1 || (2", "1 2", "1 || h(1)", "0 && (1 == )", "3 / 0", "1 = 1", '"a"', "1.0", "defined", "x ? 1"]): error(f"bad_if_{i}", "invalid expression", f"#if {e}\n#endif\n" + MAIN)
error("empty_operand", "invalid expression", "#define E\n#if 1 ? 2 : (E == 3)\n#endif\n" + MAIN)
error("has_include_in_text", "__has_include", "int a = __has_include(<stdio.h>);\n" + MAIN)
for i, o in enumerate(["-D1x", "-D=3", "-DA(x", "-DA(1)=2", "-U1x"]): error(f"bad_option_{i}", "macro", MAIN, o)

LINES = """#define g(p) p
#define w(p, q) p q
A1 g(yy \\
-> \\
f(__LINE__ ->));
A2 \\
\\
__LINE__;
A3 g(__LINE__ \\
 __LINE__
 __LINE__ \\
 __LINE__) __LINE__;
A5 __LINE__ \\
 __LINE__ g(g(__LINE__ \\
 __LINE__));
A6 undefd(__LINE__ \\
 __LINE__) g \\
 (__LINE__);
A7 g /* a
  b */ (__LINE__) __LINE__;
A8 g(/* a
  b */ __LINE__ /* c
  */ __LINE__);
A9 +\\
__LINE__;
#line 77 "other.h"
__LINE__ __FILE__;
# 5 "third.h"
__LINE__ __FILE__;
"""
same("lines", LINES)
same("stringified_call", "#define s(x) #x\n#define t(x) s(x)\n#define g(x) x\nt(g(1\n).g(4)) t(g(a\n)b) s( a  /* c */ b\n c ) s(\"\\n\" '\\\\') s(<: %>);\n")
same("va_opt", "#define f(a, ...) x(a __VA_OPT__(, #__VA_ARGS__, x##a) __VA_OPT__() ) y\nf(1) f(1,) f(1, 2) f(1, f()) f(1, f(2, 3));\n#define e(...) <__VA_OPT__(a ## __VA_ARGS__ b)>\n#define nothing() 2\ne() e(1) e(nothing());\n")
same("pragma_operator", "#define P(x) _Pragma(#x)\na P(pack(push, 1)) b _Pragma(\"pack(pop)\") c\n#pragma pack(2)\nd;\n")
same("digraphs", "%: define A(x) x %:%: 1\n<% A(b) <: 1 :> %>\n")
same("counter", "#define C __COUNTER__\n#define two(x) x x\nC C two(C) C;\n#include \"c\"\nC;\n", c="C __COUNTER__;\n")
same("nesting", "".join(f"#define a{i} (a{i + 1})\n" for i in range(300)) + "a0;\n" + "".join(f"#define f{i}(x) f{i + 1}(x) x\n" for i in range(9)) + "f0(f0(1));\n")
same("many_parameters", f"#define F({', '.join(f'p{i}' for i in range(400))}) p399 #p398 p1##p2\nF({', '.join(str(i) for i in range(400))});\n")
same("has", "#if __has_include(<stdio.h>) && !__has_include(<no/such.h>) && __has_include(\"c\") && defined __has_include\nyes\n#endif\n#if __has_attribute(packed) && !__has_attribute(nope) && __has_builtin(__builtin_expect)\nyes\n#endif\n", c="\n")
same("has_through_macro", """#define g_macro__has_attribute __has_attribute
#define again g_macro__has_attribute
#define g_has_include __has_include
#define g_has_builtin(x) __has_builtin(x)
#if g_macro__has_attribute(__pure__) && again (packed) && !again(nope)
yes
#endif
#if !g_macro__has_attribute(nope) && g_has_include(<stdio.h>) && !g_has_include("no/such.h") && g_has_builtin(__builtin_expect)
yes
#elif 1
no
#endif
g_macro__has_attribute(cold) again
 (nope);
""")
same("elifdef", "#define B\n#ifdef A\na\n#elifdef B\nb\n#endif\n#if 0\n#elifndef A\nc\n#endif\n")
same("undefine", "#if defined __linux__ || defined A || B != 3\nwrong\n#endif\nunix linux B;\n", "-U__linux__", "-DA", "-UA", "-DB=2", "-UB", "-DB=3")
same("predefined", "__GNUC__ __STDC_VERSION__ __STDC_HOSTED__ __SIZEOF_INT128__ __SIZE_TYPE__ __INT64_TYPE__ __INT_MAX__ __CHAR_BIT__ __DBL_MAX__ __LDBL_MAX__ __BYTE_ORDER__ __ATOMIC_SEQ_CST __USER_LABEL_PREFIX__;\n",
     "-U__GNUC__", "-D__GNUC__=13")
for i, o in enumerate(["-std=c99", "-std=gnu89", "-std=c11", "-ffreestanding", "-fPIC", "-fPIE", "-fno-pie", "-funsigned-char"]):
    same(f"option_{i}", "".join(f"#ifdef {m}\n{m}=m {m}\n#endif\n" for m in ["__STDC_VERSION__", "__STDC_HOSTED__", "__STRICT_ANSI__", "__PIC__", "__pic__", "__PIE__", "__CHAR_UNSIGNED__", "unix", "linux", "__GNUC_STDC_INLINE__", "__GNUC_GNU_INLINE__"]), o)
for o in ["", "-O0", "-O", "-O1", "-O2", "-O3", "-Os", "-Oz", "-Og", "-Ofast", "-Os -O0", "-O0 -O2", "-Os -O1"]: # the last one counts. Only kernel code gets these macros, see Predefines::init()
    same("level_" + (o.replace(" ", "") or "none"), "__OPTIMIZE__ __OPTIMIZE_SIZE__ __NO_INLINE__;\n", "-D__KERNEL__", *o.split())


def sh(cmd, cwd, stdin=None):
    if cmd[0] in ("gcc", compiler): cmd = [cmd[0], "-std=gnu17", *cmd[1:]]
    for _ in range(40):
        r = subprocess.run(["timeout", "12", *cmd], cwd=cwd, capture_output=True, text=True, errors="replace", input=stdin)
        if not re.search(r"out of memory|too many resources", r.stderr): return r.returncode, r.stdout, r.stderr
        time.sleep(0.5)  # another program is using the GPU
    raise RuntimeError("no GPU memory: this says nothing about the compiler")


def program(compiler, name, text, opts, files):
    """Returns what `compiler` makes of a program: the exit code, or why there is none."""
    d = tempfile.mkdtemp(dir=tmp)
    for n, t in {**files, name + ".c": text}.items(): open(f"{d}/{n}", "w", newline="").write(t)
    rc, _, err = sh([compiler, "-w", "-I.", *opts, name + ".c", "-o", "exe"], d)
    if rc: return f"compiler exit {rc}: {err.strip()[-200:]}"
    rc = sh(["./exe"], d)[0]
    return f"exit {rc}" if rc else ""


def check_run(c): return program("gcc", *c) and "gcc: " + program("gcc", *c) or program(compiler, *c)


def check_error(c):
    name, message, text, opts = c
    d = tempfile.mkdtemp(dir=tmp)
    open(f"{d}/{name}.c", "w").write(text)
    if sh(["gcc", "-w", *opts, "-c", name + ".c", "-o", "ref.o"], d)[0] != 1: return "gcc accepts it"
    rc, _, err = sh([compiler, "-w", *opts, "-c", name + ".c", "-o", "out.o"], d)
    if rc != 1 or os.path.exists(d + "/out.o"): return f"exit {rc}, output {'written' if os.path.exists(d + '/out.o') else 'missing'}"
    return "" if message in err else "message: " + err.strip()[-200:]


def check_text(c):
    name, text, opts, files = c
    d = tempfile.mkdtemp(dir=tmp)
    for n, t in {**files, name + ".c": text}.items(): open(f"{d}/{n}", "w").write(t)
    (ra, a, ea), (rb, b, eb) = [sh([x, "-w", "-I.", *opts, "-E", "-P", name + ".c"], d) for x in ("gcc", compiler)]
    if ra or rb: return f"gcc exit {ra}, ours {rb}: {(ea + eb).strip()[-200:]}"
    a, b = [[t for t in tokens(x)] for x in (a, b)]
    k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
    return "" if a == b else f"token {k}: gcc {' '.join(a[max(0, k - 5):k + 5])[:150]!r}, ours {' '.join(b[max(0, k - 5):k + 5])[:150]!r}"


def check_batch(n):
    """A file with an error doesn't stop the others; more than 16 files share compiled headers."""
    d = tempfile.mkdtemp(dir=tmp)
    open(d + "/big.h", "w").write("#ifndef BIG\n#define BIG\n" + "".join(f"extern int decl_{i}; /* to make it worth sharing */\n" for i in range(2000)) + "#define TWO __VA_TWO(1, 1)\n#define __VA_TWO(a, ...) a __VA_OPT__(+ __VA_ARGS__)\n#endif\n")
    for i in range(n): open(f"{d}/ok{i}.c", "w").write(f'#include "big.h"\nint f{i}(void) {{ return TWO + {i} + __COUNTER__ + (__LINE__ == 2 ? 0 : 100); }}\n')
    bad = {"bad_a.c": '#include "big.h"\n#include "nope.h"\n', "bad_b.c": '#include "big.h"\nchar *s = "x;\n', "bad_c.c": "#error stop\n"}
    for f, t in bad.items(): open(f"{d}/{f}", "w").write(t)
    os.mkdir(d + "/out")
    open(d + "/out/bad_a.o", "w").write("old")
    names = sorted([f"ok{i}.c" for i in range(n)] + list(bad), key=lambda f: f[::-1])
    rc, _, err = sh([compiler, "--outdir", "out", *names], d)
    if rc != 1: return f"exit {rc}: {err[-200:]}"
    left = sorted(set(os.listdir(d + "/out")) ^ {f"ok{i}.o" for i in range(n)})
    if left: return "missing or unexpected objects: " + " ".join(left)
    for f in bad:
        if f + ":" not in err: return "no message for " + f
    open(d + "/main.c", "w").write("".join(f"int f{i}(void);" for i in range(n)) + "int main(void) { return !(" + " && ".join(f"f{i}() == {i + 2}" for i in range(n)) + "); }\n")
    rc, _, err = sh(["gcc", "main.c", *[f"out/ok{i}.o" for i in range(n)], "-o", "exe"], d)
    return err[-200:] or (f"exit {sh(['./exe'], d)[0]}" if sh(["./exe"], d)[0] else "")


def check_interrupted(_):
    """A run that ends early leaves no output files, which would look finished to make."""
    d = tempfile.mkdtemp(dir=tmp)
    os.mkdir(d + "/out")
    for i in range(60): open(f"{d}/a{i}.c", "w").write("".join(f"int f{i}_{k}(int x) {{ return x * {k} + f{i}_{max(k - 1, 0)}(x); }}\n" for k in range(500)))
    for sig in (signal.SIGABRT, signal.SIGINT):  # the first one is what an error of the GPU raises
        for _ in range(20):
            p = subprocess.Popen([compiler, "--outdir", "out", *[f"a{i}.c" for i in range(60)]], cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            while p.poll() is None and not os.listdir(d + "/out"): time.sleep(0.0005)
            p.send_signal(sig)
            if p.wait(20) == -sig: break  # otherwise it was done, or had no GPU memory
        else: return "never interrupted"
        left = os.listdir(d + "/out")
        if left: return f"signal {sig} left {len(left)} files"
    return ""


def check_driver(_):
    """-E, -M and friends, standard input, warnings."""
    d = tempfile.mkdtemp(dir=tmp)
    open(d + "/m.c", "w").write('#include "h.h"\n#warning careful\nint main(void) { return H - 3; }\n')
    open(d + "/h.h", "w").write("#define H 3\n")
    G = [compiler]
    rc, out, err = sh([*G, "-E", "m.c"], d)
    if rc or '# 3 "m.c"' not in out.replace('# 2 "m.c" 2', "") and '"m.c"' not in out or "return" not in out: return "-E: " + out + err
    if "careful" not in err: return "#warning is silent"
    r = [sh([x, "-E", "-dM", "-DZ=4", "m.c"], d) for x in ("gcc", compiler)][1]
    if "#define H 3\n" not in r[1] or "#define Z 4\n" not in r[1]: return "-dM: " + r[1][-200:]
    for opts, f in ((["-MM"], None), (["-MMD", "-c", "-o", "x.o"], "x.d"), (["-MMD", "-MP", "-MT", "all", "-MF", "dep", "-c", "-o", "x.o"], "dep")):
        got = []
        for x in ("gcc", compiler):
            rc, out, err = sh([x, *opts, "m.c"], d)
            got.append((rc, (open(f"{d}/{f}").read() if f else out).split()))
            if f: os.remove(f"{d}/{f}")
        if got[0] != got[1]: return f"{' '.join(opts)}: gcc {got[0]}, ours {got[1]}"
    rc, out, err = sh([*G, "-E", "-P", "-"], d, "#define X 5\nX;\n")
    if rc or tokens(out) != ["5", ";"]: return f"standard input: exit {rc} {out}{err}"
    if sh([*G, "-x", "c", "-c", "-o", "in.o", "-"], d, "int a;\n")[0]: return "standard input isn't compiled"
    if sh([*G, "-c", "none.c", "-o", "none.o"], d)[0] != 1: return "a file that doesn't exist is no error"
    return ""


if __name__ == "__main__":
    tmp = tempfile.mkdtemp(prefix="frontend_test.")
    cases = [(c[0], check_run, c) for c in RUN] + [(c[0], check_error, c) for c in ERROR] + [(c[0], check_text, c) for c in TEXT]
    cases += [("batch_4", check_batch, 4), ("batch_40", check_batch, 40), ("driver", check_driver, None), ("interrupted", check_interrupted, None)]
    if len(sys.argv) > 1: cases = [c for c in cases if any(re.search(a, c[0]) for a in sys.argv[1:])]

    def one(c):
        try: return c[1](c[2])
        except Exception as e: return repr(e)
    with ThreadPoolExecutor(2) as ex: got = list(ex.map(one, cases))  # they share one GPU
    for c, r in zip(cases, got):
        if r: print(f"FAIL {c[0]}: {r}")
    shutil.rmtree(tmp)
    print(f"{sum(not r for r in got)} pass, {sum(bool(r) for r in got)} fail")
    sys.exit(any(got))
