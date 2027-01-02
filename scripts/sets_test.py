#!/usr/bin/env python3
"""Sets of declarations that files share (src/gpu_decl_sets.hpp) must not change what a program means.

Each case is some headers and a few programs that include them, all compiled at once and compared with gcc. The headers say the
same in every program, but something around them differs: the order, a constant, a type, the packing. HIP_CC_SET_TOKENS=1 makes
sets of even the smallest headers. Every case runs in one batch, again with only one set for all programs (HIP_CC_MOST_SETS=1),
and in two batches, where the second one uses the sets of the first.

usage: sets_test.py [name pattern]   (HIP_CC picks the compiler)
"""
import os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIP_CC = os.path.abspath(os.environ.get("HIP_CC", ROOT + "/build/hip-cc"))
# What every program has in common, so that there is something to make a set of
BASE = "typedef struct base { int a; char b; struct base *next; } base_t;\nenum { BASE_ONE = 1, BASE_TWO };\n" \
       "static inline int base_sum(const base_t *p) { return p->a + p->b + BASE_TWO; }\nint printf(const char *, ...);\n"
CASES = {}


def case(name, headers, programs, **more):
    CASES[name] = (headers, programs, more)


def each(text, **values):
    """One program for each value, twice, so that two of them share everything."""
    (key, options), = values.items()
    return [text.replace(key, str(o)) for o in options for _ in range(2)]


case("typedef_twice_in_another_order",
     {"a.h": "typedef int num_t;\nstruct a { num_t x; };\n", "b.h": "typedef int num_t;\nstruct b { num_t y[2]; };\n"},
     ['#include "a.h"\n#include "b.h"\nint main(void) { struct b v = {{1, 2}}; printf("%d\\n", v.y[1]); return 0; }',
      '#include "a.h"\n#include "b.h"\nstruct c { num_t z; }; int main(void) { printf("%d\\n", (int)sizeof(struct c)); return 0; }',
      '#include "b.h"\nstruct own { num_t z[3]; };\n#include "a.h"\nint main(void) { printf("%d\\n", (int)sizeof(struct own)); return 0; }',
      '#include "b.h"\nnum_t f(num_t x) { return x + 1; }\n#include "a.h"\nint main(void) { printf("%d\\n", f(4)); return 0; }'])
case("typedef_earlier_in_the_file",
     {"a.h": "typedef long num_t;\nstruct a { num_t x; };\n"},
     ['#include "a.h"\nint main(void) { printf("%d\\n", (int)sizeof(struct a)); return 0; }'] * 2 +
     ['typedef long num_t;\nstruct own { num_t z[3]; }; num_t g(num_t x) { return x * 2; }\n#include "a.h"\nint main(void) { printf("%d %ld\\n", (int)sizeof(struct own), g(4)); return 0; }'] * 2)
case("constant_differs", {"a.h": "struct a { int x[N]; };\nenum { TWICE = 2 * N };\ntypedef char chars[N + 1];\n"},
     each('enum { N = @ };\n#include "a.h"\nint main(void) { printf("%d %d %d\\n", (int)sizeof(struct a), TWICE, (int)sizeof(chars)); return 0; }', **{"@": [3, 5, 7]}))
case("type_differs", {"a.h": "struct a { char c; num_t x; };\ntypedef num_t nums[4];\nextern num_t some;\nstatic inline int size(num_t v) { return (int)sizeof(v); }\n"},
     each('typedef @ num_t;\n#include "a.h"\nnum_t some;\nint main(void) { printf("%d %d %d %d\\n", (int)sizeof(struct a), (int)sizeof(nums), (int)sizeof(some), size(1)); return 0; }', **{"@": ["char", "int", "long"]}))
case("struct_differs", {"a.h": "struct a { char c; struct x x; };\nstruct x2 { struct x *p; };\n"},
     each('struct x { int v[@]; };\n#include "a.h"\nint main(void) { struct x x; struct x2 y = {&x}; printf("%d %d\\n", (int)sizeof(struct a), (int)sizeof(*y.p)); return 0; }', **{"@": [1, 2, 9]}))
case("struct_differs_behind_a_typedef", {"n.h": "typedef struct x x_t;\ntypedef x_t x2_t;\n", "a.h": "enum { SIZE = sizeof(x2_t) };\nstruct a { char c; x2_t x; x_t *p; };\n"},
     each('#include "n.h"\nstruct x { int v[@]; };\n#include "a.h"\nint main(void) { printf("%d %d\\n", SIZE, (int)sizeof(struct a)); return 0; }', **{"@": [1, 2, 9]}))
case("struct_defined_later", {"a.h": "struct x;\ntypedef struct x x_t;\nx_t *make(void);\nextern x_t one;\nstruct a { x_t *p; };\n"},
     each('#include "a.h"\nstruct x { int v[@]; };\nx_t one;\nx_t *make(void) { return &one; }\nint main(void) { struct a a = {make()}; printf("%d %d\\n", (int)sizeof(one), (int)sizeof(*a.p)); return 0; }', **{"@": [1, 2, 9]}))
case("enum_differs", {"a.h": "struct a { char c; enum e e; };\nenum e pick(enum e);\n"},
     each('enum e { ONE = 1, LARGE = @ };\n#include "a.h"\nenum e pick(enum e x) { return x; }\nint main(void) { printf("%d %d\\n", (int)sizeof(struct a), (int)(pick(LARGE) == LARGE)); return 0; }', **{"@": ["2", "0x1000000000"]}))
case("packed_include", {"a.h": "struct a { char c; int x; long y; };\n", "p.h": "#pragma pack(push, 2)\nstruct p { char c; long y; };\n#pragma pack(pop)\nstruct q { char c; long y; };\n"},
     ['#include "a.h"\n#include "p.h"\nint main(void) { printf("%d %d %d\\n", (int)sizeof(struct a), (int)sizeof(struct p), (int)sizeof(struct q)); return 0; }'] * 2 +
     each('#pragma pack(push, @)\n#include "a.h"\n#pragma pack(pop)\n#include "p.h"\nint main(void) { printf("%d %d %d\\n", (int)sizeof(struct a), (int)sizeof(struct p), (int)sizeof(struct q)); return 0; }', **{"@": [1, 4]}))
case("declared_here_defined_there", {"a.h": "int f(int, base_t *);\nextern int v, w[];\nvoid g(void) __attribute__((weak));\nstatic int h(int);\nextern const char *const names[3];\n"},
     each('#include "a.h"\nint v = @, w[3] = {1, 2, @};\nconst char *const names[3] = {"a", "b", "c@"};\nint f(int x, base_t *p) { return x + p->a; }\nstatic int h(int x) { return x * 2; }\nint main(void) { base_t b = {@}; printf("%d %d %d %d %d %s\\n", f(1, &b), v, (int)sizeof(w), h(w[2]), g ? 1 : 0, names[2]); return 0; }', **{"@": [1, 7]}))
case("inline_uses_something_of_the_file", {"a.h": "static inline int get(void) { return own + OWN; }\nextern __typeof__(get) get;\n"},
     each('static int own = @;\nenum { OWN = @ * 100 };\n#include "a.h"\nint main(void) { printf("%d\\n", get()); return 0; }', **{"@": [1, 2, 3]}))
case("typeof_something_of_the_file", {"a.h": "struct a { char c; __typeof__(own) x; };\nextern __typeof__(own) other;\n"},
     each('extern @ own;\n#include "a.h"\n@ own, other;\nint main(void) { printf("%d %d\\n", (int)sizeof(struct a), (int)sizeof(other)); return 0; }', **{"@": ["char", "short", "double"]}))
case("typeof_a_function", {"f.h": "static inline yes_t f(small_t x) { return x > 1; }\nextern yes_t g(small_t);\n", "a.h": "_Static_assert(__builtin_types_compatible_p(__typeof__(f), __typeof__(g)), \"alike\");\nextern __typeof__(f) h;\n"},
     each('typedef @ yes_t;\ntypedef short small_t;\n#include "f.h"\n#include "a.h"\nyes_t h(small_t x) { return f(x) + 1; }\nint main(void) { printf("%d %d\\n", (int)sizeof(h(2)), (int)h(2)); return 0; }', **{"@": ["char", "_Bool", "long"]}))
case("same_text_twice", {"x.h": "extern int again(int);\nstruct fwd;\ntypedef struct fwd fwd_t;\n", "a.h": '#include "x.h"\nstruct a { fwd_t *p; };\n#include "x.h"\n'},
     ['#include "a.h"\n#include "x.h"\nint again(int x) { return x + 1; }\nint main(void) { printf("%d\\n", again(2)); return 0; }',
      '#include "x.h"\n#include "a.h"\nint again(int x) { return x + 2; }\nint main(void) { printf("%d\\n", again(2)); return 0; }'] * 2)
case("data_in_a_header", {"a.h": "static const int table[4] = {1, 2, 3, 4};\nstatic int counter;\nstatic const int limit = 3;\nstatic inline int next(void) { return table[counter++ & limit]; }\n_Static_assert(sizeof(table) == 16, \"table\");\nstruct a { int x[sizeof(table) / 4]; };\n"},
     each('#include "a.h"\nint main(void) { int s = 0; for (int i = 0; i < @; i++) s += next(); printf("%d %d\\n", s, (int)sizeof(struct a)); return 0; }', **{"@": [2, 5]}))
case("sections_and_asm", {"a.h": '__asm__(".globl made_by_asm\\nmade_by_asm: .long 5\\n");\nextern int made_by_asm;\nstatic inline __attribute__((section(".text.own"))) int in_section(int x) { return x + made_by_asm; }\nstruct a { int x; } __attribute__((aligned(32)));\n'},
     each('#include "a.h"\nint main(void) { printf("%d %d\\n", in_section(@), (int)sizeof(struct a)); return 0; }', **{"@": [2, 5]}), gcc=["-no-pie", "-fno-pie"])
case("renamed_function", {"a.h": 'extern int shown(const char *, ...) __asm__("printf");\nextern int (in_parens)(int x);\nint (*pick(int which))(int);\nstatic inline int (also_in_parens)(int x) { return x * 3; }\ntypedef int (*fn)(int count, base_t *);\n'},
     each('#include "a.h"\ntypedef long count;\nint (in_parens)(int x) { return x; }\nint (*pick(int which))(int) { return which ? in_parens : also_in_parens; }\nint main(void) { count c = @; fn f = 0; shown("%d %d %d %d\\n", in_parens((int)c), pick(0)((int)c), (int)sizeof(count), f == 0); return 0; }', **{"@": [2, 5]}))
case("names_inside_structs", {"a.h": "struct a { int num_t; union { int N; long own; }; struct inner { short i; } in; enum { IN_A = 4 } e; };\nstruct b { struct inner x[IN_A]; };\n"},
     each('#include "a.h"\ntypedef char num_t;\nenum { N = @ };\nint main(void) { struct a a = {.N = N}; num_t c = 1; printf("%d %d %d %d\\n", a.N, (int)sizeof(a), (int)sizeof(c), (int)sizeof(struct b)); return 0; }', **{"@": [2, 5]}))
case("tag_after_attributes", {"a.h": "struct __attribute__((__may_alias__)) addr { short f; char d[14]; };\nstruct a { int len; struct addr x; };\ntypedef struct __attribute__((packed)) { char c; int i; } small_t;\nstruct b { small_t x[2]; };\n"},
     each('#include "a.h"\nint main(void) { printf("%d %d %d\\n", (int)sizeof(struct a), (int)sizeof(struct b), @); return 0; }', **{"@": [2, 5]}))
# The planner doesn't know what these irregular declarations declare, so only k_set_conflicts() can find the names.
# The files can't use the set then
case("constant_with_a_variable", {"a.h": "struct a { int x[N + 1]; };\nenum { TWICE = 2 * N };\n"},
     each('enum { ZERO, N = @ } own = N;\n#include "a.h"\nint main(void) { printf("%d %d %d\\n", (int)sizeof(struct a), TWICE, own); return 0; }', **{"@": [3, 5, 7]}), refuses=True)
case("type_with_attributes", {"a.h": "struct a { char c; num_t x; };\ntypedef num_t *nums[4];\n"},
     each('typedef struct { int v[@]; } num_t __attribute__((aligned(32)));\n#include "a.h"\nint main(void) { printf("%d %d\\n", (int)sizeof(struct a), (int)sizeof(nums)); return 0; }', **{"@": [3, 5, 9]}), refuses=True)
case("struct_with_a_variable", {"a.h": "struct a { char c; struct x x; };\nenum { SIZE = sizeof(struct x) };\n"},
     each('struct x { int v[@]; } own[2] = {{{1}}};\n#include "a.h"\nint main(void) { printf("%d %d %d\\n", (int)sizeof(struct a), SIZE, own[0].v[0]); return 0; }', **{"@": [3, 5, 9]}), refuses=True)
case("nothing_in_common", {"a.h": "struct a { int x; };\n"},
     ['#include "a.h"\nstruct own { struct a a; }; int main(void) { printf("%d\\n", (int)sizeof(struct own)); return 0; }'] * 2 +
     ['#undef BASE\ntypedef short base_short; int main(void) { printf("%d\\n", (int)sizeof(base_short)); return 0; }'] * 2)


def run(cmd, cwd, env=None, limit=20):
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace", timeout=limit, env=env)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(cmd, 124, "", "timeout")


def expected(job):
    d, name, more = job
    r = run(["gcc", "-w", "-O0", *more.get("gcc", []), name + ".c", "-o", name + ".ref"], d)
    return run(["./" + name + ".ref"], d).stdout if r.returncode == 0 else "gcc: " + r.stderr


def main():
    names = [n for n in CASES if (sys.argv[1] if len(sys.argv) > 1 else "") in n]
    failed = passed = 0
    with tempfile.TemporaryDirectory() as tmp:
        jobs = []
        for case_name in names:
            headers, programs, more = CASES[case_name]
            d = f"{tmp}/{case_name}"
            os.mkdir(d)
            open(d + "/base.h", "w").write(BASE)
            for h, text in headers.items():
                open(f"{d}/{h}", "w").write(text)
            for i, text in enumerate(programs):
                open(f"{d}/p{i}.c", "w").write('#include "base.h"\n' + text + "\n")
                jobs.append((d, f"p{i}", more))
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            want = dict(zip(((j[0], j[1]) for j in jobs), pool.map(expected, jobs)))
            env = dict(os.environ, HIP_CC_SET_TOKENS="1", HIP_CC_TRACE="1", HSA_COREDUMP_PATTERN="/dev/null")
            for case_name in names:
                d, n = f"{tmp}/{case_name}", len(CASES[case_name][1])
                for how, more, sets in (("one batch", [], "12"), ("one set", [], "1"), ("two batches", ["--batch-size", str(max(4, (n + 1) // 2))], "1")):
                    for f in os.listdir(d):
                        if f.endswith(".o"):
                            os.unlink(f"{d}/{f}")
                    r = run([HIP_CC, "-c", *more, "--outdir", ".", *(f"p{i}.c" for i in range(n))], d, dict(env, HIP_CC_MOST_SETS=sets))
                    problems = [] if "[TRACE] sets: " in r.stderr or CASES[case_name][2].get("refuses") else ["no file used a set"]
                    if "without sets" in r.stderr:
                        problems.append("compiled again without sets")

                    def check(i):
                        if not os.path.exists(f"{d}/p{i}.o"):
                            return f"p{i}: " + "; ".join(x for x in r.stderr.split("\n") if "error" in x)[:300]
                        link = run(["gcc", "-no-pie", f"p{i}.o", "-o", f"p{i}"], d)
                        got = run([f"./p{i}"], d, limit=5)
                        w = want[(d, f"p{i}")]
                        return "" if got.stdout == w and got.returncode == 0 else f"p{i}: {(got.stdout or link.stderr or str(got.returncode)).strip()} instead of {w.strip()}"
                    problems += [x for x in pool.map(check, range(n)) if x]
                    if problems:
                        failed += 1
                        print(f"FAIL {case_name}, {how}: " + "\n     ".join(problems))
                    else:
                        passed += 1
    print(f"{passed} passed, {failed} failed")
    return failed != 0


sys.exit(main())
