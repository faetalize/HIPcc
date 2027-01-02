#!/usr/bin/env python3
"""The daemon keeps the headers of the last commands, and everything that it knows about them. Checks that it notices every change:
headers that are different, gone, or hidden by a new one in an earlier directory, while commands with other options come in between.

usage: daemon_test.py   (HIP_CC picks the compiler; the client is expected next to it)
"""
import os, re, subprocess, sys, tempfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIP_CC = os.path.abspath(os.environ.get("HIP_CC", ROOT + "/build/hip-cc"))
CLIENT = os.path.join(os.path.dirname(HIP_CC), "hip-cc-client")
FILES = 5


def main():
    bad = []
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as out: # a file that is new next to the sources counts as a change
        env = dict(os.environ, HIP_CC_DAEMON_SOCK=d + "/sock", HIP_CC_TRACE="1", HIP_CC_SET_TOKENS="1", HSA_COREDUMP_PATTERN="/dev/null")
        for s in ("first", "second"):
            os.mkdir(f"{d}/{s}")

        def write(name, text):
            open(f"{d}/{name}", "w").write(text)

        def header(value, more=""):
            return f"#pragma once\n#include <stddef.h>\ntypedef struct {{ char c[VALUE + {value}]; }} shared_t;\n{more}enum {{ SHARED = sizeof(shared_t) }};\nint printf(const char *, ...);\n"

        write("second/shared.h", header(0))
        for i in range(FILES):
            write(f"f{i}.c", f'#include "shared.h"\n#ifndef EXTRA\n#define EXTRA 0\n#endif\nstatic shared_t x;\nint main(void) {{ printf("%d\\n", SHARED + (int)sizeof(x) * 1000 + EXTRA + {i} * 1000000); return 0; }}\n')
        daemon = subprocess.Popen([HIP_CC, "--daemon"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(200):
                if os.path.exists(d + "/sock"):
                    break
                time.sleep(0.05)

            def check(what, value, size, kept=None):
                """Compiles all files with -DVALUE=value: shared_t has to have this size. kept: whether its headers are still there"""
                p = subprocess.run([CLIENT, "-c", "-Ifirst", "-Isecond", f"-DVALUE={value}", "--outdir", out, *(f"f{i}.c" for i in range(FILES))], cwd=d, env=env, capture_output=True, text=True, errors="replace", timeout=60)
                if kept is not None and ("cache HIT" in p.stderr) != kept:
                    bad.append(f"{what}: the headers were {'not ' if kept else ''}kept")
                for i in range(FILES):
                    want = f"{size * 1001 + i * 1000000}"
                    link = subprocess.run(["gcc", "-no-pie", f"f{i}.o", "-o", f"f{i}"], cwd=out, capture_output=True, text=True)
                    got = subprocess.run([f"./f{i}"], cwd=out, capture_output=True, text=True).stdout.strip() if link.returncode == 0 else "no program: " + "; ".join(re.findall(r".*error.*", p.stderr))[:200]
                    if got != want:
                        bad.append(f"{what}, f{i}.c: {got} instead of {want}")
                    for f in (f"f{i}.o", f"f{i}"):
                        if os.path.exists(f"{out}/{f}"):
                            os.unlink(f"{out}/{f}")

            for v in (1, 2, 3):
                check(f"new options {v}", v, v, False)
            for v in (1, 2, 3, 1):
                check(f"the same options {v} again", v, v, True)
            write("second/shared.h", header(10))
            for v in (1, 2, 3):
                check(f"a changed header, {v}", v, v + 10, False)
            check("the changed header again", 2, 12, True)
            write("first/shared.h", header(20))
            for v in (1, 3):
                check(f"a header in an earlier directory, {v}", v, v + 20, False)
            os.unlink(d + "/first/shared.h")
            for v in (3, 1):
                check(f"that header is gone, {v}", v, v + 10, False)
            write("second/more.h", "enum { MORE };\n")
            write("second/shared.h", header(0, "#if __has_include(\"optional.h\")\n#include \"optional.h\"\n#endif\n#include \"more.h\"\n"))
            check("a header with another one", 1, 1, False)
            for v in range(4, 10):
                check(f"more options than it keeps, {v}", v, v, False)
            check("the first options again", 1, 1, False)
            check("the last options again", 9, 9, True)

            # Commands that come at once are merged, and the headers of the last one are kept: the macros of each level have to stay apart
            write("level.h", "enum { LEVEL = 100\n#ifdef __OPTIMIZE__\n+ 1\n#endif\n#ifdef __OPTIMIZE_SIZE__\n+ 2\n#endif\n#ifdef __NO_INLINE__\n+ 4\n#endif\n};\n")
            write("level.c", '#include "level.h"\nint main(void) { return LEVEL; }\n')
            levels = [("-O1", "-D__KERNEL__", 101), ("-Os", "-D__KERNEL__", 103), ("-O1", "-DUSER", 104), ("-Os", "-DUSER", 104), ("-O0", "-D__KERNEL__", 104), ("-O2", "-D__KERNEL__", 101)]
            for what, runs in (("at once", [levels * 4]), ("one by one", [[x] for x in levels * 2])):
                for run in runs:
                    ps = [subprocess.Popen([CLIENT, level, define, "-c", "level.c", "-o", f"{out}/l{i}.o"], cwd=d, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for i, (level, define, _) in enumerate(run)]
                    for i, (p, (level, define, want)) in enumerate(zip(ps, run)):
                        p.wait(timeout=60)
                        link = subprocess.run(["gcc", "-no-pie", f"l{i}.o", "-o", f"l{i}"], cwd=out, capture_output=True, text=True)
                        got = subprocess.run([f"./l{i}"], cwd=out).returncode if link.returncode == 0 else "no program"
                        if got != want:
                            bad.append(f"{level} {define}, {what}: {got} instead of {want}")
                        for f in (f"l{i}.o", f"l{i}"):
                            if os.path.exists(f"{out}/{f}"):
                                os.unlink(f"{out}/{f}")
        finally:
            subprocess.run([CLIENT, "--daemon-stop"], env=env, capture_output=True)
            daemon.wait(timeout=20)
    for b in bad[:20]:
        print("FAIL", b)
    print("the daemon has noticed every change" if not bad else f"{len(bad)} mistakes")
    return bool(bad)


sys.exit(main())
