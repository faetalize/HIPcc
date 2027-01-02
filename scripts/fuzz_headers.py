#!/usr/bin/env python3
"""Compares the preprocessor with gcc's on many files that use the same headers, each in another state.

What a header does is recorded once and replayed for other files, which leave the recording where a macro is different (see PpP1Act in
src/gpu_preprocess.hpp). Random headers include each other, and define, undefine and ask for the same few macros. The files of a round
include them in any order, with other macros defined, and go to the compiler in one command, a few at a time so that later ones use the
recordings of earlier ones.

usage: fuzz_headers.py [first seed] [rounds]   (HIP_CC picks the compiler)
"""
import os, random, re, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fuzz_pp import tokens  # noqa: E402

HIP_CC = os.path.abspath(os.environ.get("HIP_CC", ROOT + "/build/hip-cc"))
MACROS = [f"M{i}" for i in range(8)]
FILES, HEADERS = 24, 14


def condition(r):
    m, n, guard = r.choice(MACROS), r.choice(MACROS), f"H{r.randrange(HEADERS)}_H"
    return r.choice([f"#ifdef {m}", f"#ifndef {m}", f"#ifdef {guard}", f"#if {m} > {r.randrange(4)}", f"#if defined({m}) && !defined {n}", f"#if defined {m} || {n} == 2", f"#if ADD({m}, {n}) > 3",
                     f"#if {m} + 0 == {n} + 0", f"#if !defined({guard})", f"#if __has_include(\"h{r.randrange(HEADERS + 3)}.h\") && {m}", f"#if defined(ADD) && CAT(M, {r.randrange(8)}) < 3", f"#if __GNUC__ > {m}", f"#if {r.randrange(2)}"])


def text(r, name, depth=0):
    """A piece of a header or a file. Every line of text has a name of its own and shows some macros."""
    out = []
    for _ in range(r.randint(2, 7)):
        k, m = r.random(), r.choice(MACROS)
        name[1] += 1
        if k < 0.30:
            out.append(f"{name[0]}_{name[1]} {m} {r.choice(MACROS)} __LINE__;")
        elif k < 0.45:
            out += [f"#undef {m}"] * (r.random() < 0.9) + [f"#define {m} {r.choice([str(r.randrange(5)), str(r.randrange(5)), '(1 + 1)', r.choice(MACROS[:3])])}"]
        elif k < 0.52:
            out.append(f"#undef {m}")
        elif k < 0.60:
            out += [f"#define {name[0]}_D{name[1]}_{i} {i}" for i in range(r.choice([1, 3, 40]))]
        elif k < 0.80:
            out.append(f'#include "h{r.randrange(HEADERS)}.h"')
        elif k < 0.84 and name[0].startswith("h"):
            out.append(f"ADD({name[0]}, (")  # a call that goes on behind a directive
            out += [condition(r), "1", "#else", "2", "#endif", "))"]
        elif depth < 3:
            out.append(condition(r))
            out += text(r, name, depth + 1)
            for _ in range(r.choice([0, 0, 1, 2])):
                c = condition(r)
                out.append("#elif " + c[4:] if c.startswith("#if ") else f"#elif defined({m})")
                out += text(r, name, depth + 1)
            if r.random() < 0.5:
                out += ["#else"] + text(r, name, depth + 1)
            out.append("#endif")
    return out


def make(d, seed):
    r = random.Random(seed)
    for h in range(HEADERS):
        body, kind = text(r, [f"h{h}", 0]), r.random()
        if kind < 0.75:
            body = [f"#ifndef H{h}_H", f"#define H{h}_H"] + body + ["#endif"]
        elif kind < 0.9:
            body = ["#pragma once"] + body
        else:  # can be read several times, but not by itself without end
            body = [f"#ifndef H{h}_BUSY", f"#define H{h}_BUSY"] + body + [f"#undef H{h}_BUSY", "#endif"]
        open(f"{d}/h{h}.h", "w").write("\n".join(body) + "\n")
    for f in range(FILES):
        s = ["#define ADD(a, b) a + b", "#define CAT_(a, b) a##b", "#define CAT(a, b) CAT_(a, b)"]
        s += [f"#define {m} {r.randrange(5)}" for m in MACROS if r.random() < 0.4]
        if r.random() < 0.3:
            s += text(r, [f"f{f}", 0])
        s += [f'#include "h{h}.h"' for h in r.sample(range(HEADERS), r.randint(2, 6))] + text(r, [f"f{f}", 100])
        open(f"{d}/f{f}.c", "w").write("\n".join(s) + f"\nend_of_f{f};\n")


def main():
    first, rounds = (int(a) for a in (sys.argv[1:] + ["1", "20"][len(sys.argv) - 1:])[:2])
    bad = same = 0
    replayed = [0, 0]
    for seed in range(first, first + rounds):
        with tempfile.TemporaryDirectory() as d:
            make(d, seed)
            want = {}
            for f in range(FILES):
                g = subprocess.run(["gcc", "-E", "-P", f"f{f}.c"], cwd=d, capture_output=True, text=True)
                if g.returncode == 0:
                    want[f] = tokens(g.stdout)
            names = [f"f{f}.c" for f in want]
            for size in (len(names), 7):
                p = subprocess.run([HIP_CC, "-E", "-P", "--batch-size", str(size), *names], cwd=d, capture_output=True, text=True, errors="replace", timeout=60, env=dict(os.environ, HIP_CC_TRACE="1"))
                for n in re.findall(r"p1hdr\[hit=(\d+) left=(\d+)", p.stderr):
                    replayed[0] += int(n[0]); replayed[1] += int(n[1])
                parts = re.split(r"(end_of_f\d+;)", p.stdout)
                texts = {int(re.search(r"\d+", parts[i + 1]).group()): parts[i] + parts[i + 1] for i in range(0, len(parts) - 1, 2)}
                for f, w in want.items():
                    t = tokens(texts.get(f, ""))
                    if t == w:
                        same += 1
                        continue
                    bad += 1
                    if bad <= 5:
                        i = next((i for i, (a, b) in enumerate(zip(t, w)) if a != b), min(len(t), len(w)))
                        print(f"seed {seed}, f{f}.c, {size} at a time: token {i} is {' '.join(t[i:i + 6])!r} instead of {' '.join(w[i:i + 6])!r} ")
    print(f"{same} the same, {bad} different; {replayed[0]} headers replayed, {replayed[1]} left on the way")
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
