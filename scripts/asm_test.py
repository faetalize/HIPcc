#!/usr/bin/env python3
"""Compares the built-in assembler with GNU as, which is only the reference here.

usage: asm_test.py [--seed N] [files.s ...]
  - every form of every instruction in src/host_x86_table.inc and of the general-purpose and x87 ones,
    with random operands, in 64-bit and 32-bit mode
  - tests/asm: directives, macros, symbols, jump lengths, unwind tables, .S files
  - what has to be an error, and that the message names it
Other .s files to compare can be given instead. HIP_CC=... picks the compiler (default build/hip-cc).
"""
import os, random, re, struct, subprocess, sys, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIP_CC = os.path.abspath(os.environ.get("HIP_CC", ROOT + "/build/hip-cc"))
# as keeps its messages in the locale, and the patterns below match its English ones.
ENV = {**os.environ, "HSA_COREDUMP_PATTERN": "/dev/null", "LC_ALL": "C"}
TMP = tempfile.mkdtemp(prefix="asmtest")
fails = 0


def report(name, problems):
    global fails
    fails += bool(problems)
    print(("FAIL " if problems else "PASS ") + name, *problems[:6], sep="\n     " if problems else "")


def run(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=60, env=ENV)
    return r.returncode, r.stdout + r.stderr


# ---- comparing objects: names instead of indices, and section + offset instead of local symbols ----
def load(path):
    b = open(path, "rb").read()
    if b[4] == 1:   # 32-bit
        shoff, (n, names_at) = struct.unpack_from("<I", b, 32)[0], struct.unpack_from("<HH", b, 48)
        sh = [struct.unpack_from("<10I", b, shoff + 40 * i) for i in range(n)]
    else:
        shoff, (n, names_at) = struct.unpack_from("<Q", b, 40)[0], struct.unpack_from("<HH", b, 60)
        sh = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + 64 * i) for i in range(n)]
    text = lambda o: b[o:b.index(b"\0", o)].decode("latin1")
    names, seen = [], {}
    for s in sh:
        k = text(sh[names_at][4] + s[0])
        seen[k] = seen.get(k, 0) + 1
        names.append(k if seen[k] == 1 else f"{k}#{seen[k]}")
    syms = []
    for s in sh:
        if s[1] == 2:
            raw = b[s[4]:s[4] + s[5]]
            fields = struct.iter_unpack("<IBBHQQ", raw) if b[4] == 2 else ((y[0], *y[3:], *y[1:3]) for y in struct.iter_unpack("<IIIBBH", raw))
            syms = [(text(sh[s[6]][4] + y[0]), *y[1:]) for y in fields]
    out = {}
    for i, s in enumerate(sh):
        if s[1] in (0, 2, 3) or names[i] == ".note.gnu.property":
            continue
        body = b"" if s[1] == 8 else b[s[4]:s[4] + s[5]]
        if s[1] == 4:
            rel = []
            for off, info, add in struct.iter_unpack("<QQq", body):
                name, si, _, shn, val, _ = syms[info >> 32]
                if si >> 4 == 0 and 0 < shn < 0xFF00 and si & 15 not in (6, 10):
                    name, add = f"<{names[shn]}>", add + val
                rel.append((off, info & 0xFFFFFFFF, name, add))
            out["relocations of " + names[s[7]]] = sorted(rel)
        elif s[1] == 9:   # what is added is in the section
            out["relocations of " + names[s[7]]] = sorted((off, info & 0xFF, syms[info >> 8][0] or f"<{names[syms[info >> 8][3]]}>") for off, info in struct.iter_unpack("<II", body))
        elif s[1] == 17:
            w = struct.unpack(f"<{len(body) // 4}I", body)
            out["group " + syms[s[7]][0]] = (w[0], sorted(names[x] for x in w[1:] if sh[x][1] != 4))
        elif s[5] or names[i] not in (".text", ".data", ".bss"):
            out[names[i]] = (s[1], s[2], s[5], s[8], s[9], body)
    for name, info, other, shn, val, size in syms[1:]:
        if info & 15 != 3 and not name.startswith(".L") and not re.search("[\1\2]", name) and name != "_GLOBAL_OFFSET_TABLE_":   # only a note that there will be a GOT
            out["symbol " + name] = (info, other, names[shn] if shn < 0xFF00 else shn, val, size)
    return out


def differences(ref, ours):
    a, b, r = load(ref), load(ours), []
    for k in sorted({*a, *b}):
        x, y = a.get(k), b.get(k)
        if x == y:
            continue
        if k[0] == "." and x and y and x[5] != y[5]:
            i = next((i for i, (p, q) in enumerate(zip(x[5], y[5])) if p != q), min(len(x[5]), len(y[5])))
            r.append(f"{k} at {i:#x}: want {x[5][i:i + 12].hex()}, got {y[5][i:i + 12].hex()}")
        elif isinstance(x, list) and isinstance(y, list):
            r.append(f"{k}: want {[p for p in x if p not in y][:2]}, got {[p for p in y if p not in x][:2]}")
        else:
            r.append(f"{k}: want {str(x)[:90]}, got {str(y)[:90]}")
    return r


def compare(name, source):
    ref, ours = TMP + "/ref.o", TMP + "/ours.o"
    pre = source
    if source.endswith(".S"):
        pre = TMP + "/pre.s"
        rc, log = run("gcc", "-E", source, "-o", pre)
        assert rc == 0, log
    bits = ["--32", "-m32"] if name.startswith("m32") else ["--64", "-m64"]
    rc, log = run("as", bits[0], "-I", os.path.dirname(source) or ".", pre, "-o", ref)
    if rc:
        return report(name, ["GNU as refuses the test: " + log[:300]])
    if os.path.exists(ours):
        os.remove(ours)
    rc, log = run(HIP_CC, bits[1], "-c", source, "-o", ours)
    report(name, differences(ref, ours) if rc == 0 and os.path.exists(ours) else [f"exit code {rc}: {log.strip()[-300:]}"])


# ---- instructions with random operands ----
Q = "rax rcx rdx rbx rsp rbp rsi rdi r8 r9 r10 r11 r12 r13 r14 r15".split()
D = "eax ecx edx ebx esp ebp esi edi".split() + [f"r{i}d" for i in range(8, 16)]
W = "ax cx dx bx sp bp si di".split() + [f"r{i}w" for i in range(8, 16)]
B = "al cl dl bl spl bpl sil dil".split() + [f"r{i}b" for i in range(8, 16)]
CC = "o no b ae e ne be a s ns p np l ge le g c nc z nz nae nb na nbe pe po nge nl ng nle".split()


class Operands:
    def __init__(self, rnd, mode):
        self.r, self.mode, self.regs = rnd, mode, 16 if mode == 64 else 8

    def mem(self, vector=None):
        r = self.r
        names = (D if self.mode == 32 or r.random() < .1 else Q)[:self.regs]
        disp = r.choice(["", "", "0", "8", "-8", "16", "64", "127", "128", "-128", "-129", "512", "0x12345"])
        base, index, scale = r.choice(names), r.choice([n for n in names if n[1:] != "sp"]), r.choice([1, 2, 4, 8])
        if vector:
            return f"{disp}(%{base},%{vector}mm{r.randrange(32 if self.mode == 64 else 8)},{scale})"
        seg = r.choice(["", "", "", "%fs:", "%gs:", "%es:", "%ds:", "%ss:"])
        return seg + r.choice([f"{disp}(%{base})", f"{disp}(%{base},%{index},{scale})", f"{disp}(,%{index},{scale})", f"{disp or 4}(%rip)" if self.mode == 64 else "0x1234"])

    def of(self, kind, top=16):
        r, n = self.r, self.regs
        if kind in "xyz":
            return f"%{kind}mm{r.randrange(min(top, 32 if self.mode == 64 else 8))}"
        if kind in "bwdq":
            return "%" + r.choice({"b": B if self.mode == 64 else B[:4], "w": W[:n], "d": D[:n], "q": Q}[kind])
        if kind in "XYZ":
            return self.mem("xyz"["XYZ".index(kind)])
        return {"m": self.mem, "k": lambda: f"%k{r.randrange(8)}", "n": lambda: f"%mm{r.randrange(8)}", "t": lambda: f"%tmm{r.randrange(8)}", "0": lambda: "%xmm0", "i": lambda: f"${r.choice([0, 1, 5, 17, 127])}"}[kind]()

    def imm(self, size):
        lim = 1 << (8 * min(size, 4) - 1)
        return f"${self.r.choice([0, 1, -1, 127, 128, -128, -129, lim - 1, -lim, self.r.randrange(-lim, lim)])}"


def table_instructions(o):
    r = o.r
    for line in open(ROOT + "/src/host_x86_table.inc"):
        if line[0] != '"':
            continue
        mn, *forms = line[1:].split("\\n")[0].split()
        for form in forms:
            head, lens, ops, attrs = (form.split(":") + [""])[:4]
            if "6" in attrs and o.mode != 64:
                continue
            for l in lens:
                kinds = [k[1:] if l == "-" else "".join({"a": "xyz"[int(l)], "h": "xyz"[int(l) - 1], "e": "xyz"[int(l) - 2], "A": "XYZ"[int(l)], "H": "XYZ"[int(l) - 1], "E": "XYZ"[int(l) - 2]}.get(c, c) for c in k[1:]) for k in ops.split(",") if k]
                if o.mode != 64 and any("q" in k for k in kinds):
                    continue
                for _ in range(2):
                    evex = head[0] == "E"
                    pick = [r.choice(k) for k in kinds]
                    text = [o.of(c, 32 if evex else 16) for c in pick]
                    bcast = re.search(r"B(\d+)", attrs)
                    if evex and r.random() < .5:
                        if bcast and "m" in pick:
                            text[pick.index("m")] += "{1to%d}" % ((16 << int(l)) // int(bcast[1]))
                        elif "m" not in pick and re.search("[rs]", attrs):
                            text.insert(pick[0] == "i", r.choice(["{rn-sae}", "{rd-sae}", "{ru-sae}", "{rz-sae}"]) if "r" in attrs else "{sae}")
                    if "K" in attrs or (re.search("k", attrs) and r.random() < .5):
                        text[-1] += "{%%k%d}" % r.randrange(1, 8) + ("{z}" if "z" in attrs and r.random() < .5 else "")
                    yield ("{evex} " if evex and r.random() < .3 else "{vex} " if head[0] == "v" else "") + mn + " " + ", ".join(text)


def core_instructions(o):
    r, sizes = o.r, [("b", 1), ("w", 2), ("l", 4)] + ([("q", 8)] if o.mode == 64 else [])
    for s, n in sizes:
        reg = lambda: o.of("bwdq"["bwlq".index(s)])
        rm = lambda: r.choice([reg, o.mem])()
        for m in "add or adc sbb and sub xor cmp test mov".split():
            yield f"{m}{s} {o.imm(n)}, {rm()}"
            yield f"{m}{s} {o.imm(n)}, %{dict(b='al', w='ax', l='eax', q='rax')[s]}"
            yield f"{m} {reg()}, {rm()}"
            yield f"{m}{s} {o.mem()}, {reg()}"
        for m in "inc dec not neg mul imul div idiv".split():
            yield f"{m}{s} {rm()}"
        for m in "rol ror rcl rcr shl shr sar".split():
            yield from (f"{m}{s} ${r.randrange(1, 32)}, {rm()}", f"{m}{s} %cl, {rm()}", f"{m}{s} {rm()}", f"{m}{s} $1, {rm()}")
        for m in "xchg xadd cmpxchg".split():
            yield f"{m} {reg()}, {rm()}"
        yield from (f"{p}{m}{s}" for m in ("movs", "stos", "lods") for p in ("", "rep "))
        yield from (f"repne scas{s}", f"repe cmps{s}")
        if n < 8:
            yield from (f"in %dx, %{'al ax eax'.split()[n // 2]}", f"out %{'al ax eax'.split()[n // 2]}, $0x80")
        if n == 1:
            continue
        for m in "bt bts btr btc".split():
            yield from (f"{m}{s} ${r.randrange(16)}, {rm()}", f"{m}{s} {reg()}, {rm()}")
        for m in "shld shrd".split():
            yield from (f"{m}{s} $3, {reg()}, {rm()}", f"{m}{s} %cl, {reg()}, {rm()}")
        yield from (f"{m}{s} {rm()}, {reg()}" for m in "bsf bsr imul popcnt lzcnt tzcnt".split())
        yield from (f"cmov{c}{s} {rm()}, {reg()}" for c in CC)
        yield from (f"imul{s} {o.imm(n)}, {rm()}, {reg()}", f"lea{s} {o.mem()}, {reg()}", f"nop{s} {rm()}")
        yield from (f"mov{x}b{s} {r.choice([lambda: o.of('b'), o.mem])()}, {reg()}" for x in "sz")
        if n > 2:
            yield from (f"mov{x}w{s} {r.choice([lambda: o.of('w'), o.mem])()}, {reg()}" for x in "sz")
            yield from (f"bswap {reg()}", f"movnti {reg()}, {o.mem()}")
    yield from (f"set{c} {r.choice([lambda: o.of('b'), o.mem])()}" for c in CC)
    word = "q" if o.mode == 64 else "d"
    yield from (f"push {o.of(word)}", f"pop {o.of(word)}", f"push {o.mem()}", f"push {o.imm(4)}", f"call *{o.of(word)}", f"jmp *{o.mem()}", "ret", "ret $8", "leave", "cltd", "cwtl", "cbtw", "int $0x80", "push %fs", "pop %gs", "mov %ds, %eax", "mov %eax, %es", "lret", "enter $16, $0", "xlat")
    yield from (f"mov %cr3, {o.of(word)}", f"mov {o.of(word)}, %dr7", f"lar %ax, %ecx", f"sldt {o.of('d')}", f"str {o.of('w')}", f"lss {o.mem()}, %ecx")
    if o.mode == 64:
        yield from (f"movabs $0x123456789abcdef0, {o.of('q')}", "movabs 0x123456789abcdef0, %al", f"mov $0x80000000, {o.of('q')}", f"movslq {o.of('d')}, {o.of('q')}", "cqto", "cltq", "iretq", "sysretq", "swapgs", "mov %cr8, %r9", f"mov %ah, {o.of('b') if False else '%cl'}")
    for m in "flds fldl fldt fildl fildq filds fstps fstpl fstpt fistpl fistpq fisttpl fldcw fnstcw fstcw fnstsw fnstenv fldenv fnsave frstor fbld fbstp".split() + [f"f{i}{a}{s}" for a in "add mul com comp sub subr div divr".split() for i, t in (("", "sl"), ("i", "sl")) for s in t]:
        yield f"{m} {o.mem()}"
    for m in "fadd fmul fsub fsubr fdiv fdivr".split():
        yield from (f"{m} %st({r.randrange(8)}), %st", f"{m} %st, %st({r.randrange(1, 8)})", f"{m}p %st, %st({r.randrange(1, 8)})", f"{m}p")
    yield from (f"{m} %st({r.randrange(8)}){t}" for m, t in [("fld", ""), ("fstp", ""), ("fxch", ""), ("ffree", ""), ("fucomi", ", %st"), ("fucomip", ", %st"), ("fcomi", ", %st"), ("fcmovb", ", %st"), ("fcmovnbe", ", %st")])
    yield from "fld1 fldz fldpi fchs fabs fsqrt fsin fcos fpatan fyl2x fscale frndint fprem fxam ftst fninit fnclex finit fwait fnstsw".split()


def instructions(seed, mode):
    o = Operands(random.Random(seed), mode)
    lines = [l.strip() for l in [*table_instructions(o), *core_instructions(o)]]
    f, head = f"{TMP}/insn{mode}.s", f".code{mode}\n"
    open(f, "w").write(head + "\n".join(lines) + "\n")
    _, log = run("as", "--64", f, "-o", TMP + "/x.o")
    bad = {int(m) - 2 for m in re.findall(r"\.s:(\d+): Error", log)}   # operands that don't go together
    lines = [l for i, l in enumerate(lines) if i not in bad]
    open(f, "w").write(head + "".join(f".balign 32, 0\n{l}\n" for l in lines))
    rc, log = run("as", "--64", f, "-o", TMP + "/ref.o")
    assert rc == 0, log[:500]
    rc, log = run(HIP_CC, "-c", f, "-o", TMP + "/ours.o")
    problems = []
    if rc:
        problems = [f"exit code {rc}: " + next((l for l in log.split("\n") if "error" in l), log)[-300:]]
    else:
        a, b = load(TMP + "/ref.o"), load(TMP + "/ours.o")
        x, y = a[".text"][5], b[".text"][5]
        problems = [f"{l}: want {x[32 * i:32 * i + 16].hex()}, got {y[32 * i:32 * i + 16].hex()}" for i, l in enumerate(lines) if x[32 * i:32 * i + 32] != y[32 * i:32 * i + 32]]
    report(f"{len(lines)} instructions in {mode}-bit mode (seed {seed})", problems)


# Part of the message | assembly
ERRORS = r"""
no such instruction: `fnord'|fnord %eax
directive `.fnord' is not supported|.fnord 1
`.intel_syntax'|.intel_syntax noprefix
`.altmacro'|.altmacro
bad register `%rex'|mov %rex, %rax
operand type mismatch for `add'|add %eax, %rcx
incorrect register used|addl %rax, %rcx
operand type mismatch for `addq'|addq $0x80000000, %rax
operand type mismatch for `imul'|imul %cr3, %eax
%ah|mov %ah, %sil
can't be locked|lock mov %eax, (%rax)
can't be locked|lock addl $1, %eax
displacement out of range|mov 0x80000000(%rax), %eax
not a memory operand|mov (%rax,%rsp), %eax
not a memory operand|mov (%rax,%ecx), %eax
scale|mov (%rax,%rcx,3), %eax
vector of addresses|mov (%rax,%xmm1), %eax
operand type mismatch for `vpaddb'|vpaddb %xmm1, %ymm2, %ymm3
operand type mismatch for `vaddps'|vaddps {rn-sae}, %ymm1, %ymm2, %ymm3
operand type mismatch for `paddb'|paddb %xmm16, %xmm1
without `*'|jmp %rax
not supported in 64-bit mode|into
can't be used here|.code32; mov %rax, %rax
needs 64-bit mode|.code32; {rex} mov %eax, %eax
already defined|a: nop; a: nop
never defined|jmp 1f
no label `1' before|jmp 1b
too far away|jrcxz 1f; .skip 200; 1:
known here|.if a - b; .endif
`.endif'|.if 1
`.endm'|.endm
its end|.macro m; nop
`.err'|.err
the message|.error "the message"
too many arguments|.macro m a; .endm; m 1, 2
needs a value for `a'|.macro m a:req; .endm; m
not a constant|a: .skip b - a; .data; b:
can't go backwards|.skip 8; .org 4
sizes depend on each other|a: .skip 16 - (b - a) + 1; b:
negative size|a: .skip 4; b: .skip a - b
division by zero|.long 1/0
two other sections|.data; a: .section .x; b: .section .y; .long a - b
can't be computed|.long und * 2
no relocation|.byte und@GOTPCREL
fit in 64 bits|.quad 0x12345678901234567
which has none|.bss; .long 1
without `.pushsection'|.popsection
without `.cfi_startproc'|.cfi_endproc
unknown escape|.ascii "\q"
""".strip().split("\n")


def errors():
    problems = []
    for l in ERRORS:
        want, code = l.split("|", 1)
        f, o = TMP + "/bad.s", TMP + "/bad.o"
        open(f, "w").write(code + "\n")
        rc, log = run(HIP_CC, "-c", f, "-o", o)
        if rc != 1 or want not in log or os.path.exists(o):
            problems.append(f"{code}: exit code {rc}, {log.strip()[-200:]!r}, wanted {want!r}")
        if os.path.exists(o):
            os.remove(o)
    report(f"{len(ERRORS)} errors", problems)


def main():
    args = sys.argv[1:]
    seed = int(args[1]) if args[:1] == ["--seed"] else 1
    files = args[2:] if args[:1] == ["--seed"] else args
    if not files:
        instructions(seed, 64)
        instructions(seed, 32)
        errors()
        report("no other assembler is named in the compiler", ["it contains /usr/bin/as"] if b"/usr/bin/as\0" in open(HIP_CC, "rb").read() else [])
        files = sorted(ROOT + "/tests/asm/" + f for f in os.listdir(ROOT + "/tests/asm") if f.endswith((".s", ".S")))
    for f in files:
        compare(os.path.basename(f), f)
    subprocess.run(["rm", "-r", TMP])
    print(f"{fails} failed" if fails else "all passed")
    sys.exit(bool(fails))


main()
