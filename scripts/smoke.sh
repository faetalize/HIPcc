#!/usr/bin/env bash
# Compiles each tests/smoke program and checks its exit code. Programs are
# compiled one at a time because they share one GPU; a hung kernel would
# otherwise take the other cases down with it.
cd "$(dirname "$0")/.." || exit 1
export HSA_COREDUMP_PATTERN=/dev/null # a crash dump of the GPU is gigabytes
ld="${HIP_LD:-./build/hip-ld}"
declare -A want=([ret]=42 [calls]=55 [macros]=100 [hello]=0 [sections]=46 [braced_strings]=0 [big_tables]=0 [nested_logic]=0 [main_noreturn]=0 [bitfield_init]=0 [int_literals]=0 [big_struct]=0 [nested_structs]=0 [macro_self]=0 [bitfield_types]=0 [postfix_ops]=0 [cond_types]=0 [shadowed_names]=0 [known_values]=0 [big_function]=0 [vla]=0 [split_goto]=0 [gnu_inline]=0 [call_abi]=0 [wide_numbers]=0 [cleanup_scopes]=0 [thread_local]=0 [constructors]=0 [vector_types]=0 [asm_operands]=0 [builtin_calls]=0 [computed_goto]=0 [unusual_valid]=0 [aligned_locals]=0 [sse_builtins]=0 [asm_file_scope]=0)
mkdir -p build/smoke; fail=0
for t in ret calls macros hello sections braced_strings big_tables nested_logic main_noreturn bitfield_init int_literals big_struct nested_structs macro_self bitfield_types postfix_ops cond_types shadowed_names known_values big_function call_abi wide_numbers cleanup_scopes thread_local constructors vector_types asm_operands builtin_calls computed_goto unusual_valid aligned_locals sse_builtins vla gnu_inline split_goto asm_file_scope; do
    rm -f "build/smoke/$t"
    timeout "${SMOKE_TIMEOUT:-12}" "${HIP_CC:-./build/hip-cc}" "tests/smoke/$t.c" -lm -o "build/smoke/$t" > "build/smoke/$t.log" 2>&1; rc=$?
    if [ $rc -ne 0 ] || [ ! -x "build/smoke/$t" ]; then echo "FAIL $t: compiler rc=$rc"; tail -4 "build/smoke/$t.log"; fail=1; continue; fi
    timeout 5 "build/smoke/$t" > "build/smoke/$t.out" 2>&1; got=$?
    if [ $got -eq "${want[$t]}" ]; then echo "PASS $t"; else echo "FAIL $t: exit $got, want ${want[$t]}"; fail=1; fi
done

# Batch case: 20 files share a large header that only makes sense after a small one.
# Sharing its compiled form without the small one turned its struct members into globals. The names of variables
# that only exist in the operand of typeof have to be found there too.
d=build/smoke/batch; mkdir -p $d/out
printf '#ifndef TYPES_H\n#define TYPES_H\n#define MARK(x)\ntypedef struct node *node_ptr;\n#endif\n' > $d/types.h
{ printf '#ifndef BIG_H\n#define BIG_H\nstruct MARK(()) node { int member; node_ptr next; };\ntypedef node_ptr *node_list;\n'
  for i in $(seq 2000); do echo "extern int declared_$i(node_ptr first, node_list rest); /* padding */"; done
  echo 'static inline int block_type(int *a) { typeof(({ typeof(a) in_block = a; *in_block; })) v = *a; return v; }'; echo '#endif'; } > $d/big.h
main='int main(void){int s=0;'; protos=
for i in $(seq 20); do
    # value() is only static because of its first declaration; 20 global ones would clash.
    printf '/* file %d */\n#include "types.h"\n#include "big.h"\nstatic int value(void);\nint f%d(void){struct node n={value(),0};node_ptr p=&n;return block_type(&p->member);}\nint value(void){return %d;}\n' $i $i $i > $d/f$i.c
    protos+="int f$i(void);"; main+="s+=f$i();"
done
# More macros, and more pieces of text between directives, than the initial tables hold.
{ for i in $(seq 17000); do echo "#define M_$i $i"; done; echo '#define ADD(x) +x'; echo 'int macros(void){return 0 ADD(M_1) ADD(M_17000);}'; } > $d/macros.c
{ echo 'int chunk(void){int n=0;'; for i in $(seq 10000); do printf '#if 1\nn++;\n#else\nn=0;\n#endif\n'; done; echo 'return n;}'; echo 'int after_chunks(void){return 7;}'; } > $d/chunks.c
echo "$protos int macros(void);int chunk(void);int after_chunks(void);$main return macros()==17001&&chunk()==10000&&after_chunks()==7?s:1;}" > $d/main.c
timeout "${SMOKE_TIMEOUT:-12}" "${HIP_CC:-./build/hip-cc}" --outdir $d/out $d/*.c > $d/log 2>&1; rc=$?
if [ $rc -ne 0 ]; then echo "FAIL batch: compiler rc=$rc"; tail -2 $d/log; fail=1
elif nm $d/out/*.o | grep -qE ' [BDC] (member|node_list|next)$'; then echo "FAIL batch: struct members became variables"; fail=1
elif ! $ld $d/out/*.o -o $d/exe 2> $d/link; then echo "FAIL batch: $(grep -m1 -E 'multiple|undefined' $d/link)"; fail=1
else $d/exe; got=$?; [ $got -eq 210 ] && echo "PASS batch" || { echo "FAIL batch: exit $got, want 210"; fail=1; }; fi

# The same program has to give the same object every time; a race between two cores shows up as a few that differ.
n=$(for i in $(seq 24); do
    "${HIP_CC:-./build/hip-cc}" -c tests/smoke/shared_types.c -o build/smoke/shared_types.o > build/smoke/shared_types.log 2>&1
    $ld build/smoke/shared_types.o -o build/smoke/shared_types && build/smoke/shared_types; echo "$? $(md5sum < build/smoke/shared_types.o)"
done | sort | uniq -c)
if [ "$(wc -l <<< "$n")" -eq 1 ] && [[ $n == *" 24 0 "* ]]; then echo "PASS shared_types"; else echo "FAIL shared_types: want 24 equal objects that exit 0, got:"; echo "$n"; fail=1; fi

# Batch case: structs in each file that hold structs from a shared header.
d=build/smoke/layout; mkdir -p $d/out
{ printf '#ifndef SHARED_H\n#define SHARED_H\n'
  for i in $(seq 2000); do echo "struct h$i { char c; long v[$((i % 7 + 1))]; }; /* large enough to be worth sharing */"; done; echo '#endif'; } > $d/shared.h
main='int main(void){return '; protos=
for i in $(seq 20); do
    { echo '#include "shared.h"'; checks=
      for k in $(seq 60); do
          n=$(((k * 31 + i * 97) % 2000 + 1))
          echo "struct t$k { struct h$n h; int x; }; struct u$k { struct t$k t; char y; }; struct w$k { struct u$k u; char tail; };"
          checks+="{struct w$k w; if (&w.tail - (char *)&w != $((8 * (n % 7 + 4)))) return $k;}"
      done
      echo "int f$i(void){$checks return 0;}"; } > $d/f$i.c
    protos+="int f$i(void);"; main+="f$i()+"
done
echo "$protos $main 0;}" > $d/main.c
timeout "${SMOKE_TIMEOUT:-12}" "${HIP_CC:-./build/hip-cc}" --outdir $d/out $d/*.c > $d/log 2>&1; rc=$?
if [ $rc -ne 0 ] || ! $ld $d/out/*.o -o $d/exe 2> $d/link; then echo "FAIL layout: compiler rc=$rc"; tail -2 $d/log; fail=1
else $d/exe; got=$?; [ $got -eq 0 ] && echo "PASS layout" || { echo "FAIL layout: exit $got, want 0"; fail=1; }; fi
# Only what a file uses may be undefined in its object; a linker looks for every such symbol.
d=build/smoke/undefined; mkdir -p $d
printf 'extern int unused_var, used_var; int unused_fn(void), used_fn(void);\nint f(void) { return used_var + used_fn(); }\n' > $d/a.c
timeout "${SMOKE_TIMEOUT:-12}" "${HIP_CC:-./build/hip-cc}" -c $d/a.c -o $d/a.o > $d/log 2>&1
got=$(nm -u $d/a.o | awk '{print $2}' | sort | xargs)
if [ "$got" = "used_fn used_var" ]; then echo "PASS undefined"; else echo "FAIL undefined: got '$got', want 'used_fn used_var'"; fail=1; fi

# A file of tables without a function refers to names of other files.
d=build/smoke/tables; mkdir -p $d
printf 'int f(void); int g(void);\nstruct s { long k; int (*f)(void); } t = { 5, f };\nint (*u[])(void) = { f, g };\n' > $d/a.c
timeout "${SMOKE_TIMEOUT:-12}" "${HIP_CC:-./build/hip-cc}" -c $d/a.c -o $d/a.o > $d/log 2>&1
got=$(nm -u $d/a.o | awk '{print $2}' | sort | xargs)
if [ "$got" = "f g" ]; then echo "PASS tables"; else echo "FAIL tables: undefined are '$got', want 'f g'"; fail=1; fi

# More declarations than the initial table holds: none may push out a function.
d=build/smoke/many_decls; mkdir -p $d
{ for i in $(seq 30000); do echo "extern int decl_$i(int);"; done; echo 'static int one(void) { return 1; }'; echo 'int main(void) { return one() - 1; }'; } > $d/a.c
if timeout "${SMOKE_TIMEOUT:-12}" "${HIP_CC:-./build/hip-cc}" $d/a.c -o $d/exe > $d/log 2>&1 && $d/exe; then echo "PASS many_decls"; else echo "FAIL many_decls: $(tail -1 $d/log)"; fail=1; fi

# Batch case: a function in a shared header that declares a union of its own.
d=build/smoke/header_types; mkdir -p $d/out
{ printf '#ifndef H_H\n#define H_H\nunion g { int code; long ops[4]; };\n'
  for i in $(seq 3000); do echo "extern int declared_$i(union g *first, const union g *rest); /* large enough to be worth sharing */"; done
  echo 'static inline long op(const union g *x, unsigned i) { return ((__extension__(union { const union g *from; union g *to; })x).to)->ops[i]; }'; echo '#endif'; } > $d/h.h
main='int main(void) { union g x = { .ops = { 1, 2, 3, 4 } }; return '; protos='#include "h.h"'$'\n'
for i in $(seq 20); do printf '#include "h.h"\nlong f%d(union g *x) { return op(x, %d); }\n' $i $((i % 4)) > $d/f$i.c; protos+="long f$i(union g *);"; main+="f$i(&x) + "; done
echo "$protos $main 0; }" > $d/main.c
timeout "${SMOKE_TIMEOUT:-12}" "${HIP_CC:-./build/hip-cc}" --outdir $d/out $d/*.c > $d/log 2>&1; rc=$?
if [ $rc -ne 0 ] || ! $ld $d/out/*.o -o $d/exe 2> $d/link; then echo "FAIL header_types: compiler rc=$rc"; tail -2 $d/log; fail=1
else $d/exe; got=$?; [ $got -eq 50 ] && echo "PASS header_types" || { echo "FAIL header_types: exit $got, want 50"; fail=1; }; fi

# Batch case: a macro of the shared header expands to 700 KB, with other text in each file. The first try does not fit
# the usual buffer. b.c is looked up after a.c is done only when thousands of other pieces are shared too.
d=build/smoke/large_text; mkdir -p $d/out
{ printf '#define ROW'; printf ' T,%.0s' $(seq 1000); printf '\nstatic const char *const big[] = {'; printf 'ROW %.0s' $(seq 70); echo '};'; } > $d/big.h
{ echo '#define P(x) x'; for i in $(seq 60); do printf '#ifndef NOT_%d\nextern int P(e%d);\n#endif\n' $i $i; done; } > $d/small.h
for i in $(seq 60); do printf '#include "small.h"\nint x%d(void) { return %d; }\n' $i $i; done | split -l 2 -d --additional-suffix=.c - $d/x
for i in a b; do printf '#define T "%s"\n#include "big.h"\nint %s(void) { return big[5][0]; }\n' $i$i$i$i $i; done | split -l 3 -d --additional-suffix=.c - $d/big
echo "int a(void); int b(void); int main(void) { return a() == 'a' && b() == 'b' ? 0 : 1; }" > $d/main.c
timeout "${SMOKE_TIMEOUT:-12}" "${HIP_CC:-./build/hip-cc}" --outdir $d/out $d/big0*.c $d/main.c $d/x*.c > $d/log 2>&1; rc=$?
if [ $rc -ne 0 ]; then echo "FAIL large_text: compiler rc=$rc"; tail -2 $d/log; fail=1
elif $ld $d/out/*.o -o $d/exe 2> $d/link && $d/exe; then echo "PASS large_text"; else echo "FAIL large_text: a file got the text of another one"; fail=1; fi

# Compilers that run at the same time, as with `make -j`, take turns on the GPU.
export G="${HIP_CC:-./build/hip-cc}"
got=$(seq 16 | xargs -P8 -I{} bash -c 'timeout 60 $G -c tests/smoke/calls.c -o build/smoke/parallel{}.o > /dev/null 2>&1; echo $?' | sort | uniq -c | xargs)
if [ "$got" = "16 0" ]; then echo "PASS parallel"; else echo "FAIL parallel: exit codes (count, code) $got"; fail=1; fi

# With a daemon, commands for one file each that arrive together run as one batch. Each still has its own macros, include
# directories, __FILE__, dependency file, messages and exit code. There are enough files for a shared header.
d=$PWD/build/smoke/merged; rm -rf $d; mkdir -p $d/own1 $d/own2 $d/out
{ echo '#ifndef BIG_H'; echo '#define BIG_H'; for i in $(seq 3000); do echo "extern int declared_$i(int first, long rest); /* long enough to be worth sharing */"; done; echo '#endif'; } > $d/big.h
for i in 1 2; do echo "#define OWN $i" > $d/own$i/own.h; done
main='int main(void){return '; protos=
for i in $(seq 40); do
    printf '#include "big.h"\n#include "own.h"\nint f%d(void){ return (NAME == %d) + (OWN == %d) + (sizeof(__FILE__) == sizeof("f%d.c")) + (__COUNTER__ == 0); }\n' $i $i $((i % 2 + 1)) $i > $d/f$i.c
    protos+="int f$i(void);"; main+="f$i()+"
done
# Headers that test what is different: the value of a macro, whether there is one, and the same in an -include header
printf '#include "big.h"\n#if NAME %% 3 == 0\nenum { THIRD = 1 };\n#else\nenum { THIRD = 0 };\n#endif\n#ifdef MAYBE\nenum { HAS = 1 };\n#else\nenum { HAS = 0 };\n#endif\n' > $d/tests.h
printf '#if NAME == 2\nenum { SECOND = 1 };\n#else\nenum { SECOND = 0 };\n#endif\n' > $d/forced.h
for i in $(seq 24); do
    printf '#include "tests.h"\nint g%d(void){ return EQ(THIRD, %d) + EQ(HAS, %d); }\n' $i $((i % 3 == 0)) $((i % 2)) > $d/g$i.c
    protos+="int g$i(void);"; main+="g$i()+"
done
for i in $(seq 4); do printf 'int h%d(void){ return SECOND == %d; }\n' $i $((i == 2)) > $d/h$i.c; protos+="int h$i(void);"; main+="h$i()+"; done
# Assembly files are preprocessed together, too. Two of them have something to say.
for i in $(seq 6); do
    printf '#include "own.h"\n#ifdef __ASSEMBLER__\n.globl s%d\ns%d: mov $(NAME == %d && OWN == %d), %%eax\n ret # it'"'"'s a comment\n#endif\n.section .note.GNU-stack,"",@progbits\n' $i $i $i $((i % 2 + 1)) > $d/s$i.S
    protos+="int s$i(void);"; main+="s$i()+"
done
printf '#include "own.h"\nmov %%eax, %%eax\nno_such_instruction\n' > $d/broken_as.S
printf '#include "own.h"\n#warning look here\nnop\n' > $d/warned_as.S
echo "$protos ${main}0==218?0:1;}" > $d/main.c
printf '#include "big.h"\nint broken(void) { return undeclared; }\n' > $d/broken.c
printf '#include "big.h"\n#warning look here\nint warned(void) { return 0; }\n' > $d/warned.c
client="$(dirname "${HIP_CC:-./build/hip-cc}")/hip-cc-client"; client=$(realpath "$client"); bad=
printf '#include "big.h"\nvoid bad_asm(void) { __asm__("no_such_instruction"); }\n' > $d/bad_asm.c
# A header for both, in which a `$` is part of a name in C, but not in assembly
printf '#define SEVEN 7\n#ifdef __ASSEMBLER__\n.macro seven\n mov $SEVEN, %%eax\n.endm\n#else\nstatic int seven(void) { int v; __asm__("mov $7, %%0" : "=r"(v)); return v; }\n#endif\n' > $d/both.h
printf '#include "both.h"\nint in_c(void) { return seven() == 7; }\n' > $d/both_c.c
printf '#include "both.h"\n.globl in_as\nin_as: seven\n ret\n.section .note.GNU-stack,"",@progbits\n' > $d/both_as.S
echo 'int in_c(void), in_as(void); int main(void) { return !(in_c() && in_as() == 7); }' > $d/both_main.c
# Options that change the code or what is predefined: in one batch with the others, a file becomes the same object as on its own.
kinds=("" "-mcmodel=kernel -fno-PIE" "-fno-PIC" "-fPIC" "-ffreestanding" "-mno-sse" "-include extra.h" "-include extra.h -D__PIC__=9" "-D__KERNEL__ -fshort-wchar" "-funsigned-char")
printf '#pragma GCC visibility push(hidden)\n#define EXTRA 1\n' > $d/extra.h
printf '#include "big.h"\n#ifndef __PIC__\n#define __PIC__ 0\n#endif\n#ifdef __code_model_kernel__\n#define MODEL 1\n#else\n#define MODEL 0\n#endif\n#ifndef EXTRA\n#define EXTRA 0\n#endif\n' > $d/kind.h
for i in $(seq 30); do
    printf '#include "kind.h"\nextern int there; typedef __builtin_va_list list;\nint k%d(int n, ...) { list l; __builtin_va_start(l, n); int v = __builtin_va_arg(l, int); __builtin_va_end(l); return v + there + __PIC__ * 2 + MODEL * 32 + __STDC_HOSTED__ * 64 + EXTRA * 128 + (int)sizeof(L"ab") + (char)(200 + n) + '"'\\\\377'"'; }\n' $i > $d/k$i.c
done
# Small batches, so that some files are done when another one turns out to be broken
alone=$(realpath "${HIP_CC:-./build/hip-cc}"); export HIP_CC_DAEMON_SOCK=$d/sock; HIP_CC_UNITS=8 "$alone" --daemon --daemon-sock $d/sock > /dev/null 2> $d/daemon.log & 
for i in $(seq 100); do [ -S $d/sock ] && break; sleep 0.05; done
(cd $d && for i in $(seq 40); do timeout 20 "$client" -DNAME=$i -I$d/own$((i % 2 + 1)) -MMD -MF out/f$i.d -c f$i.c -o out/f$i.o > out/f$i.log 2>&1 & done
 for i in $(seq 24); do m=; [ $((i % 2)) = 1 ] && m=-DMAYBE; timeout 20 "$client" -DNAME=$i $m "-DEQ(a,b)=((a) == (b))" -I$d/own1 -c g$i.c -o out/g$i.o > out/g$i.log 2>&1 & done
 for i in $(seq 4); do timeout 20 "$client" -DNAME=$i $(for k in 1 2 3 4 5 6 7 8; do echo "-include own$((k % 2 + 1))/own.h"; done) -include forced.h -c h$i.c -o out/h$i.o > out/h$i.log 2>&1 & done
 for i in $(seq 6); do timeout 20 "$client" -DNAME=$i -I$d/own$((i % 2 + 1)) -MMD -MF out/s$i.d -c s$i.S -o out/s$i.o > out/s$i.log 2>&1 & done
 for i in $(seq 30); do timeout 20 "$client" ${kinds[i % 10]} -MMD -MF out/k$i.d -c k$i.c -o out/k$i.o > out/k$i.log 2>&1 & done
 for i in broken_as warned_as; do { timeout 20 "$client" -DNAME=0 -I$d/own1 -c $i.S -o out/$i.o > out/$i.log 2>&1; echo $? > out/$i.rc; } & done
 for i in broken warned bad_asm; do { timeout 20 "$client" -DNAME=0 -I$d/own1 -c $i.c -o out/$i.o > out/$i.log 2>&1; echo $? > out/$i.rc; } & done; wait)
(cd $d && timeout 20 "$client" main.c out/[fgh]*.o out/s[1-6].o -o exe > link.log 2>&1 && ./exe) || { bad=1; echo "FAIL merged: the program: $(cat $d/out/[fghs]*.log $d/link.log | head -3)"; }
[ "$(cat $d/out/broken_as.rc)" = 1 ] && grep -q 'broken_as.S:3.*no_such_instruction' $d/out/broken_as.log && [ ! -e $d/out/broken_as.o ] || { bad=1; echo "FAIL merged: the broken assembly: $(cat $d/out/broken_as.log)"; }
[ "$(cat $d/out/warned_as.rc)" = 0 ] && grep -q 'warned_as.S:2.*look here' $d/out/warned_as.log && [ -s $d/out/warned_as.o ] || { bad=1; echo "FAIL merged: the assembly with a warning: $(cat $d/out/warned_as.log)"; }
[ "$(tr -d '\\\n' < $d/out/s1.d | xargs -n1 | LC_ALL=C sort | xargs)" = "$d/own2/own.h out/s1.o: s1.S" ] || { bad=1; echo "FAIL merged: dependencies of assembly: $(cat $d/out/s1.d)"; }
for i in $(seq 40); do
    want="$d/own$((i % 2 + 1))/own.h big.h f$i.c out/f$i.o:"; got=$(tr -d '\\\n' < $d/out/f$i.d | xargs -n1 | LC_ALL=C sort | xargs)
    [ "$got" = "$want" ] || { bad=1; echo "FAIL merged: dependencies: $got, want $want"; break; }
done
[ "$(cat $d/out/broken.rc)" = 1 ] && grep -q 'broken.c:2.*not declared' $d/out/broken.log || { bad=1; echo "FAIL merged: the broken file: $(cat $d/out/broken.log)"; }
[ "$(cat $d/out/bad_asm.rc)" = 1 ] && grep -q 'no_such_instruction' $d/out/bad_asm.log && [ ! -e $d/out/bad_asm.o ] || { bad=1; echo "FAIL merged: the bad asm: $(cat $d/out/bad_asm.log)"; }
[ "$(ls $d/out/f*.o | wc -l)" = 40 ] || { bad=1; echo "FAIL merged: $(ls $d/out/f*.o | wc -l) of 40 objects are there"; }
[ "$(cat $d/out/warned.rc)" = 0 ] && grep -q 'warned.c:2.*look here' $d/out/warned.log || { bad=1; echo "FAIL merged: the warning: $(cat $d/out/warned.log)"; }
[ -z "$(cat $d/out/[fghk]*.log $d/out/s[1-6].log)" ] || { bad=1; echo "FAIL merged: messages of other files: $(cat $d/out/[fgh]*.log | head -3)"; }
for i in $(seq 30); do
    (cd $d && timeout 20 "$alone" ${kinds[i % 10]} -c k$i.c -o out/alone.o > out/alone.log 2>&1; cmp out/alone.o out/k$i.o) > $d/cmp.log 2>&1 || { bad=1; echo "FAIL merged: with \"${kinds[i % 10]}\": $(cat $d/cmp.log $d/out/alone.log $d/out/k$i.log | head -3)"; }
done
grep -q "extra.h" $d/out/k6.d || { bad=1; echo "FAIL merged: dependencies of a file with an -include of its own: $(cat $d/out/k6.d)"; }
for order in "c.c as.S" "as.S c.c"; do
    rm -f $d/out/both*; (cd $d; for f in $order $order; do timeout 20 "$client" -c both_$f -o out/both_${f%.*}.o; done; "$client" both_main.c out/both_c.o out/both_as.o -o both && ./both) > $d/both.log 2>&1 || { bad=1; echo "FAIL merged: a header for C and assembly, $order: $(tail -2 $d/both.log)"; }
done
# Trigraphs are only replaced with some of the options.
printf '#define SHARP "?\077="\n' > $d/tri.h; printf '#include "tri.h"\nint main(void) { return sizeof(SHARP) - 1; }\n' > $d/tri.c
for want in "gnu17 3" "c99 1" "gnu17 3"; do (cd $d; timeout 20 "$client" -std=${want% *} tri.c -o tri > tri.log 2>&1; ./tri; [ $? = ${want#* } ]) || { bad=1; echo "FAIL merged: trigraphs with -std=${want% *}"; }; done
"$client" --daemon-stop > /dev/null 2>&1; unset HIP_CC_DAEMON_SOCK
[ -z "$bad" ] && echo "PASS merged" || fail=1

# Commands that start at the same time without a daemon start one together, not one each: hundreds of them fill the memory.
sock=$PWD/build/smoke/one.sock; rm -f "$sock"; one="$(realpath "$(dirname "${HIP_CC:-./build/hip-cc}")")/hip-cc-client"
for i in $(seq 12); do HIP_CC_DAEMON_SOCK=$sock timeout 30 "$one" -c tests/smoke/calls.c -o build/smoke/one$i.o > /dev/null 2>&1 & pids[i]=$!; done
most=0; for i in $(seq 30); do n=$(pgrep -fc -- "--daemon-sock $sock"); [ "$n" -gt "$most" ] && most=$n; sleep 0.05; done
bad=; for p in "${pids[@]}"; do wait "$p" || bad=1; done
HIP_CC_DAEMON_SOCK=$sock "$one" --daemon-stop > /dev/null 2>&1; pkill -f -- "--daemon-sock $sock"
if [ -z "$bad" ] && [ "$most" -eq 1 ]; then echo "PASS one_daemon"; else echo "FAIL one_daemon: $most daemons${bad:+, and a command failed}"; fail=1; fi

# Programs that rely on what is only done for kernels, such as values that stay known in blocks and loops.
bad=; for f in tests/kernel/*.c; do n=$(basename "$f" .c)
    "${HIP_CC:-./build/hip-cc}" -mcmodel=kernel -c "$f" -o build/smoke/k_$n.o > build/smoke/k_$n.log 2>&1 && $ld -no-pie build/smoke/k_$n.o -o build/smoke/k_$n 2>> build/smoke/k_$n.log && timeout 5 build/smoke/k_$n
    rc=$?; [ $rc -eq 0 ] || { bad=1; echo "FAIL kernel_code: $n: exit $rc $(head -2 build/smoke/k_$n.log)"; }; done
[ -z "$bad" ] && echo "PASS kernel_code" || fail=1

# Options that change what the program does are done or refused, never ignored. A missing protection is a
# warning, or an error with -Werror, which is how build systems find out what a compiler supports.
d=build/smoke/options; mkdir -p $d; bad=
echo 'int f(int a) { return a; }' > $d/a.c
hipcc_() { timeout "${SMOKE_TIMEOUT:-12}" "${HIP_CC:-./build/hip-cc}" "$@" > $d/log 2>&1; }
while IFS='|' read -r want msg args; do
    hipcc_ $args -c $d/a.c -o $d/a.o; rc=$?
    [ $rc -eq $want ] && { [ -z "$msg" ] || grep -qe "$msg" $d/log; } || { bad=1; echo "FAIL options: rc=$rc, $(tail -1 $d/log), for: $args"; }
done <<'EOF'
0||-O2 -g -Wall -Wextra -Wno-unused -Werror -fno-strict-aliasing -march=x86-64 -m64 -pipe -falign-loops=1 -fno-stack-protector -fcf-protection=none
0||-Wp,-MMD,build/smoke/options/a.d -Wa,--fatal-warnings
0|warning: .-fstack-protector-strong|-fstack-protector-strong
1|-fstack-protector-strong|-Werror -fstack-protector-strong
1|-ftrivial-auto-var-init|-Werror -ftrivial-auto-var-init=zero
1|-mindirect-branch|-Werror -mindirect-branch=thunk-extern
1|-m32|-m32
1|-m16|-m16
1|-fpack-struct|-fpack-struct
1|-fsanitize|-fsanitize=address
1|-pg|-pg
1|-fpatchable|-fpatchable-function-entry=16,16
1|-mcmodel|-mcmodel=large
1|unrecognized|-fno-such-option
1|unrecognized|-mno-such-option
1|unrecognized|-no-such-option
1|assembler option|-Wa,--no-such-option
EOF
mkdir -p $d/inc; echo '#include "b.h"' > $d/inc/a.h; echo '#include "c.h"' > $d/inc/b.h; echo 'int c;' > $d/inc/c.h; echo '#include "e.h"' > $d/inc/f.h; echo '#include "d.h"' > $d/inc/e.h; echo 'const char *d = __FILE__;' > $d/inc/d.h; printf '#include <a.h>\n#include <f.h>\n' > $d/m.c
hipcc_ -I$d/inc -c $d/m.c -o $d/m.o -MMD; got=$(tr -d '\\\n' < $d/m.d | xargs -n1 | sort | xargs)
[ "$got" = "$d/inc/a.h $d/inc/b.h $d/inc/c.h $d/inc/d.h $d/inc/e.h $d/inc/f.h $d/m.c $d/m.o:" ] || { bad=1; echo "FAIL options: names of headers: $got"; }
hipcc_ -fmacro-prefix-map=$d/= -I$d/inc -c $d/m.c -o $d/m.o -MMD; grep -q "$d/inc/d.h" $d/m.d && [ "$(strings $d/m.o | grep d.h)" = inc/d.h ] || { bad=1; echo "FAIL options: -fmacro-prefix-map"; }
grep -q '^build/smoke/options/a.o:.*a.c' $d/a.d || { bad=1; echo "FAIL options: -Wp,-MMD wrote no dependencies"; }
printf '#include <stddef.h>\n_Static_assert(sizeof(wchar_t) == 2 && sizeof(L"ab") == 6 && sizeof(L\047a\047) == 2 && __WCHAR_MAX__ == 0xffff, "");\nwchar_t w[] = L"hi"; int main(void) { return w[1] != 0x69 || L"\\u20ac"[0] != 0x20ac; }\n' > $d/w.c
hipcc_ -fshort-wchar $d/w.c -o $d/w && $d/w || { bad=1; echo "FAIL options: -fshort-wchar: $(tail -1 $d/log)"; }
[ "$(echo 'int x = __GNUC__;' | timeout 12 "${HIP_CC:-./build/hip-cc}" -E -P -xc - | xargs)" = "int x = 13 ;" ] || { bad=1; echo "FAIL options: standard input"; }
printf '#error no\nint after;\n' > $d/e.c; hipcc_ -E -P $d/e.c; rc=$?; [ $rc -eq 1 ] && grep -q 'error.*no' $d/log && grep -q 'int after' $d/log || { bad=1; echo "FAIL options: -E after an #error: rc=$rc"; }
[ -z "$bad" ] && echo "PASS options" || fail=1

# -S: the text assembles to the same program, and strings from inline asm are readable in it.
d=build/smoke/asm_out; mkdir -p $d
cat > $d/a.c <<'EOF'
int printf(const char *, ...);
struct s { char a; long b; int c; } v = { 1, 2, 3 };
static const char *names[] = { "one", "two \"q\"", 0 };
static int zeros[50];
extern int sum(int, ...);
int twice(int a) { return a * 2; }
int main(void) {
    __asm__("jmp 1f\n.ascii \"->OFFSET %c0 b\"\n1:" : : "i"(__builtin_offsetof(struct s, b)));
    printf("%s %s %ld %d %d\n", names[0], names[1], v.b, zeros[49], twice(v.c));
    return 0;
}
EOF
C="${HIP_CC:-./build/hip-cc}"
if timeout 12 $C -S $d/a.c -o $d/a.s > $d/log 2>&1 && grep -q '^[[:space:]]*\.ascii[[:space:]]*"->OFFSET 8 b"' $d/a.s && timeout 12 $C $d/a.s -o $d/a >> $d/log 2>&1 &&
   [ "$($d/a)" = 'one two "q" 2 0 6' ]; then echo "PASS asm_out"; else echo "FAIL asm_out: $(tail -1 $d/log)"; fail=1; fi

# What can't be compiled has to be an error. Each line is a part of the message and the code.
d=build/smoke/rejected; mkdir -p $d; bad=
while IFS='|' read -r msg code; do
    printf '%s\n' "$code" > $d/a.c
    timeout "${SMOKE_TIMEOUT:-12}" "${HIP_CC:-./build/hip-cc}" -c $d/a.c -o $d/a.o > $d/log 2>&1; rc=$?
    [ $rc -eq 1 ] && grep -q "$msg" $d/log || { bad=1; echo "FAIL rejected: rc=$rc, $(tail -1 $d/log), for: $code"; }
done <<'EOF'
_Complex|double f(double x) { _Complex double z = x; z = z * z; return __real__ z; }
functions inside|int f(int a) { int g(int b) { return a + b; } return g(1); }
not declared|int f(void) { return missing; }
is not constant|static int a = 3; static int b = a;
is not constant|static const volatile int a = 3; static const int b = a;
is not constant|static const int a = a;
is not constant|int f(int n) { static const int b = n; return b; }
not declared|int f(void) { return missing(1); }
not declared|int f(void) { return missing + 1; }
builtin|int f(int a) { return __builtin_no_such_thing(a); }
do not fit|struct s { int a; }; int f(struct s x) { return x + 1; }
do not fit|struct s { int a; }; int f(struct s x, struct s y) { return x == y; }
do not fit|struct s { int a; }; int g(int); int f(struct s x) { return g(x); }
do not fit|int f(int a) { return *a; }
do not fit|int f(float a) { return _Generic(a, int: 1, long: 2); }
asm operand|int f(int a) { __asm__("nop" : "+y"(a)); return a; }
asm operand|int f(int a) { __asm__("nop" : : : "no_such_register"); return a; }
function .f|int f(int a) { __asm__("mov %1, %0" : "=r"(a)); return a; }
no such instruction: .fnord|int f(int a) { __asm__("fnord %0" : "+r"(a)); return a; }
in function .f|int f(int a) { __asm__("fnord %0" : "+r"(a)); return a; }
directive .\.fnord|__asm__(".fnord 1"); int x;
mismatch for .addq|long f(long a) { __asm__("addq $0x80000000, %0" : "+r"(a)); return a; }
return to the section|int f(void) { __asm__(".data"); return 0; }
which is not defined|__asm__(".globl other; .set other, nowhere"); int x;
vector|typedef int v __attribute__((vector_size(24))); v f(v a) { return a; }
label|int f(void) { goto nowhere; return 0; }
label|int f(int a) { static void *t[] = { &&x, &&y }; goto *t[a]; x: return 1; }
expression|void *f(void) { static void *t[] = { &&x }; x: return t[0]; }
expression|int f(int a) { return a + ; }
size of an array|int a[-1];
size of an array|int f(void) { char a[1 - 2 * !(sizeof(long) == 4)]; return a[0]; }
size of an array|typedef char t[sizeof(int) - 5 < 0 ? 1 : -1];
assertion|_Static_assert(0, "no");
assertion|struct s { int a; }; _Static_assert(sizeof(struct s) == 8, "no"); int x;
assertion|int f(void) { int a[3]; _Static_assert(sizeof a == 8, "no"); return 0; }
arguments|int g(int); int f(void) { return g(); }
arguments|int g(int, ...); int f(void) { return g(); }
arguments|int g(void); int f(void) { return g(1); }
arguments|int f(int (*g)(int, int)) { return g(1, 2, 3); }
not complete|struct s; int f(void) { struct s x; return 0; }
not complete|struct s; unsigned long f(void) { return sizeof(struct s); }
not complete|struct s; struct s *f(struct s *p) { return p + 1; }
not complete|int f(void) { int a[]; return 0; }
is missing|int f(void) { return 1 }
is missing|int f(int a) { if (a { return 1; } return 0; }
is missing|int f(void) { int x = 5 return x; }
object to assign|int f(int a) { a + 1 = 3; return a; }
object to assign|int *f(void) { return &5; }
object to assign|int f(int a) { (a++)++; return a; }
is not declared|foo bar;
is not declared|int f(foo x) { return 0; }
twice|int f(void) { int x; int x; return 0; }
twice|int f(int x) { switch (x) { default: default: return 0; } }
not in a switch|int f(int x) { case 1: return x; }
label|int f(void) { break; }
do not fit|int f(int *p, int *q) { return p + q; }
do not fit|int f(int *p) { return p * 2; }
do not fit|void g(void); int f(void) { return g(); }
do not fit|int f(int x) { return x(1); }
do not fit|struct s { int a; }; struct t { int a; }; void f(struct s x, struct t y) { x = y; }
not constant|int f(void); int g = f();
not constant|static __thread int t; int *p = &t;
_Complex|_Complex long double f(_Complex long double z) { return z; }
not constant|int f(void); int g(void) { static int a = f(); return a; }
an attribute|__attribute__((ms_abi)) int f(int a, ...) { return a; }
an attribute|long f(long double (__attribute__((ms_abi)) *g)(long double)) { return g(1); }
variable length|int n; int a[n];
variable length|extern int n; static int a[3][n + 1]; int f(void) { return a[0][0]; }
asm operand|int f(int a) { __asm__("nop" : : "N"(300)); return a; }
EOF
[ -z "$bad" ] && echo "PASS rejected" || fail=1

exit $fail
