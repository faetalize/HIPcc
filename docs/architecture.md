# How HIPcc works

HIPcc compiles all files of a call as one batch. The host finds the files and writes the results. Between that, nearly everything runs on the GPU. The exceptions are in the table: very large macro expansions, assembly and `-S`.

| Stage | Source | What it does |
|---|---|---|
| Reading files | `host_vfs.hpp`, `host_source.hpp` | Finds every header that can be reached and uploads them all at once |
| Preprocessor | `gpu_preprocess.hpp` | Each file in pieces, with macros and header expansions shared between files. `#if` runs as bytecode, and so do the macros in it. What a header does is recorded once and replayed for the next files |
| Large macro expansions | `pp_host_expand.hpp` | About 1 of 1000 pieces is so much serial work that every other core would wait for it. The CPU expands these with the functions of the preprocessor |
| Shared text | `gpu_shared_text.hpp` | Files of a batch mostly consist of the same headers. Cuts their text into segments between declarations and keeps one copy of each different one. The next two stages and the list of declarations work on segments. Every text carries its hash, length and kind in a short note in front of it (`gpu_text_note.hpp`), written by whoever made the text, so that nobody reads it again to compare it |
| Lexer | `gpu_lexer.hpp`, `num_parse.hpp` | Splits the text into tokens in parallel, also inside a single file |
| Brace index | `gpu_struct_index.hpp` | Pairs every `{` with its `}`, so later stages can skip function bodies |
| Declarations | `gpu_decl_pass.hpp`, `gpu_decl_any_order.hpp`, `gpu_init_list.hpp`, `gpu_static_eval.hpp`, `gpu_expr_type.hpp` | Types, symbols, struct layout, constant expressions and global data |
| Shared declarations | `gpu_decl_sets.hpp` | What many files declare alike is declared once, as a set. A file that contains all of a set starts with a copy of its tables and only declares the rest. Sets stay on the GPU between batches |
| Functions | `gpu_func_codegen.hpp`, `gpu_fc_*.hpp`, `gpu_fork.hpp` | Turns tokens into IR, one function per worker at first. A worker hands out large parts of its function as tasks, and whoever takes one can do the same. The pieces are put together in the end |
| Optimizer | `gpu_ir_flat.hpp`, `backend_optimize.hip` | Only with `-O1`. Copies functions into their callers, finds out which code can never run, and removes that and what nobody needs. Groups of 256 lanes work on all instructions of some functions at once |
| Optimizer for `-O2` | `gpu_ir_flow.hpp` | Not finished. Does the same with one worker per function, and rewrites code to leave out needless copies |
| Registers | `gpu_ir.hpp` | Simplifies the IR and keeps the busiest variables in registers. With `-O2`, the optimizer then cleans up once more |
| Machine code | `gpu_x86_enc.hpp`, `gpu_elf.hpp` | Encodes x86-64 and builds the object files |
| Options | `host_options.hpp` | Which of GCC's `-f` and `-m` options have nothing to do here, give a warning or are refused |
| Assembler | `host_x86_as.hpp`, `host_x86_insn.hpp`, `host_x86_table.inc`, `host_asm_emit.hpp` | Inline assembly, assembly outside functions, and `.s` and `.S` files. Runs on the host; `.S` files are preprocessed on the GPU |
| `-S` | `host_elf_text.hpp` | Writes an object file as assembly |
| Linker | `gpu_linker*`, `host_link_inputs.hpp` | Resolves symbols and lays out the program |

`main.hip` handles options, batches and the daemon. `frontend.hip` and `backend.hip` run the stages in order. `client.c` is the small program that talks to the daemon. `backend_parse_c99.hip` and `backend_parse_kernel.hip` are the two versions of the function parser, in files of their own because they take the longest to build.

Four batches are in work at a time: one reads files and follows `#include`s, one goes through the other preprocessing and the lexer, one is in the first half of the back end (declarations) and one in the second (functions and everything after them). Each part has its own thread and stream, so the cores that one part leaves idle while it waits for its slowest workers do the work of the others. See `overlap` in `main.hip`. GPU memory comes from `gpu_memory.hpp`, because freeing it with HIP would make each thread wait for all four.

The daemon merges commands for one file each that wait at the same moment, see `run_units()` in `main.hip`. They can differ in macros, include directories and options such as `-fPIC`, `-mcmodel` or an extra `-include`: what a file has for itself becomes text in front of it, or flags in its `TuEnv`. `.S` files are preprocessed as a batch of their own, and the CPU assembles them. A file that fails or prints something in a batch is compiled again on its own, so that messages and exit codes are the same as without merging.

Commands also come while others are compiled, all the time with `make -j`. They form the next run, which starts as soon as the front end is done with the last file of the run before, while the back end still works on that one. See `RunLink` and `run_chain` in `main.hip`. The batches of all runs are numbered on and use the same buffers, each run has a thread of the CPU, and everything that uses the front end of the GPU for it happens on the thread of the daemon. If a run finds a mistake after the next one has taken over the front end, the other files of that batch go into a later run.

## Things to know before changing it

- **Tables grow.** Every table on the GPU has a fixed size at first, for each file estimated from what it declares (`k_count_declared`). A full one never drops anything: the batch, or only the function, is compiled again with a larger one. `TuTable` in `gpu_types.hpp` lists them.
- **Nothing fails silently.** What HIPcc can't compile has to become an error, never wrong code. That includes options: build systems try them out to learn what a compiler can do.
- **Cores don't share caches.** While a kernel runs, a core that reads what another one has just written needs a fence on both sides. See `tu_sync_new()`.
- **Scratch memory isn't zero.** Set every field before using it. `HIP_CC_POISON=1` fills new memory with garbage, so a missing one shows up. One of the runs of `scripts/regress.sh` does that.
- **A recorded header is a straight line.** `k_pp_skeleton_fast` notes what a header did for one file, without the branches that were not taken (`PpP1Act`). In the place of each condition are the macros that it has read. 32 lanes replay it at once, and where a macro is different, the file leaves the recording and reads the directives from there on. So whatever a condition reads has to be noted: see `pp_rec_if_bc_deps_ni()`. `scripts/fuzz_headers.py` compares this with GCC.
- **The daemon keeps the headers of four commands,** with everything that the preprocessor knows about them (`PpHeaders`), because a program often has a few sets of options. What depends on the files of a command belongs there, and nothing else. `scripts/daemon_test.py` checks that it notices changes.
- **`__COUNTER__` is filled in late.** The text of a header is shared between files, but the numbers differ. The cached text has a mark for each number, see `PP_CTR_MARK`.
- **The stack is small.** Recursive code checks `gpu_stack_low()`.
- **Most declarations are made in any order.** Each segment first gets a list of its declarations (`PreDeclKind`), made by several workers, and each file a list of its segments' declarations. Then many workers declare them at the same time (`gpu_decl_any_order.hpp`). What needs something that isn't known yet waits for the next round. Each name keeps its position in the file, so a typedef or an enum constant counts as unknown at all places before it (`tu_declared_later()`). One worker for each file (`k_decl_pass`) does the few declarations that are left. An enum inside a struct becomes a declaration of its own (`inner_enum()`), and a tag defined inside a struct points to that struct (`claim_inner_tags()`), because the members of a struct are read later than other declarations need them.
- **Files share tokens.** A token belongs to a segment, not to a file, so its offset says nothing about the order in a file. `tu_place_in_file()` turns it into a position in one file. A segment that a file uses twice exists twice, so each offset occurs at most once in a file. Files with parameter declarations in the old style of K&R are cut at fewer places, because a `;` at the outer level can be inside a function's head there.
- **A set must mean the same in every file.** It can't contain anything that takes room in an object, and not use a name that it doesn't declare itself and the file does. `SetPlanner` avoids such names, and `k_set_conflicts()` finds the ones that it has missed, for each file: without it, the code would be wrong without an error. The declarations of a file also come in another order than in the set, see `tu_note_place()`. If a batch fails that uses sets, it is compiled again without them, and only then the mistake is reported.
- **Settings to test the sets.** `HIP_CC_SET_TOKENS=1` makes sets of even the smallest headers, `HIP_CC_MOST_SETS=1` only one for all files, and `HIP_CC_NO_SETS=1` none. `scripts/sets_test.py` compares small programs with gcc this way. With `HIP_CC_TRACE=1`, each batch shows how much of it came from sets.
- **Sizes come later.** An array of a struct can exist before the struct has a size, so `size_array()` has to run before anything uses the size of the array.
- **Any statement can become a task.** What a statement leaves behind for the code after it has to work across tasks: see `ForkState` and `find_fork()`. `HIP_CC_TASK_TOKENS=6` makes nearly every statement a task, so that small programs test this; one of the runs of `scripts/regress.sh` does that, and `scripts/fuzz_optimize.py` is worth running with it. `HIP_CC_NO_TASKS=1` compiles each function in one piece, to compare. `HIP_CC_TRACE=2` shows what the last task to end had waited for, and why a function had to be compiled again in one piece.
- **Keep the frames of recursive functions small.** Each worker has 48 KB of stack, and macros of Linux nest expressions very deeply. Rare cases with many variables belong into functions of their own.
- **Never fill the GPU's memory.** With less than about 1 GB left, the driver can hang for a minute and lose the process.
- **Settings to test the declarations.** `HIP_CC_IN_ORDER=1` leaves all declarations to the one worker, to compare. With `HIP_CC_TRACE=1`, `HIP_CC_LEFT=3` lists what is left for it, with 3 examples of each kind. `HIP_CC_DUMP_PP=path` writes the shared text of each batch to `path.0`, `path.1` and so on, with a zero byte after each segment. `scripts/fuzz_decls.py` compares random declarations with clang, both ways.
- **Macros that need much memory are left to the CPU.** `HIP_CC_MACRO_MEMORY=32768` gives the workers that little, so that small tests reach this. Whatever sets `too_big` has to end the loop it is in.
- **Optimizer bugs hide.** After a change to `gpu_ir_flat.hpp`, `gpu_ir_flow.hpp` or `gpu_ir.hpp`, run `scripts/fuzz_optimize.py`, which compares random programs with clang. If a large program breaks, `HIP_CC_OLD_OPT=1` does `-O1` with the optimizer of `-O2`, to compare. With `-O2`, `HIP_CC_OPT_LIMIT=n` optimizes only a part of the functions: halve `n` until the broken one is found.
- **A kernel must end.** The GPU also draws the desktop. If a kernel hangs, the driver resets the GPU and all open programs are gone. A kernel that waits for something needs a time limit, see `FX_PATIENCE`. Try new kernels with one small file and `timeout -s KILL 5` first.
- **Few registers, many groups.** A wave that needs all 256 vector registers leaves room for only a few groups on the GPU. In `gpu_ir_flat.hpp`, each step is a function of its own for that reason. The second number of `__launch_bounds__` limits the registers.
- **ROCm can miscompile.** `scripts/check_smem.py` checks every build for a known bug of ROCm 10.2.

## Measuring

- **Measure the compiler, not the build.** The number that counts is how long HIPcc takes to compile the C files: with a warm daemon, all files given to it at once, without linking. A build with `make` also measures starting thousands of programs, `objtool` and GNU `ld`, which HIPcc can't change.
- **Builds are for correctness.** Build all of Linux to see that it links and boots, and don't report how long that took.
- **The main benchmark is Linux:** the 2,900 C files of `x86_64_defconfig` with `-O1`. Take the command of each file from a build, and start one `hip-cc-client` for each at the same time. Its time is in the table in the README, next to the other programs.
- **Measure before and after each change,** on an idle computer, and report it also when it got slower. `scripts/bench_projects.sh` and `scripts/bench_program.py` do that for the other programs. They must not get slower.

`HIP_CC_TRACE=1` prints how long each stage takes.
