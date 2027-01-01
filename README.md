# HIPcc

Compile C programs using your AMD GPU.

Almost all of the compiler runs on the GPU, from preprocessing to the linked x86-64 program. The CPU reads and writes the files, and does what a GPU is bad at, such as assembly. HIPcc needs no other compiler, assembler or linker for that, only the C library with its headers.

## Benchmarks

GCC `-O2` vs HIPcc daemon without optimization, compile time without linking. Linux needs HIPcc's [`-O1`](#optimization-levels):

| Project | Files | GCC `-O2` | HIPcc daemon | Speedup |
|---|---:|---:|---:|---:|
| zlib 1.3.1 | 15 | 445 ms | **30 ms** | 15× |
| Lua 5.4.7 | 33 | 1,218 ms | **94 ms** | 13× |
| zstd 1.5.6 | 32 | 7,268 ms | **49 ms** | 148× |
| mbedTLS 2.28.9 | 96 | 1,758 ms | **76 ms** | 23× |
| SQLite 3.47.2 | 2 | 23,459 ms | **109 ms** | 215× |
| tmux 3.8a | 157 | 4,964 ms | **181 ms** | 27× |
| curl 8.24.0 | 238 | 4,601 ms | **434 ms** | 11× |
| waytator 1.8.0 | 101 | 6,699 ms | **622 ms** | 11× |
| Linux 7.3 | 2,900 | 234 s | **8.15 s** | 29× |

Measured on a Radeon RX 6700 XT with ROCm 10.2, against GCC 16.2.1 on a Ryzen 5 5600G using all 12 threads. The daemon was already warm.

curl and waytator gain less because they need three calls with different options, one after the other, and each call reads all headers again. The files of Linux are one command each, all started at once.

The programs that HIPcc produces run slower than those of GCC `-O2`. Linux boots, and all others pass the same tests as their GCC builds.

## Install

You need Linux on x86-64, an RDNA or newer AMD GPU, and ROCm with HIP. The RX 6700 XT (`gfx1031`) and the RX 5500 XT (`gfx1012`, RDNA 1) have been tested. ROCm 10.2 works, and 7.2 doesn't: its compiler miscompiles HIPcc. On Arch:

```bash
sudo pacman -S hip-runtime-amd rocm-device-libs rocminfo hipcub
make -j4
```

## Usage

```bash
./build/hip-cc-client hello.c -o hello                  # starts the daemon on first use
./build/hip-cc-client --outdir objs -Iinclude src/*.c   # many files at once
./build/hip-cc-client --daemon-stop
```

`./build/hip-cc` takes the same options and runs without the daemon.

With `make`, use `CC=hip-cc-client` and many jobs, such as `-j300`. The daemon compiles commands that arrive together as one batch, even if their options differ a little, and starts with new ones while it still works on others. Few jobs mean small batches, which are slow. One command with many files is faster still.

### Optimization levels

| Option | |
|---|---|
| none, `-O0` | Compiles as fast as possible |
| `-O1` | For programs that don't build without optimization, such as Linux. Copies functions into their callers, follows constants, and removes unused code and data. Compiling takes longer |
| `-O2`, `-O3` | Not available yet, work in progress |

If linking fails because of a function that the program never calls, try `-O1`.

`-O1` has the same purpose as GCC's `-O1`, but does much less: only what Linux needs to build. It is still more than GCC's `-O0`, which can't build Linux at all. The code is about three times as large as GCC's, because most values stay on the stack.

## What it compiles

These build with HIPcc alone and pass the same tests as their GCC builds:

- GCC 4.7.4: its `cc1` generates the same assembly as one built by GCC, at `-O0`, `-O2`, `-O3` and `-Os`
- SQLite, Lua, tmux, curl, zlib, zstd and mbedTLS
- [waytator](https://github.com/faetalize/waytator), a GTK 4 app

Linux 7.3 (`x86_64_defconfig` without retpolines, 32-bit programs and suspend) compiles with HIPcc alone, at `-O1`. GNU `ld` links it, because `hip-ld` has no linker scripts yet. It boots in QEMU with 1 to 4 cores and runs simple programs: processes, memory, files, pipes, signals and sockets. The kernel's own test suites have not been run yet, and it has not been started on a real computer.

HIPcc is experimental.

## Tests

```bash
make test
./scripts/fetch_benchmarks.sh && make test-real   # compares five real projects with GCC
./scripts/regress.sh                             # small programs that were once compiled wrongly
./scripts/fuzz_optimize.py 1 500                 # random programs at every optimization level (needs clang)
./scripts/fuzz_decls.py 1 500                    # random structs and global variables (needs clang)
./scripts/bench_projects.sh                      # the first five in the table above
./scripts/bench_program.py                       # any program, from its own compile commands
```

[How it works](docs/architecture.md)

## License

[GPLv3](LICENSE). HIPcc started from an MIT-licensed project, whose notice is in [NOTICE](NOTICE).
