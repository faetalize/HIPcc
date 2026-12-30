# HIPcc

Compile C programs using your AMD GPU.

The whole compiler runs on the GPU, from preprocessing to the linked x86-64 program. It needs no other compiler or linker, only the C library with its headers. It also assembles inline assembly and `.s` and `.S` files itself.

## Benchmarks

GCC `-O2` vs HIPcc daemon, compile time without linking:

| Project | Files | GCC `-O2` | HIPcc daemon | Speedup |
|---|---:|---:|---:|---:|
| zlib 1.3.1 | 15 | 445 ms | **34 ms** | 13× |
| Lua 5.4.7 | 33 | 1,218 ms | **95 ms** | 12× |
| zstd 1.5.6 | 32 | 7,268 ms | **73 ms** | 99× |
| mbedTLS 2.28.9 | 96 | 1,758 ms | **121 ms** | 14× |
| SQLite 3.47.2 | 2 | 23,459 ms | **131 ms** | 179× |
| tmux 3.8a | 157 | 4,964 ms | **466 ms** | 11× |
| curl 8.24.0 | 238 | 4,601 ms | **1,392 ms** | 3.3× |
| waytator 1.8.0 | 101 | 6,699 ms | **1,975 ms** | 3.4× |

Measured on a Radeon RX 6700 XT with ROCm 10.2, against GCC 16.2.1 on a Ryzen 5 5600G using all 12 threads. The daemon was already warm.

curl and waytator gain less because they include large headers and need several calls with different options. Each call has a fixed cost, and a single file's headers can't be spread over the GPU as well as many files can.

HIPcc optimizes far less than `-O2`, so the programs it produces run slower than GCC's. All of them pass the same tests as their GCC builds.

## Install

You need Linux on x86-64, an RDNA or newer AMD GPU, and ROCm with HIP. The RX 6700 XT (`gfx1031`) and the RX 5500 XT (`gfx1012`, RDNA 1) have been tested. On Arch:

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

With `make`, use `CC=hip-cc-client` and many jobs, such as `-j100`. The daemon compiles commands that arrive together as one batch, even if their options differ a little. Few jobs mean small batches, which are slow. One command with many files is faster still.

Code for a kernel (`-mcmodel=kernel`) is optimized: small functions are copied into their callers, and code and data that nothing uses are removed. `HIP_CC_OPTIMIZE=1` does the same for other programs, and `HIP_CC_OPTIMIZE=0` turns it off. Compiling takes longer with it.

## What it compiles

These build with HIPcc alone and pass the same tests as their GCC builds:

- GCC 4.7.4: its `cc1` generates the same assembly as one built by GCC, at `-O0`, `-O2`, `-O3` and `-Os`
- SQLite, Lua, tmux, curl, zlib, zstd and mbedTLS
- [waytator](https://github.com/faetalize/waytator), a GTK 4 app

Linux 7.3 (`x86_64_defconfig` without retpolines, 32-bit programs and suspend) compiles and links with HIPcc alone. A clean `make -j100 vmlinux` with 2,935 C files takes 2 min 10 s. It boots in QEMU with 1 to 4 cores and runs simple programs: processes, memory, files, pipes, signals and sockets. The kernel's own test suites have not been run yet, and it has not been started on a real computer.

HIPcc is experimental.

## Tests

```bash
make test
./scripts/fetch_benchmarks.sh && make test-real   # compares five real projects with GCC
./scripts/bench_projects.sh                      # the first five in the table above
./scripts/bench_program.py                       # any program, from its own compile commands
```

[How it works](docs/architecture.md)

## License

[GPLv3](LICENSE). HIPcc started from an MIT-licensed project, whose notice is in [NOTICE](NOTICE).
