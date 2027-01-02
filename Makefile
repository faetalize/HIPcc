CC := gcc
ROCM_PATH ?= /opt/rocm
HIPCC := $(ROCM_PATH)/bin/hipcc
GPU_ARCH ?= $(shell $(ROCM_PATH)/bin/rocm_agent_enumerator 2>/dev/null | grep -v gfx000 | head -n1)
# ROCm 10.2 miscompiles loads of struct fields that sit next to byte fields when
# loop strength reduction runs: see scripts/check_smem.py, which guards the build.
MISCOMPILE_FIX ?= -Xoffload-linker -mllvm=-disable-lsr
# ROCm's clang adds its include directory with -idirafter, so a distribution's
# /usr/include/hip (e.g. libamdhip64-dev) would win over $(ROCM_PATH)/include.
# Put the headers of the selected ROCm install first.
FLAGS := -O2 -x hip -std=c++17 -mavx2 --offload-arch=$(GPU_ARCH) -Wno-unused-value -isystem $(ROCM_PATH)/include $(MISCOMPILE_FIX)
PER_THREAD_STREAM := -fgpu-default-stream=per-thread

# PLATFORM=nvidia builds for NVIDIA with nvcc. It needs CUDA, and of HIP only the headers. Some files take several minutes to compile.
# Experimental: SQLite and Lua work on an RTX 3090, but deeply nested code can overflow the stack, and scripts/regress.sh crashes.
ifeq ($(PLATFORM),nvidia)
HIPCC := nvcc
# 20011 is an error: a function of the CPU, called on the GPU, does nothing there. Without it, the locks of the preprocessor did
# nothing. 2810 and unused-result are about results of HIP calls that aren't used, as in the AMD build.
NV_WARNINGS := -Xcudafe --diag_error=20011 -Xcudafe --diag_suppress=2810 -Xcompiler -Wno-unused-result
GPU_ARCH := sm_$(subst .,,$(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1))
FLAGS := -O2 -x cu -std=c++17 -Xcompiler -mavx2 --gpu-architecture $(GPU_ARCH) $(NV_WARNINGS) -isystem $(ROCM_PATH)/include -D__HIP_PLATFORM_NVIDIA__ --expt-relaxed-constexpr -static-global-template-stub=false
PER_THREAD_STREAM := -default-stream per-thread
# With all optimizations, nvcc did not finish this file in 20 minutes. This takes one.
build/frontend.o: FLAGS += --Ofast-compile=min
endif

# Each thread of the compiler has its own stream, so that two batches can run at once: see `overlap` in main.hip.
COMPILER_OBJS := build/frontend.o build/backend.o build/backend_parse_c99.o build/backend_parse_kernel.o build/backend_optimize.o build/main.o
$(COMPILER_OBJS): STREAMS := $(PER_THREAD_STREAM)

LINKER_OBJS := build/gpu_linker.o build/gpu_linker_prims.o
OBJS := $(COMPILER_OBJS) $(LINKER_OBJS)
ifeq ($(PLATFORM),nvidia)
LINK = $(HIPCC) --gpu-architecture $(GPU_ARCH) $(filter %.o,$^) -o $@
else
LINK = $(HIPCC) --offload-arch=$(GPU_ARCH) $(filter %.o,$^) -o $@ && { python3 scripts/check_smem.py $@ || { mv $@ $@.miscompiled; exit 1; }; }
endif

all: build/hip-cc build/hip-cc-client build/hip-ld

build:
	mkdir -p build

# clang 22 (ROCm 7.2) miscompiles HIPcc. At -O1, some values are saved to the stack in only one branch and read back after it,
# so programs are compiled wrongly (#39). At -O2, the GPU hung. ALLOW_CLANG_22=1 builds with it anyway.
CHECK_CLANG = @[ -n "$(ALLOW_CLANG_22)$(filter nvidia,$(PLATFORM))" ] || ! $(HIPCC) --version | grep -q 'clang version 22\.' || \
	{ echo "clang 22 (ROCm 7.2) miscompiles HIPcc. Please update ROCm: 10.2 works."; exit 1; }

# -MMD writes the headers of each file to build/*.d, which are read below.
build/%.o: src/%.hip | build
	$(CHECK_CLANG)
	$(HIPCC) $(FLAGS) $(STREAMS) -MMD -MP -c $< -o $@

build/hip-cc: $(OBJS)
	$(LINK)

# The linker alone, for tests: takes the link arguments of cc.
build/hip-ld: build/gpu_linker_main.o $(LINKER_OBJS)
	$(LINK)

build/hip-cc-client: src/client.c | build
	$(CC) -O2 -Wall -Wextra $< -o $@

test: all
	@echo "==> Running C99 torture suite..."
	./build/hip-cc tests/c99_torture.c -lm -o build/test_c99_torture && ./build/test_c99_torture
	@echo "==> Running kernel features test suite..."
	./build/hip-cc -funsigned-char tests/kernel_features_test.c -o build/test_kernel_features && ./build/test_kernel_features
	@echo "==> Running inline asm torture suite..."
	./build/hip-cc tests/asm_torture.c -o build/test_asm_torture && ./build/test_asm_torture
	@echo "==> Running assembler tests..."
	./scripts/asm_test.py
	@echo "==> Running regression programs..."
	./scripts/smoke.sh
	./scripts/regress.sh
	@echo "==> Running tests of shared declarations..."
	./scripts/sets_test.py
	@echo "==> Running preprocessor and lexer tests..."
	./scripts/frontend_test.py
	./scripts/fuzz_headers.py 1 10
	@echo "==> Running tests of the daemon..."
	./scripts/daemon_test.py
	@echo "==> Running linker tests..."
	./scripts/linker_test.sh build/hip-ld
	@echo "==> All test suites passed!"

# Needs scripts/fetch_benchmarks.sh to have downloaded the sources.
test-real: all
	./scripts/real_world.sh build/hip-cc

clean:
	rm -f build/*.o build/*.d build/hip-cc build/hip-cc-client build/hip-ld build/test_*

-include $(wildcard build/*.d)

.PHONY: all test test-real clean
