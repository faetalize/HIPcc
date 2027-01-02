#pragma once
// HIP, and what the sources add to it.
#include <hip/hip_runtime.h>
#include <stdint.h>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE__) && __AMDGCN_WAVEFRONT_SIZE__ != 32
#error "HIPcc needs 32-lane wavefronts (RDNA); GPUs that only have 64 lanes are not supported"
#endif

#if defined(__HIP_PLATFORM_NVIDIA__)
// What CUDA lacks or calls by another name. Its warps have 32 lanes and 32-bit masks, as the kernels expect.

#define __HIP_MEMORY_SCOPE_AGENT 0
// Past the cache of this core, like a volatile access in CUDA.
template <typename T> __device__ __forceinline__ T __hip_atomic_load(const T* p, int, int) { return *(const volatile T*)p; }

// 100 MHz, as on AMD
__device__ __forceinline__ uint64_t wall_clock64() {
    uint64_t ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns / 10u;
}

// A table for the GPU and the CPU. nvcc needs one for each: for the GPU, `name` has to be defined as `name_GPU` after it.
#define SHARED_TABLE(type, name, size, ...) \
    static constexpr type name[size] = {__VA_ARGS__}; \
    static __constant__ const type name##_GPU[size] = {__VA_ARGS__};
#else
#define SHARED_TABLE(type, name, size, ...) static constexpr type name[size] = {__VA_ARGS__};

// The kernels work with 32 lanes and 32-bit masks, while HIP only takes 64-bit masks. These overloads
// are more specialized than HIP's templates.
template <typename T> __device__ __forceinline__ T __shfl_sync(uint32_t m, T v, int lane)          { return __shfl_sync((uint64_t)m, v, lane); }
template <typename T> __device__ __forceinline__ T __shfl_up_sync(uint32_t m, T v, unsigned int d)   { return __shfl_up_sync((uint64_t)m, v, d); }
template <typename T> __device__ __forceinline__ T __shfl_down_sync(uint32_t m, T v, unsigned int d) { return __shfl_down_sync((uint64_t)m, v, d); }
template <typename T> __device__ __forceinline__ T __shfl_xor_sync(uint32_t m, T v, int x)           { return __shfl_xor_sync((uint64_t)m, v, x); }
template <typename T> __device__ __forceinline__ uint32_t __match_any_sync(uint32_t m, T v)          { return (uint32_t)__match_any_sync((uint64_t)m, v); }
__device__ __forceinline__ uint32_t __ballot_sync(uint32_t m, int p)                                 { return (uint32_t)__ballot_sync((uint64_t)m, p); }
__device__ __forceinline__ int __any_sync(uint32_t m, int p)                                         { return __any_sync((uint64_t)m, p); }
__device__ __forceinline__ int __all_sync(uint32_t m, int p)                                         { return __all_sync((uint64_t)m, p); }

// Pause in spin loops. s_sleep waits 64 shader clocks per unit (~1/40 us), so
// this only approximates the requested nanoseconds.
__device__ __forceinline__ void __nanosleep(uint32_t ns) {
    for (uint32_t t = 0; t < ns; t += 1024u) __builtin_amdgcn_s_sleep(40);
}
#endif
