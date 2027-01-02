#pragma once
// hipCUB, or CUB itself on NVIDIA: hipCUB 10.2 still includes parts that CUDA 13 no longer has.
#include "gpu.hpp"
#if defined(__HIP_PLATFORM_NVIDIA__)
#include <cub/cub.cuh>
#include <utility>
namespace hipcub {
using cub::BlockReduce;
using cub::BlockScan;
// The same functions, with the error as a hipError_t
#define CUB_CALL(type, name) \
    template <typename... A> static hipError_t name(A&&... a) { return hipCUDAErrorTohipError(cub::type::name(std::forward<A>(a)...)); }
struct DeviceScan {
    CUB_CALL(DeviceScan, ExclusiveSum)
    CUB_CALL(DeviceScan, ExclusiveScan)
};
struct DeviceReduce {
    CUB_CALL(DeviceReduce, Sum)
};
struct DeviceRadixSort {
    CUB_CALL(DeviceRadixSort, SortPairs)
    CUB_CALL(DeviceRadixSort, SortPairsDescending)
    CUB_CALL(DeviceRadixSort, SortKeys)
};
#undef CUB_CALL
}
#else
#include <hipcub/hipcub.hpp>
#endif
