#include "gpu_linker_prims.hpp"
#include "gpu_cub.hpp"

struct V8Sum {
    __host__ __device__ V8 operator()(const V8& a, const V8& b) const { V8 r; for (int i = 0; i < 8; i++) r.v[i] = a.v[i] + b.v[i]; return r; }
};
hipError_t lk_scan(void* temp, size_t& temp_bytes, uint32_t* from, uint32_t* to, size_t n) {
    return hipcub::DeviceScan::ExclusiveSum(temp, temp_bytes, from, to, (int)n);
}
hipError_t lk_scan(void* temp, size_t& temp_bytes, V8* from, V8* to, size_t n) {
    return hipcub::DeviceScan::ExclusiveScan(temp, temp_bytes, from, to, V8Sum(), V8{}, (int)n);
}
hipError_t lk_scan(void* temp, size_t& temp_bytes, Place* from, Place* to, size_t n) {
    return hipcub::DeviceScan::ExclusiveScan(temp, temp_bytes, from, to, PlaceThen(), Place{0, 0, 1, 0}, (int)n);
}
hipError_t lk_sort(void* temp, size_t& temp_bytes, uint32_t* keys, uint32_t* keys_out, uint32_t* vals, uint32_t* vals_out, size_t n) {
    return hipcub::DeviceRadixSort::SortPairs(temp, temp_bytes, keys, keys_out, vals, vals_out, (int)n);
}
