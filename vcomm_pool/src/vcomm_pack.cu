/*************************************************************************
 * VCommPool GPU Coalesced Gather-Pack / Scatter-Unpack Kernel (Opt 1)
 *
 * Packs/unpacks fragmented live stateful control-plane payloads between
 * GPU VMM virtual addresses and a persistent mapped pinned Host Arena
 * using 128-bit uint4 vectorized transfers in a single kernel launch.
 *
 * SPDX-License-Identifier: Apache-2.0
 *************************************************************************/

#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>

extern "C" {

struct vcommPackSlice {
  void* gpu_ptr;
  void* host_dev_ptr;
  uint32_t bytes;
  uint32_t pad;
};

} // extern "C"

namespace {

__device__ __forceinline__ void vcommCopy128(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, uint32_t n) {
  const uintptr_t align16 = (reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15ULL;
  if (align16 == 0) {
    const uint32_t vecCount = n >> 4;
    uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst);
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(src);
    for (uint32_t i = threadIdx.x; i < vecCount; i += blockDim.x) {
      dst4[i] = src4[i];
    }
    const uint32_t remStart = vecCount << 4;
    for (uint32_t i = remStart + threadIdx.x; i < n; i += blockDim.x) {
      dst[i] = src[i];
    }
  } else if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3ULL) == 0) {
    const uint32_t vecCount = n >> 2;
    uint32_t* __restrict__ dst32 = reinterpret_cast<uint32_t*>(dst);
    const uint32_t* __restrict__ src32 = reinterpret_cast<const uint32_t*>(src);
    for (uint32_t i = threadIdx.x; i < vecCount; i += blockDim.x) {
      dst32[i] = src32[i];
    }
    const uint32_t remStart = vecCount << 2;
    for (uint32_t i = remStart + threadIdx.x; i < n; i += blockDim.x) {
      dst[i] = src[i];
    }
  } else {
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
      dst[i] = src[i];
    }
  }
}

__global__ __launch_bounds__(256, 2) void vcommPackKernel(const struct vcommPackSlice* __restrict__ slices,
                                                          int numSlices) {
  for (int s = blockIdx.x; s < numSlices; s += gridDim.x) {
    const struct vcommPackSlice sl = slices[s];
    vcommCopy128(static_cast<uint8_t*>(sl.host_dev_ptr), static_cast<const uint8_t*>(sl.gpu_ptr), sl.bytes);
  }
}

__global__ __launch_bounds__(256, 2) void vcommUnpackKernel(const struct vcommPackSlice* __restrict__ slices,
                                                            int numSlices) {
  for (int s = blockIdx.x; s < numSlices; s += gridDim.x) {
    const struct vcommPackSlice sl = slices[s];
    vcommCopy128(static_cast<uint8_t*>(sl.gpu_ptr), static_cast<const uint8_t*>(sl.host_dev_ptr), sl.bytes);
  }
}

} // namespace

extern "C" cudaError_t vcommLaunchPackKernel(const struct vcommPackSlice* slices_dev, int num_slices,
                                             cudaStream_t stream) {
  if (num_slices <= 0 || slices_dev == nullptr) return cudaSuccess;
  dim3 grid(std::min(num_slices, 512), 1, 1);
  dim3 block(256, 1, 1);
  vcommPackKernel<<<grid, block, 0, stream>>>(slices_dev, num_slices);
  return cudaGetLastError();
}

extern "C" cudaError_t vcommLaunchUnpackKernel(const struct vcommPackSlice* slices_dev, int num_slices,
                                               cudaStream_t stream) {
  if (num_slices <= 0 || slices_dev == nullptr) return cudaSuccess;
  dim3 grid(std::min(num_slices, 512), 1, 1);
  dim3 block(256, 1, 1);
  vcommUnpackKernel<<<grid, block, 0, stream>>>(slices_dev, num_slices);
  return cudaGetLastError();
}
