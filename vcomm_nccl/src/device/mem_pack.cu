/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 VComm Authors & NVIDIA CORPORATION. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *************************************************************************/

#include "checks.h"
#include "cudawrap.h"
#include "mem_pack.h"
#include <algorithm>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ void copySlice128(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, uint32_t n) {
  const uintptr_t alignCheck = (reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15ULL;
  if (alignCheck == 0) {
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

__global__ __launch_bounds__(256, 2) void ncclVCommPackKernel(const struct ncclMemPackSlice* __restrict__ slices,
                                                              int numSlices) {
  for (int s = blockIdx.x; s < numSlices; s += gridDim.x) {
    const struct ncclMemPackSlice sl = slices[s];
    copySlice128(static_cast<uint8_t*>(sl.hostDevPtr), static_cast<const uint8_t*>(sl.gpuPtr), sl.bytes);
  }
}

__global__ __launch_bounds__(256, 2) void ncclVCommUnpackKernel(const struct ncclMemPackSlice* __restrict__ slices,
                                                                int numSlices) {
  for (int s = blockIdx.x; s < numSlices; s += gridDim.x) {
    const struct ncclMemPackSlice sl = slices[s];
    copySlice128(static_cast<uint8_t*>(sl.gpuPtr), static_cast<const uint8_t*>(sl.hostDevPtr), sl.bytes);
  }
}

} // namespace

extern "C" ncclResult_t ncclLaunchMemPack(const struct ncclMemPackSlice* slicesDevPtr, int numSlices,
                                          cudaStream_t stream) {
  if (numSlices <= 0 || slicesDevPtr == nullptr) return ncclSuccess;
  dim3 grid(std::min(numSlices, 512), 1, 1);
  dim3 block(256, 1, 1);
  void* args[2] = {(void*)&slicesDevPtr, (void*)&numSlices};
  CUDACHECK(cudaLaunchKernel((const void*)&ncclVCommPackKernel, grid, block, args, 0, stream));
  return ncclSuccess;
}

extern "C" ncclResult_t ncclLaunchMemUnpack(const struct ncclMemPackSlice* slicesDevPtr, int numSlices,
                                            cudaStream_t stream) {
  if (numSlices <= 0 || slicesDevPtr == nullptr) return ncclSuccess;
  dim3 grid(std::min(numSlices, 512), 1, 1);
  dim3 block(256, 1, 1);
  void* args[2] = {(void*)&slicesDevPtr, (void*)&numSlices};
  CUDACHECK(cudaLaunchKernel((const void*)&ncclVCommUnpackKernel, grid, block, args, 0, stream));
  return ncclSuccess;
}
