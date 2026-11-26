/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2026 VComm Authors & NVIDIA CORPORATION. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *************************************************************************/

#ifndef NCCL_MEM_PACK_H_
#define NCCL_MEM_PACK_H_

#include "nccl.h"
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Fixed-size<=16KB transfer slice between fragmented GPU VMM control buffers
// and contiguous mapped host pinned staging arena.
struct ncclMemPackSlice {
  void* gpuPtr;
  void* hostDevPtr;
  uint32_t bytes;
  uint32_t pad;
};

ncclResult_t ncclLaunchMemPack(const struct ncclMemPackSlice* slicesDevPtr, int numSlices, cudaStream_t stream);
ncclResult_t ncclLaunchMemUnpack(const struct ncclMemPackSlice* slicesDevPtr, int numSlices, cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif // NCCL_MEM_PACK_H_
