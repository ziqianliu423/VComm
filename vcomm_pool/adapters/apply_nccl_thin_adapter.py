#!/usr/bin/env python3
"""
Apply the ultra-thin (~165 LOC) VCommPool adapter onto clean upstream NVIDIA NCCL v2.32.7.

Proves that ALL offloading mechanisms (VMM, 2 MiB Control-Plane Compaction Pool, SuperSlab,
Umbrella DMA-BUF MR, Indirect MKey + UMR, Batching) live inside standalone pure-C++ `libvcomm_pool.so`
with ZERO changes to NCCL proxy.cc / proxy.h / transport.h / net_ib/p2p.cc and ZERO
custom CUDA kernels!
"""
import os
import sys


def patch_file(path, replacements):
    with open(path, "r") as f:
        src = f.read()
    for old, new in replacements:
        assert old in src, f"Pattern not found in {path}:\n{old[:200]}"
        src = src.replace(old, new, 1)
    with open(path, "w") as f:
        f.write(src)
    print(f"[OK] Patched {path}")


def main():
    if len(sys.argv) < 2 or len(sys.argv) > 3:
        print("Usage: apply_nccl_thin_adapter.py <nccl_src_dir> [vcomm_pool_dir]")
        sys.exit(1)
    nccl_dir = os.path.abspath(sys.argv[1])
    pool_override = os.path.abspath(sys.argv[2]) if len(sys.argv) == 3 else None

    src_pool_expr = pool_override if pool_override else "$(abspath $(CURDIR)/../../vcomm_pool)"
    dev_pool_expr = pool_override if pool_override else "$(abspath $(CURDIR)/../../../vcomm_pool)"

    # 1. src/Makefile & src/device/Makefile (+5 lines: portable VCOMM_POOL_DIR + link libvcomm_pool.so)
    patch_file(
        os.path.join(nccl_dir, "src/Makefile"),
        [
            (
                "LDFLAGS    += -L${CUDA_LIB} -l$(CUDARTLIB) -lpthread -lrt -ldl",
                f"VCOMM_POOL_DIR ?= {src_pool_expr}\n"
                "CXXFLAGS   += -I$(VCOMM_POOL_DIR)/include\n"
                "LDFLAGS    += -L${CUDA_LIB} -l$(CUDARTLIB) -L$(VCOMM_POOL_DIR)/build -lvcomm_pool "
                "-Wl,-rpath,'$$ORIGIN' -Wl,-rpath,$(VCOMM_POOL_DIR)/build -Wl,-rpath-link,${CUDA_LIB} -lpthread -lrt -ldl",
            ),
        ],
    )
    patch_file(
        os.path.join(nccl_dir, "src/device/Makefile"),
        [
            (
                "INCFLAGS  = -I. -I.. -I$(BUILDDIR)/include -I../include -I../include/plugin",
                f"VCOMM_POOL_DIR ?= {dev_pool_expr}\n"
                "INCFLAGS  = -I. -I.. -I$(BUILDDIR)/include -I../include -I../include/plugin -I$(VCOMM_POOL_DIR)/include",
            ),
        ],
    )

    # 2. src/nccl.h.in (+11 lines: batch + world-barrier APIs & extra stats enums)
    patch_file(
        os.path.join(nccl_dir, "src/nccl.h.in"),
        [
            (
                "ncclResult_t  ncclCommResume(ncclComm_t comm);\nncclResult_t pncclCommResume(ncclComm_t comm);",
                "ncclResult_t  ncclCommResume(ncclComm_t comm);\n"
                "ncclResult_t pncclCommResume(ncclComm_t comm);\n"
                "ncclResult_t  ncclCommSuspendBatch(ncclComm_t* comms, int nComms, int flags);\n"
                "ncclResult_t pncclCommSuspendBatch(ncclComm_t* comms, int nComms, int flags);\n"
                "ncclResult_t  ncclCommResumeBatch(ncclComm_t* comms, int nComms);\n"
                "ncclResult_t pncclCommResumeBatch(ncclComm_t* comms, int nComms);\n"
                "ncclResult_t  ncclCommSuspendBatchWithWorld(ncclComm_t* comms, int nComms, ncclComm_t worldComm, int flags);\n"
                "ncclResult_t pncclCommSuspendBatchWithWorld(ncclComm_t* comms, int nComms, ncclComm_t worldComm, int flags);\n"
                "ncclResult_t  ncclCommResumeBatchWithWorld(ncclComm_t* comms, int nComms, ncclComm_t worldComm);\n"
                "ncclResult_t pncclCommResumeBatchWithWorld(ncclComm_t* comms, int nComms, ncclComm_t worldComm);",
            ),
            (
                "  ncclStatGpuMemTotal        = 3  // Total allocated GPU memory tracked by NCCL (bytes)\n} ncclCommMemStat_t;",
                "  ncclStatGpuMemTotal        = 3, // Total allocated GPU memory tracked by NCCL (bytes)\n"
                "  ncclStatOffloadPayload     = 4, // Live payload bytes of stateful buffers\n"
                "  ncclStatHostArenaPoolBytes = 5  // Reusable pinned host staging pool bytes\n"
                "} ncclCommMemStat_t;",
            ),
        ],
    )

    # 3. src/include/mem_manager.h (+2 lines: attach vcommPool handle)
    patch_file(
        os.path.join(nccl_dir, "src/include/mem_manager.h"),
        [
            (
                "struct ncclComm;",
                "struct ncclComm;\nstruct vcommPool;",
            ),
            (
                "  int commCudaDev;\n} ncclMemManager;",
                "  int commCudaDev;\n  struct vcommPool* vcommPool;\n} ncclMemManager;",
            ),
        ],
    )

    # 4. src/include/alloc.h (+12 lines: delegate local scratch/offload alloc & free to libvcomm_pool)
    patch_file(
        os.path.join(nccl_dir, "src/include/alloc.h"),
        [
            (
                '#include "mem_manager.h"',
                '#include "mem_manager.h"\n#ifndef VCOMM_POOL_NO_VERBS_INCLUDE\n#define VCOMM_POOL_NO_VERBS_INCLUDE\n#endif\n#include "vcomm_pool.h"',
            ),
            (
                "  CUDACHECK(cudaGetDevice(&cudaDev));\n"
                "  CUCHECK(cuDeviceGet(&currentDev, cudaDev));\n"
                "  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;",
                "  if (manager != nullptr && manager->vcommPool != nullptr && type != CU_MEM_HANDLE_TYPE_FABRIC &&\n"
                "      (memType == ncclMemScratch || (memType == ncclMemOffload && handlep == NULL))) {\n"
                "    uint32_t vflags = (memType == ncclMemScratch) ? VCOMM_ALLOC_SCRATCH : VCOMM_ALLOC_STATEFUL;\n"
                "    if (vcommPoolAlloc(manager->vcommPool, size, vflags, ptr, NULL, handlep) == VCOMM_SUCCESS) {\n"
                "      return ncclSuccess;\n"
                "    }\n"
                "  }\n"
                "  CUDACHECK(cudaGetDevice(&cudaDev));\n"
                "  CUCHECK(cuDeviceGet(&currentDev, cudaDev));\n"
                "  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;",
            ),
            (
                "static inline ncclResult_t ncclCuMemFree(void* ptr, struct ncclMemManager* manager, int numSegments = 1) {\n"
                "  if (ptr == NULL) return ncclSuccess;",
                "static inline ncclResult_t ncclCuMemFree(void* ptr, struct ncclMemManager* manager, int numSegments = 1) {\n"
                "  if (ptr == NULL) return ncclSuccess;\n"
                "  if (vcommPoolTryFree(ptr) == VCOMM_SUCCESS) return ncclSuccess;",
            ),
        ],
    )

    # 5. src/init.cc (+4 lines: tag 4 local control structs as ncclMemOffload)
    patch_file(
        os.path.join(nccl_dir, "src/init.cc"),
        [
            (
                "  NCCLCHECKGOTO(ncclCudaCallocAsync(&devCommAndChans, 1, deviceStream, comm->memManager), ret, fail);\n"
                "  ncclCommPushCudaFree(comm, devCommAndChans);\n"
                "  NCCLCHECKGOTO(ncclCudaCallocAsync(&tmpCommAndChans.comm.rankToLocalRank, comm->nRanks, deviceStream,\n"
                "                                    comm->memManager),",
                "  NCCLCHECKGOTO(ncclCudaCallocAsync(&devCommAndChans, 1, deviceStream, comm->memManager, ncclMemOffload), ret, fail);\n"
                "  ncclCommPushCudaFree(comm, devCommAndChans);\n"
                "  NCCLCHECKGOTO(ncclCudaCallocAsync(&tmpCommAndChans.comm.rankToLocalRank, comm->nRanks, deviceStream,\n"
                "                                    comm->memManager, ncclMemOffload),",
            ),
            (
                "    NCCLCHECKGOTO(ncclCudaCallocAsync(&comm->deviceCountersBlock, 1, deviceStream, comm->memManager), ret, fail);",
                "    NCCLCHECKGOTO(ncclCudaCallocAsync(&comm->deviceCountersBlock, 1, deviceStream, comm->memManager, ncclMemOffload), ret, fail);",
            ),
            (
                "    NCCLCHECKGOTO(ncclCudaCallocAsync(&tmpCommAndChans.comm.denseToUserRank, nRanks, deviceStream, comm->memManager),\n"
                "                  ret, fail);",
                "    NCCLCHECKGOTO(ncclCudaCallocAsync(&tmpCommAndChans.comm.denseToUserRank, nRanks, deviceStream, comm->memManager, ncclMemOffload),\n"
                "                  ret, fail);",
            ),
        ],
    )

    # 6. src/transport/net.cc (+9 lines ONLY: tag 3 GDRDMA channel buffer allocations as ncclMemScratch;
    #    ZERO proxySuspendMr / proxyResumeMr / proxy.cc changes!)
    patch_file(
        os.path.join(nccl_dir, "src/transport/net.cc"),
        [
            (
                "      NCCLCHECK(ncclP2pAllocateShareableBuffer(state->size, 0, &state->ipcDesc, (void**)&state->cudaBuff));",
                "      bool canOffload = (sameProcess && ncclCuMemEnable());\n"
                "      NCCLCHECK(ncclP2pAllocateShareableBuffer(state->size, 0, &state->ipcDesc, (void**)&state->cudaBuff, -1,\n"
                "                                               canOffload ? proxyState->memManager : nullptr,\n"
                "                                               canOffload ? ncclMemScratch : ncclMemPersist));",
            ),
            (
                "        NCCLCHECK(ncclP2pAllocateShareableBuffer(map->mems[NCCL_NET_MAP_DEVMEM].size, 0,\n"
                "                                                 &map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc,\n"
                "                                                 (void**)&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr));",
                "        bool canOffload = (map->sameProcess && resources->sameDevice && ncclCuMemEnable());\n"
                "        NCCLCHECK(ncclP2pAllocateShareableBuffer(map->mems[NCCL_NET_MAP_DEVMEM].size, 0,\n"
                "                                                 &map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc,\n"
                "                                                 (void**)&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, -1,\n"
                "                                                 canOffload ? proxyState->memManager : nullptr,\n"
                "                                                 canOffload ? ncclMemScratch : ncclMemPersist));",
            ),
            (
                "        NCCLCHECK(ncclP2pAllocateShareableBuffer(map->mems[NCCL_NET_MAP_DEVMEM].size, 0,\n"
                "                                                 &map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc,\n"
                "                                                 (void**)&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr));",
                "        bool canOffload = (map->sameProcess && resources->sameDevice);\n"
                "        NCCLCHECK(ncclP2pAllocateShareableBuffer(map->mems[NCCL_NET_MAP_DEVMEM].size, 0,\n"
                "                                                 &map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc,\n"
                "                                                 (void**)&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, -1,\n"
                "                                                 canOffload ? proxyState->memManager : nullptr,\n"
                "                                                 canOffload ? ncclMemScratch : ncclMemPersist));",
            ),
        ],
    )

    # 7. src/transport/net_ib/reg.cc (+14 lines: auto-lookup stable ibv_mr* from libvcomm_pool)
    patch_file(
        os.path.join(nccl_dir, "src/transport/net_ib/reg.cc"),
        [
            (
                '#include "common.h"',
                '#include "common.h"\n#ifndef VCOMM_POOL_NO_VERBS_INCLUDE\n#define VCOMM_POOL_NO_VERBS_INCLUDE\n#endif\n#include "vcomm_pool.h"',
            ),
            (
                "ncclResult_t ncclIbRegMrDmaBufInternal2(ncclIbNetCommDevBase* base, void* data, size_t size, int type, uint64_t offset,\n"
                "                                        int fd, uint64_t mrFlags, ibv_mr** mhandle) {\n"
                "  static thread_local uintptr_t pageSize = 0;",
                "ncclResult_t ncclIbRegMrDmaBufInternal2(ncclIbNetCommDevBase* base, void* data, size_t size, int type, uint64_t offset,\n"
                "                                        int fd, uint64_t mrFlags, ibv_mr** mhandle) {\n"
                "  if (type == NCCL_PTR_CUDA) {\n"
                "    unsigned int vflags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC;\n"
                "    if (ncclIbRelaxedOrderingEnabled && (mrFlags & NCCL_NET_MR_FLAG_FORCE_SO) == 0) vflags |= IBV_ACCESS_RELAXED_ORDERING;\n"
                "    struct ibv_mr* vmr = nullptr;\n"
                "    if (vcommPoolTryRegMr(base->pd, data, size, vflags, VCOMM_MR_MODE_UMBRELLA_VALID, &vmr) == VCOMM_SUCCESS) {\n"
                "      *mhandle = vmr;\n"
                "      return ncclSuccess;\n"
                "    }\n"
                "  }\n"
                "  static thread_local uintptr_t pageSize = 0;",
            ),
            (
                "ncclResult_t ncclIbDeregMrInternal(ncclIbNetCommDevBase* base, ibv_mr* mhandle) {\n"
                "  struct ncclIbMrCache* cache = &ncclIbDevs[base->ibDevN].mrCache;",
                "ncclResult_t ncclIbDeregMrInternal(ncclIbNetCommDevBase* base, ibv_mr* mhandle) {\n"
                "  if (vcommPoolTryDeregMr(mhandle) == VCOMM_SUCCESS) return ncclSuccess;\n"
                "  struct ncclIbMrCache* cache = &ncclIbDevs[base->ibDevN].mrCache;",
            ),
        ],
    )

    # 8. src/mem_manager.cc (~100 lines: lifecycle + thin Suspend/Resume/Batch/WithWorld delegation to libvcomm_pool)
    patch_file(
        os.path.join(nccl_dir, "src/mem_manager.cc"),
        [
            (
                "#include <mutex>",
                '#include <mutex>\n#include <thread>\n#include <vector>\n#ifndef VCOMM_POOL_NO_VERBS_INCLUDE\n#define VCOMM_POOL_NO_VERBS_INCLUDE\n#endif\n#include "vcomm_pool.h"',
            ),
            (
                "  mgr->commCudaDev = comm->cudaDev;\n\n  COMPILER_ATOMIC_STORE(&mgr->initialized, 1, std::memory_order_release);",
                "  mgr->commCudaDev = comm->cudaDev;\n"
                "  vcommPoolConfig_t vcfg;\n"
                "  vcommPoolDefaultConfig(&vcfg, comm->cudaDev);\n"
                "  if (vcommPoolCreate(&vcfg, &mgr->vcommPool) != VCOMM_SUCCESS) mgr->vcommPool = nullptr;\n\n"
                "  COMPILER_ATOMIC_STORE(&mgr->initialized, 1, std::memory_order_release);",
            ),
            (
                "  mgr->entries = nullptr;\n  mgr->numEntries = 0;\n\n  // Explicitly call destructor for std::mutex",
                "  mgr->entries = nullptr;\n  mgr->numEntries = 0;\n"
                "  if (mgr->vcommPool != nullptr) { vcommPoolDestroy(mgr->vcommPool); mgr->vcommPool = nullptr; }\n\n"
                "  // Explicitly call destructor for std::mutex",
            ),
            (
                "ncclResult_t ncclDynMemMarkExportToPeer(struct ncclMemManager* manager, void* ptr, int peerRank) {\n"
                "  if (ncclParamMemManagerDisable()) return ncclSuccess;\n"
                "  if (manager == nullptr || ptr == nullptr) return ncclInternalError;",
                "ncclResult_t ncclDynMemMarkExportToPeer(struct ncclMemManager* manager, void* ptr, int peerRank) {\n"
                "  if (ncclParamMemManagerDisable()) return ncclSuccess;\n"
                "  if (manager == nullptr || ptr == nullptr) return ncclInternalError;\n"
                "  if (manager->vcommPool != nullptr && vcommPoolMarkIpcExported(manager->vcommPool, ptr) == VCOMM_SUCCESS) return ncclSuccess;",
            ),
            (
                "  CUDACHECK(cudaDeviceSynchronize());\n"
                "  NCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xBEEF), ret, fail);",
                "  CUDACHECK(cudaDeviceSynchronize());\n"
                "  if (comm->proxyState) {\n"
                "    while (COMPILER_ATOMIC_LOAD(&comm->proxyState->progressState.active, std::memory_order_acquire) != nullptr) std::this_thread::yield();\n"
                "  }\n"
                "  NCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xBEEF), ret, fail);",
            ),
            (
                "  manager->released = 1;\n\n  INFO(NCCL_ALLOC,\n       \"MemManager: rank %d suspended",
                "  if (manager->vcommPool != nullptr && vcommPoolSuspend(manager->vcommPool) != VCOMM_SUCCESS) {\n"
                "    ret = ncclInternalError; goto fail;\n"
                "  }\n"
                "  manager->released = 1;\n\n  INFO(NCCL_ALLOC,\n       \"MemManager: rank %d suspended",
            ),
            (
                "  ncclResult_t ret = ncclSuccess;\n  int restoredLocalCount = 0;",
                "  ncclResult_t ret = ncclSuccess;\n  int restoredLocalCount = 0;\n"
                "  if (manager->vcommPool != nullptr && vcommPoolResume(manager->vcommPool) != VCOMM_SUCCESS) {\n"
                "    return ncclInternalError;\n"
                "  }",
            ),
            (
                "  free(allInfos);\n  return ret;\n}\n\n/*\n * Public Communicator Suspend/Resume APIs",
                "  free(allInfos);\n"
                "  if (ret == ncclSuccess && manager->vcommPool != nullptr) {\n"
                "    ret = bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xCAFE);\n"
                "  }\n"
                "  return ret;\n}\n\n/*\n * Public Communicator Suspend/Resume APIs",
            ),
            (
                "  ncclMemManager* manager = comm->memManager;\n  switch (stat) {\n  case ncclStatGpuMemTotal:\n"
                "    *value = COMPILER_ATOMIC_LOAD(&manager->totalPersist, std::memory_order_relaxed) +\n"
                "             COMPILER_ATOMIC_LOAD(&manager->totalScratch, std::memory_order_relaxed) +\n"
                "             COMPILER_ATOMIC_LOAD(&manager->totalOffload, std::memory_order_relaxed);\n"
                "    return ncclSuccess;\n"
                "  case ncclStatGpuMemPersist:\n"
                "    *value = COMPILER_ATOMIC_LOAD(&manager->totalPersist, std::memory_order_relaxed);\n"
                "    return ncclSuccess;\n"
                "  case ncclStatGpuMemSuspend:\n"
                "    *value = COMPILER_ATOMIC_LOAD(&manager->totalScratch, std::memory_order_relaxed) +\n"
                "             COMPILER_ATOMIC_LOAD(&manager->totalOffload, std::memory_order_relaxed);\n"
                "    return ncclSuccess;\n"
                "  case ncclStatGpuMemSuspended:\n"
                "    // Boolean: 0=active, 1=suspended\n"
                "    *value = manager->released ? 1 : 0;\n"
                "    return ncclSuccess;\n"
                "  default:\n"
                "    return ncclInvalidArgument;\n"
                "  }\n}",
                "  ncclMemManager* manager = comm->memManager;\n"
                "  vcommPoolStats_t vs = {};\n"
                "  if (manager->vcommPool) vcommPoolGetStats(manager->vcommPool, &vs);\n"
                "  switch (stat) {\n"
                "  case ncclStatGpuMemTotal:\n"
                "    *value = COMPILER_ATOMIC_LOAD(&manager->totalPersist, std::memory_order_relaxed) +\n"
                "             COMPILER_ATOMIC_LOAD(&manager->totalScratch, std::memory_order_relaxed) +\n"
                "             COMPILER_ATOMIC_LOAD(&manager->totalOffload, std::memory_order_relaxed) + vs.total_aligned_bytes +\n"
                "             vs.total_ctrl_compacted_bytes;\n"
                "    return ncclSuccess;\n"
                "  case ncclStatGpuMemPersist:\n"
                "    *value = COMPILER_ATOMIC_LOAD(&manager->totalPersist, std::memory_order_relaxed) + vs.total_ctrl_compacted_bytes;\n"
                "    return ncclSuccess;\n"
                "  case ncclStatGpuMemSuspend:\n"
                "    *value = COMPILER_ATOMIC_LOAD(&manager->totalScratch, std::memory_order_relaxed) +\n"
                "             COMPILER_ATOMIC_LOAD(&manager->totalOffload, std::memory_order_relaxed) + vs.total_aligned_bytes;\n"
                "    return ncclSuccess;\n"
                "  case ncclStatGpuMemSuspended:\n"
                "    *value = manager->released ? 1 : 0;\n"
                "    return ncclSuccess;\n"
                "  case ncclStatOffloadPayload:\n"
                "    *value = vs.total_live_payload + vs.total_ctrl_compacted_payload;\n"
                "    return ncclSuccess;\n"
                "  case ncclStatHostArenaPoolBytes:\n"
                "    *value = vs.host_arena_bytes;\n"
                "    return ncclSuccess;\n"
                "  default:\n"
                "    return ncclInvalidArgument;\n"
                "  }\n}\n\n"
                "static ncclResult_t ncclVCommThinBatchBarrier(ncclComm_t* comms, int nComms, ncclComm_t worldComm, int tag) {\n"
                "  if (worldComm != nullptr) {\n"
                "    return bootstrapBarrier(worldComm->bootstrap, worldComm->rank, worldComm->nRanks, tag);\n"
                "  }\n"
                "  // Deduplicate identical-world subgroups; run distinct orthogonal subgroups concurrently (deadlock-free)\n"
                "  std::vector<ncclComm_t> reps;\n"
                "  for (int k = 0; k < nComms; k++) {\n"
                "    if (!comms[k] || !comms[k]->bootstrap) continue;\n"
                "    bool sameWorld = (!reps.empty() && comms[k]->nRanks == reps[0]->nRanks && comms[k]->rank == reps[0]->rank &&\n"
                "                      comms[k]->nNodes == reps[0]->nNodes && comms[k]->nRanks == comms[k]->nNodes);\n"
                "    if (reps.empty() || !sameWorld) reps.push_back(comms[k]);\n"
                "  }\n"
                "  if (reps.size() <= 1) {\n"
                "    return reps.empty() ? ncclSuccess : bootstrapBarrier(reps[0]->bootstrap, reps[0]->rank, reps[0]->nRanks, tag);\n"
                "  }\n"
                "  std::vector<ncclResult_t> errs(reps.size(), ncclSuccess);\n"
                "  std::vector<std::thread> ths;\n"
                "  for (size_t i = 0; i < reps.size(); i++) {\n"
                "    ths.emplace_back([&, i]() { errs[i] = bootstrapBarrier(reps[i]->bootstrap, reps[i]->rank, reps[i]->nRanks, tag); });\n"
                "  }\n"
                "  for (auto& t : ths) t.join();\n"
                "  for (ncclResult_t e : errs) if (e != ncclSuccess) return e;\n"
                "  return ncclSuccess;\n"
                "}\n\n"
                "NCCL_API(ncclResult_t, ncclCommSuspendBatchWithWorld, ncclComm_t* comms, int nComms, ncclComm_t worldComm, int flags);\n"
                "ncclResult_t ncclCommSuspendBatchWithWorld(ncclComm_t* comms, int nComms, ncclComm_t worldComm, int flags) {\n"
                "  if (nComms <= 0 || comms == nullptr) return ncclSuccess;\n"
                "  if (!(flags & NCCL_SUSPEND_MEM)) return ncclSuccess;\n"
                "  std::vector<vcommPool_t> pools;\n"
                "  pools.reserve(nComms);\n"
                "  int saveDev = 0;\n"
                "  CUDACHECK(cudaGetDevice(&saveDev));\n"
                "  CUDACHECK(cudaSetDevice(comms[0]->cudaDev));\n"
                "  CUDACHECK(cudaDeviceSynchronize());\n"
                "  for (int k = 0; k < nComms; k++) {\n"
                "    if (comms[k] && comms[k]->proxyState) {\n"
                "      while (COMPILER_ATOMIC_LOAD(&comms[k]->proxyState->progressState.active, std::memory_order_acquire) != nullptr)\n"
                "        std::this_thread::yield();\n"
                "    }\n"
                "    if (comms[k] && comms[k]->memManager && comms[k]->memManager->vcommPool) {\n"
                "      pools.push_back(comms[k]->memManager->vcommPool);\n"
                "    }\n"
                "  }\n"
                "  NCCLCHECK(ncclVCommThinBatchBarrier(comms, nComms, worldComm, 0xBEEF));\n"
                "  if (!pools.empty() && vcommPoolSuspendBatch(pools.data(), (int)pools.size()) != VCOMM_SUCCESS) {\n"
                "    cudaSetDevice(saveDev);\n"
                "    return ncclInternalError;\n"
                "  }\n"
                "  for (int k = 0; k < nComms; k++) if (comms[k] && comms[k]->memManager) comms[k]->memManager->released = 1;\n"
                "  CUDACHECK(cudaSetDevice(saveDev));\n"
                "  return ncclSuccess;\n"
                "}\n\n"
                "NCCL_API(ncclResult_t, ncclCommResumeBatchWithWorld, ncclComm_t* comms, int nComms, ncclComm_t worldComm);\n"
                "ncclResult_t ncclCommResumeBatchWithWorld(ncclComm_t* comms, int nComms, ncclComm_t worldComm) {\n"
                "  if (nComms <= 0 || comms == nullptr) return ncclSuccess;\n"
                "  std::vector<vcommPool_t> pools;\n"
                "  pools.reserve(nComms);\n"
                "  int saveDev = 0;\n"
                "  CUDACHECK(cudaGetDevice(&saveDev));\n"
                "  CUDACHECK(cudaSetDevice(comms[0]->cudaDev));\n"
                "  for (int k = 0; k < nComms; k++) {\n"
                "    if (comms[k] && comms[k]->memManager && comms[k]->memManager->vcommPool) {\n"
                "      pools.push_back(comms[k]->memManager->vcommPool);\n"
                "    }\n"
                "  }\n"
                "  if (!pools.empty() && vcommPoolResumeBatch(pools.data(), (int)pools.size()) != VCOMM_SUCCESS) {\n"
                "    cudaSetDevice(saveDev);\n"
                "    return ncclInternalError;\n"
                "  }\n"
                "  for (int k = 0; k < nComms; k++) if (comms[k] && comms[k]->memManager) comms[k]->memManager->released = 0;\n"
                "  NCCLCHECK(ncclVCommThinBatchBarrier(comms, nComms, worldComm, 0xCAFE));\n"
                "  CUDACHECK(cudaSetDevice(saveDev));\n"
                "  return ncclSuccess;\n"
                "}\n\n"
                "NCCL_API(ncclResult_t, ncclCommSuspendBatch, ncclComm_t* comms, int nComms, int flags);\n"
                "ncclResult_t ncclCommSuspendBatch(ncclComm_t* comms, int nComms, int flags) {\n"
                "  return ncclCommSuspendBatchWithWorld(comms, nComms, nullptr, flags);\n"
                "}\n\n"
                "NCCL_API(ncclResult_t, ncclCommResumeBatch, ncclComm_t* comms, int nComms);\n"
                "ncclResult_t ncclCommResumeBatch(ncclComm_t* comms, int nComms) {\n"
                "  return ncclCommResumeBatchWithWorld(comms, nComms, nullptr);\n"
                "}",
            ),
        ],
    )
    print("\n=== ALL THIN ADAPTER HOOKS APPLIED CLEANLY ===")


if __name__ == "__main__":
    main()
