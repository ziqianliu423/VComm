# VComm System Architecture & Code Guide

This document details the four core technical mechanisms of **VComm** and maps each design component directly to its C++/CUDA implementation in [`vcomm_nccl/`](../vcomm_nccl/) and [`benchmarks/`](../benchmarks/).

---

## 1. Root-Cause Diagnosis: Why Existing Offloaders Fail Over Multi-Node RDMA

1. **Linux Kernel `ib_umem_dmabuf` Pinning Deadlock (Bilateral RDMA)**:
   - When `NCCL_CUMEM_ENABLE=1` and `NCCL_NET_GDR_LEVEL=SYS` are active, `ncclTransport::net` registers GPU VMM buffers via `cuMemGetHandleForAddressRange(DMA_BUF_FD)` + `ibv_reg_dmabuf_mr`.
   - Even if user space calls `cuMemUnmap` + `cuMemRelease`, the Linux RDMA subsystem (`ib_umem_dmabuf`) continues holding a kernel reference on the `dma-buf` file, **preventing physical GPU HBM pages from returning to `cudaMemGetInfo`** until every `ibv_mr` reference inside `ibDev->mrCache` drops to zero.
   - `Ant ASystem AMem` explicitly skips these buffers (`"defensive remove"` in `sendProxyConnect`, `recvProxyConnect`, and `sharedNetBuffersInit`), while upstream `NCCL 2.32.7` omits `memManager` tracking on `DEVMEM` / `SHARED_DEVMEM` and never flushes `mrCache` during suspend—leaking **`86.7%` (`4,994–5,026 MB`)** of communication HBM on a 3-node 8-communicator setup.

2. **`RKey` Drift & Global Synchronization Storm (One-Sided Symmetric Heaps)**:
   - On Linux `rdma-core`, calling `ibv_rereg_mr` on a `dma-buf` MR fails immediately with `EINVAL`.
   - Deregistering and re-registering `ibv_reg_dmabuf_mr` after VMM remapping mutates the NIC `rkey`, breaking pre-captured one-sided IBGDA/RDMA CUDA Graphs and requiring an $O(N^2)$ cross-node `AllGather` barrier on every wake-up, while leaving freed physical pages exposed to stray remote RDMA writes during sleep.

3. **2 MiB VMM Padding Write Amplification & Kernel Syscall Serialization**:
   - Control-plane structures (`ncclDevComm`, channel ring/tree tables, `workFifo`) occupy only a few hundred bytes to tens of kilobytes each, yet CUDA VMM pads every allocation to a `2 MiB` physical granularity (`1,826×–2,191×` PCIe write amplification).
   - Worse, across 8 communicators on 3 nodes, naive per-buffer management executes **`~912` `cuMemCreate/Map/Unmap` calls**, **`~1,280` `ibv_reg_dmabuf_mr/dereg_mr` calls**, **`528` loopback TCP proxy RPCs**, and **`32` cross-node TCP bootstrap barriers**.

---

## 2. Pillar I & II: One-Sided `VComm-SymmEP` (`Invariant-RKey` + Hardware Fencing)

Implemented in [`benchmarks/vcomm_invariant_rkey_bench.cpp`](../benchmarks/vcomm_invariant_rkey_bench.cpp) and [`benchmarks/vcomm_symm_ep_bench.cu`](../benchmarks/vcomm_symm_ep_bench.cu):

- **Cross-Node Symmetric VA Slab Reservation**:
  - Ranks negotiate an identical, non-colliding virtual base (`symBase = 0x200000000000`) via `cuMemAddressReserve` at initialization. During `Suspend()`, only `cuMemUnmap` + `cuMemRelease` are invoked; `symBase` remains reserved at zero physical HBM cost.
- **Unprivileged DEVX Top-Level `Indirect MKey` (`Invariant-RKey`)**:
  - Creates a zero-based `MKC_ACCESS_MODE_KLMS` indirect memory key on ConnectX-7 via `mlx5dv_devx_obj_create(MLX5_CMD_OP_CREATE_MKEY)` + `mlx5dv_create_mkey`. Its `rkey` is exported to remote EP peers **once at job startup** and never changes across any number of sleep/wake cycles.
- **`1.48 µs` Hardware Sleep Fencing (`ibv_wr_local_inv`)**:
  - Before unmapping physical GPU pages on `Suspend()`, posts `ibv_wr_local_inv(imkey)` onto a local loopback UMR QP. Any stray remote one-sided `RDMA Write` during sleep is hardware-rejected (`IBV_WC_REM_ACCESS_ERR`) before touching PCIe/HBM, while the QP is auto-recovered (`ERR -> RESET -> INIT -> RTR -> RTS`) on `Resume()`.
- **`2.83 µs` $O(1)$ Local `UMR` Page-Table Rebinding**:
  - On `Resume()`, allocates fresh physical HBM (`cuMemCreate` + `cuMemMap`), creates a local `leaf_mr` (`ibv_reg_dmabuf_mr`), and posts an inline `mlx5dv_wr_mkey_configure` + `mlx5dv_wr_set_mkey_layout_list` WQE (`<= 1 GiB` KLM slices) to atomically repoint the invariant `Indirect MKey` to the new `leaf_mr->lkey`—with **`0.000 ms` cross-node synchronization**.

---

## 3. Pillar III & IV: Bilateral `VComm-NCCL` Turbo (`SuperSlab` + `Umbrella MR` + `Arena`)

Implemented in [`vcomm_nccl/`](../vcomm_nccl/) (clean patch in [`patches/vcomm_nccl_v2.32.7.patch`](../patches/vcomm_nccl_v2.32.7.patch)):

### 3.1 Zero-Copy GPUDirect RDMA Scratch Tracking
- **Files**: [`vcomm_nccl/src/transport/net.cc`](../vcomm_nccl/src/transport/net.cc), [`vcomm_nccl/src/include/proxy.h`](../vcomm_nccl/src/include/proxy.h), [`vcomm_nccl/src/proxy.cc`](../vcomm_nccl/src/proxy.cc), [`vcomm_nccl/src/init.cc`](../vcomm_nccl/src/init.cc)
- Passes `proxyState->memManager` with `ncclMemScratch` to `ncclP2pAllocateShareableBuffer` in `sharedBuffersInit`, `sendProxyConnect`, and `recvProxyConnect`.
- Because NCCL collectives quiesce all in-flight network steps before `Suspend()` and the receiver proxy dynamically piggybacks the refreshed `rkey` inside Ready-to-Receive CTS control packets (`net_ib/p2p.cc`), **0 bytes of network buffers need to be copied over PCIe**.
- Deregisters all channel protocol MRs (`LL`, `LL128`, `SIMPLE`) via `proxySuspendMr` so `ibDev->mrCache` reference counts reach `0`, releasing the kernel `ib_umem_dmabuf` pin.

### 3.2 Contiguous VA `SuperSlab` & Parallel VMM Coalescing (`~912 → 8` VMM Calls)
- **Files**: [`vcomm_nccl/src/include/alloc.h`](../vcomm_nccl/src/include/alloc.h), [`vcomm_nccl/src/include/mem_manager.h`](../vcomm_nccl/src/include/mem_manager.h), [`vcomm_nccl/src/mem_manager.cc`](../vcomm_nccl/src/mem_manager.cc)
- `ncclVCommReserveCommSlabVa()` bump-allocates all dynamic (`Scratch` + `Offload`) virtual addresses of a communicator out of a single `2 GiB` contiguous VA reservation (`manager->vaSlabBase`).
- On `Resume()`, `mapAndCreateSingleComm()` sorts contiguous slab entries (`numExportedPeers == 0`) and coalesces all `~114` disjoint buffers of each communicator into **1 physical `SuperSlab`** (`cuMemCreate` + `cuMemMap` with `gpuDirectRDMACapable = 1`), executed in parallel across `std::thread` workers (`min(nComms, 8)`).
- On subsequent `Suspend()`, `unmapAndReleaseSingleComm()` unmaps and releases the entire communicator in **$O(1)$ (`1` `cuMemUnmap` + `1` `cuMemRelease`)**.

### 3.3 Single `Umbrella DMA-BUF MR` + $O(1)$ `mrCache` Superset Hit (`~1,280 → 8` RDMA Syscalls)
- **Files**: [`vcomm_nccl/src/transport/net.cc`](../vcomm_nccl/src/transport/net.cc) (`sendProxyResumeMr`, `recvProxyResumeMr`), [`vcomm_nccl/src/mem_manager.cc`](../vcomm_nccl/src/mem_manager.cc)
- All `netSendComm` and `netRecvComm` instances on a NIC share a global `ibDev->pd` and `ibDev->mrCache`, whose lookup checks `(addr >= cache.addr && addr + size <= cache.addr + cache.size)`.
- During `Resume()`, the first channel hitting a `SuperSlab` registers **one `Umbrella DMA-BUF MR`** covering the entire `SuperSlab` (`slabBase, slabBytes`). Every remaining channel and protocol (`LL`, `LL128`, `SIMPLE`) calls `ncclNet->regMr(...)`, hitting `mrCache` (`refs++`) in **`~50 ns` user-space time** with **zero `cuMemGetHandleForAddressRange` or `ibv_reg_dmabuf_mr` syscalls**, after which the temporary +1 umbrella reference is automatically dropped (`ncclVCommDropTempUmbrellaMrs`).

### 3.4 Control-Plane Compaction (True 0-Byte PCIe Offload), Stream Overlap & Direct Dispatch
- **Files**: [`vcomm_nccl/src/include/alloc.h`](../vcomm_nccl/src/include/alloc.h), [`vcomm_nccl/src/include/mem_manager.h`](../vcomm_nccl/src/include/mem_manager.h), [`vcomm_nccl/src/mem_manager.cc`](../vcomm_nccl/src/mem_manager.cc)
- Instead of allowing `~384` tiny control-plane structs (`435.34 KB` live payload total across 8 communicators) to bloat into `798 MB` of 2 MiB VMM allocations and then copying them to host RAM during sleep, `ncclVCommTryAllocCtrlPool()` compacts all local non-shareable `ncclMemOffload` objects (`<= 256 KB`) into a single ref-counted, 256-byte-aligned **`2 MiB` persistent GPU slab (`VCommCtrlPlanePool`)** at allocation time:
  - Cuts active training-time NCCL HBM by **`798 MB`** (`6,346 → 5,548 MB`, **`399×`** control-plane compaction);
  - Eliminates **100% of PCIe offloading (`0 B` copied, `0 KB` host staging memory, `0` custom CUDA pack kernels)** while keeping control-plane virtual addresses permanently invariant for pre-captured CUDA Graphs;
  - Automatically releases the `2 MiB` slab via ref-counting when all communicators on the device are destroyed (zero leak across repeated init/destroy cycles), with a clean async `cudaMemcpyAsync` fallback if any shareable or `> 256 KB` `ncclMemOffload` allocation occurs.
- Enqueues `cudaMemsetAsync(superSlab, 0)` on a non-blocking per-device `scrubStream` so GPU flag scrubbing **overlaps concurrently** with CPU Umbrella DMA-BUF MR registration.
- Bypasses loopback proxy TCP sockets via direct in-process `pconn->tcomm->proxySuspendMr / proxyResumeMr` dispatch (`sameProcess == 1`), and coalesces per-communicator TCP bootstrap barriers into **1 Suspend barrier + 1 Resume barrier**.

---

## 4. 64-GPU (8 GPU/Node) Scale-Out Architecture & Production Framework Hooks

### 4.1 Deadlock-Free Heterogeneous Orthogonal Subgroup Barriers (`WithWorld` + Concurrent Threads)
- **Files**: [`vcomm_nccl/src/nccl.h.in`](../vcomm_nccl/src/nccl.h.in), [`vcomm_nccl/src/mem_manager.cc`](../vcomm_nccl/src/mem_manager.cc) (`commPeerSetEquals`, `ncclVCommBatchBarrier`, `ncclCommSuspendBatchWithWorld`, `ncclCommResumeBatchWithWorld`)
- On multi-node hybrid-parallel clusters (`TP/PP/DP/CP/EP`), subgroups differ in membership and may be passed in conflicting orders across ranks.
- `commPeerSetEquals()` performs exact physical membership equivalence checks across `(nRanks, rank, hostHash, pidHash, cudaDev)` for every peer (eliminating false matches between equal-size orthogonal groups such as `TP=4` and `DP=4`).
- When a superset `worldComm` is supplied via `ncclCommSuspendBatchWithWorld` / `ncclCommResumeBatchWithWorld`, all heterogeneous subgroups collapse into **1 global `O(1)`-RTT barrier**. When `worldComm == NULL`, identical peer-set equivalence classes are deterministically deduplicated via `argmin(commHash)` and all distinct orthogonal barriers run **concurrently on worker threads**, preventing Dining-Philosophers cyclic deadlocks regardless of per-rank communicator ordering.

### 4.2 Full-Coverage Intra-Node NVLink P2P (`IPC SuperSlab`), Hopper/Blackwell NVLS & PXN Offload
- **Files**: [`vcomm_pool/src/vcomm_pool.cpp`](../vcomm_pool/src/vcomm_pool.cpp), [`vcomm_nccl/src/transport/p2p.cc`](../vcomm_nccl/src/transport/p2p.cc), [`vcomm_nccl/src/transport/nvls.cc`](../vcomm_nccl/src/transport/nvls.cc), [`vcomm_nccl/src/transport/net.cc`](../vcomm_nccl/src/transport/net.cc), [`vcomm_nccl/src/mem_manager.cc`](../vcomm_nccl/src/mem_manager.cc)
- **4-GiB-Aligned `IPC SuperSlab` + 1:1 Peer Mirror VA Slabs**:
  - CUDA VMM `cuMemMap` requires `offset == 0` and mapping an entire physical handle. Each pool reserves a `4 GiB`-aligned owner `ipc_va_base` (`4 KiB` sub-alignment) and each peer reserves a 1:1 mirror `peer_va_base` per `(peer_rank, owner_slab_base)`.
  - Cold P2P/PXN buffers pack densely into `64 MiB` shared physical chunks (deduplicating dozens of channel exports per peer into 1–2 imports) and coalesce into **1 physical `IPC SuperSlab` handle** on `Resume()`, mapped at `peer_va_base + 0` (`offset = 0`) so all pre-captured CUDA Graph pointers remain bit-invariant.
- **`4 KiB` Header-Only P2P Backup (`>99.9%` PCIe Reduction)**:
  - Only the `4 KiB` stateful `ncclSendMem` / `ncclRecvMem` header (`head`, `tail`, `connFifo`, `offsFifo`) is copied to a persistent pinned `ipc_host_buf` (with adjacent headers merged into a single async DMA), while `LL / LL128 / SIMPLE` data regions are scrubbed on-GPU via `cudaMemsetAsync(0)`.
- **Single-Round Intra-Node Exchange + Parallel Per-Peer UDS / FABRIC Re-Import**:
  - `ncclVCommResumeIpcBatch()` exchanges all pools' `IPC SuperSlab` descriptors in **1 `bootstrapIntraNodeAllGather` (`VCommNodePacket`)** per local endpoint group (`rawHostHash / rawPidHash` + `argmin(commHash)` carrier), then fetches `POSIX_FD` handles concurrently per peer PID (`ncclProxyClientGetFdBlocking`) or imports `CU_MEM_HANDLE_TYPE_FABRIC` directly.
- **Hopper / Blackwell NVLS Multicast (`cuMulticastUnbind` / `cuMulticastBindMem`) & PXN**:
  - `ncclVCommSuspendNvlsBatch()` / `ncclVCommResumeNvlsBatch()` unbinds and releases `nvlsResources->dataUc` (`0 B` PCIe copy) and `creditUc` (`<= 4 KiB` credit header copy) across `refCount`-shared communicators and rebinds `ncclMcPartitionBindMem` on wake-up, while `channel.cc` / `genk_runtime.cc` compact `nvlsDevPeers`, `collnetDevPeers`, and `genkComm` tables into the `STATEFUL` slab (`0 B` `Persist` leak).
  - Single-communicator `ncclCommSuspend` / `ncclCommResume` routes directly onto `ncclCommSuspendBatchWithWorld` / `ncclCommResumeBatchWithWorld` so both single-comm loops and batched calls get identical full-coverage acceleration.

### 4.3 PyTorch `ProcessGroupNCCL`, DeepEP & `veRL` / `slime` Production Integration
- **Zero-Recompile PyTorch Interceptor**: [`python/vcomm/csrc/vcomm_pg_hook.cpp`](../python/vcomm/csrc/vcomm_pg_hook.cpp) (`libvcomm_pg_hook.so`) interposes `ncclCommInitRank*`, `ncclCommSplit`, `ncclCommShrink`, `ncclCommGrow`, and `ncclCommDestroy` via `LD_PRELOAD`, exposing `VCommProcessGroupHook.suspend_batch()` / `resume_batch()` (`dist.suspend_batch` / `dist.resume_batch`) directly on stock PyTorch wheels. For source builds, [`patches/pytorch_pg_nccl_vcomm.patch`](../patches/pytorch_pg_nccl_vcomm.patch) provides the native pybind11 bindings on `c10d::ProcessGroupNCCL`.
- **DeepEP Symmetric Heap Adapter**: [`python/vcomm/csrc/vcomm_symm_ep_lib.cpp`](../python/vcomm/csrc/vcomm_symm_ep_lib.cpp) (`libvcomm_symm_ep.so`) + [`python/vcomm/deepep_hook.py`](../python/vcomm/deepep_hook.py) (`VCommDeepEPBuffer`) wraps ConnectX-7 `mlx5dv` `Indirect MKey + Local_Inv + UMR + CUDA VMM` and exposes zero-copy PyTorch CUDA tensors over invariant `symBase` via `__cuda_array_interface__`.
- **Colocated RL Lifecycle**: [`python/vcomm/rl_lifecycle.py`](../python/vcomm/rl_lifecycle.py) (`VCommColocatedManager`, `VerlActorHookMixin`, `SlimeEngineHookMixin`) orchestrates atomic `offload_actor()` and `onload_actor()` transitions across both NCCL ProcessGroups and DeepEP Buffers.
