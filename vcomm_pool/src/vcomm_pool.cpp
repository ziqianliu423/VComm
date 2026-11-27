/*************************************************************************
 * VCommPool Core Implementation (libvcomm_pool)
 *
 * Standalone, library-agnostic GPU-NIC virtualized communication memory pool.
 * Zero dependency on NCCL, NVSHMEM, DeepEP, or PyTorch.
 *
 * SPDX-License-Identifier: Apache-2.0
 *************************************************************************/

#include "vcomm_pool.h"

#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

extern "C" {
struct vcommPackSlice {
  void* gpu_ptr;
  void* host_dev_ptr;
  uint32_t bytes;
  uint32_t pad;
};
cudaError_t vcommLaunchPackKernel(const struct vcommPackSlice* slices_dev, int num_slices, cudaStream_t stream);
cudaError_t vcommLaunchUnpackKernel(const struct vcommPackSlice* slices_dev, int num_slices, cudaStream_t stream);
}

namespace {

using Clock = std::chrono::steady_clock;
static inline double elapsedUs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}

static inline size_t alignUp(size_t v, size_t a) {
  return (v + a - 1) & ~(a - 1);
}

static int readEnvInt(const char* name, int defVal) {
  const char* s = getenv(name);
  if (!s || !*s) return defVal;
  return atoi(s);
}

static constexpr size_t VCOMM_MAX_DEVS = 16;
static constexpr size_t VCOMM_ARENA_MIN_SLAB = 256 * 1024;
static constexpr size_t VCOMM_ARENA_ALIGN = 65536;
static constexpr size_t VCOMM_PACK_SLICE_BYTES = 16 * 1024;
static constexpr size_t VCOMM_PACK_KERNEL_THRESHOLD = 256 * 1024;
static constexpr size_t VCOMM_CTRL_CHUNK_BYTES = 2ULL << 20;      // 2 MiB shared persistent control-plane slab
static constexpr size_t VCOMM_CTRL_ALIGN = 256;                   // 256 B CUDA struct alignment
static constexpr size_t VCOMM_CTRL_COMPACT_MAX_OBJ = 256 * 1024;  // <= 256 KB local STATEFUL objects compacted
static constexpr size_t VCOMM_DEFAULT_VA_SLAB_CAP = 2ULL << 30;
static constexpr size_t VCOMM_DEFAULT_MAX_SUPERSLAB = 2ULL << 30;

// =========================================================================
// Persistent Per-Device 2 MiB Control-Plane Compaction Pool (Opt 1b)
//
// Compacts small local non-shareable VCOMM_ALLOC_STATEFUL objects (<= 256 KB)
// across ALL pools on a GPU into a shared, ref-counted 2 MiB persistent VMM
// slab. Eliminates 2 MiB VMM padding bloat during active training (~0.8-1.5 GiB
// saved at scale) AND achieves true 0-byte PCIe copy / 0 KB Host Arena during
// suspend/resume while preserving permanent VA invariance for CUDA Graphs.
// =========================================================================
struct CtrlFreeRange {
  size_t offset = 0;
  size_t bytes = 0;
};

struct CtrlChunk {
  CUdeviceptr va_base = 0;
  CUmemGenericAllocationHandle handle = 0;
  size_t cap = 0;
  size_t offset = 0;
  int active_allocs = 0;
  std::vector<CtrlFreeRange> free_ranges;
};

struct CtrlAllocMeta {
  CUdeviceptr chunk_base = 0;
  size_t chunk_offset = 0;
  size_t aligned_bytes = 0;
  size_t payload_bytes = 0;
};

struct DeviceCtrlCompactionPool {
  std::mutex mtx;
  std::vector<CtrlChunk> chunks;
  std::unordered_map<void*, CtrlAllocMeta> allocs;
  size_t total_slab_bytes = 0;

  vcommResult_t alloc(CUdevice cu_dev, int gdr_vmm_supported, size_t granularity, size_t requested_bytes,
                      void** out_ptr, size_t* out_aligned_bytes) {
    size_t aligned = alignUp(requested_bytes, VCOMM_CTRL_ALIGN);
    std::lock_guard<std::mutex> lk(mtx);

    // 1. Reuse a freed span inside an existing 2 MiB slab (prevents fragmentation under comm churn)
    for (auto& chunk : chunks) {
      for (size_t r = 0; r < chunk.free_ranges.size(); r++) {
        if (chunk.free_ranges[r].bytes >= aligned) {
          size_t off = chunk.free_ranges[r].offset;
          if (chunk.free_ranges[r].bytes == aligned) {
            chunk.free_ranges.erase(chunk.free_ranges.begin() + (ptrdiff_t)r);
          } else {
            chunk.free_ranges[r].offset += aligned;
            chunk.free_ranges[r].bytes -= aligned;
          }
          chunk.active_allocs++;
          void* ptr = (void*)(chunk.va_base + off);
          allocs[ptr] = {chunk.va_base, off, aligned, requested_bytes};
          *out_ptr = ptr;
          if (out_aligned_bytes) *out_aligned_bytes = aligned;
          return VCOMM_SUCCESS;
        }
      }
    }

    // 2. Bump-allocate from an existing 2 MiB slab with tail room
    for (auto& chunk : chunks) {
      if (chunk.offset + aligned <= chunk.cap) {
        size_t off = chunk.offset;
        chunk.offset += aligned;
        chunk.active_allocs++;
        void* ptr = (void*)(chunk.va_base + off);
        allocs[ptr] = {chunk.va_base, off, aligned, requested_bytes};
        *out_ptr = ptr;
        if (out_aligned_bytes) *out_aligned_bytes = aligned;
        return VCOMM_SUCCESS;
      }
    }

    // 3. Allocate a new 2 MiB persistent CUDA VMM slab on this device
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = cu_dev;
    if (gdr_vmm_supported) prop.allocFlags.gpuDirectRDMACapable = 1;

    size_t gran = granularity ? granularity : VCOMM_CTRL_CHUNK_BYTES;
    size_t chunk_bytes = alignUp(std::max<size_t>(VCOMM_CTRL_CHUNK_BYTES, gran), gran);
    if (aligned > chunk_bytes) return VCOMM_ERR_INVALID;

    CUmemGenericAllocationHandle handle = 0;
    CUdeviceptr base = 0;
    if (cuMemCreate(&handle, chunk_bytes, &prop, 0) != CUDA_SUCCESS) return VCOMM_ERR_CUDA;
    if (cuMemAddressReserve(&base, chunk_bytes, gran, 0, 0) != CUDA_SUCCESS) {
      cuMemRelease(handle);
      return VCOMM_ERR_CUDA;
    }

    CUmemAccessDesc acc = {};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (cuMemMap(base, chunk_bytes, 0, handle, 0) != CUDA_SUCCESS ||
        cuMemSetAccess(base, chunk_bytes, &acc, 1) != CUDA_SUCCESS) {
      cuMemUnmap(base, chunk_bytes);
      cuMemAddressFree(base, chunk_bytes);
      cuMemRelease(handle);
      return VCOMM_ERR_CUDA;
    }

    CtrlChunk c;
    c.va_base = base;
    c.handle = handle;
    c.cap = chunk_bytes;
    c.offset = aligned;
    c.active_allocs = 1;
    chunks.push_back(std::move(c));
    total_slab_bytes += chunk_bytes;

    void* ptr = (void*)base;
    allocs[ptr] = {base, 0, aligned, requested_bytes};
    *out_ptr = ptr;
    if (out_aligned_bytes) *out_aligned_bytes = aligned;
    return VCOMM_SUCCESS;
  }

  bool freePtrLocked(void* ptr) {
    auto it = allocs.find(ptr);
    if (it == allocs.end()) return false;
    CtrlAllocMeta meta = it->second;
    allocs.erase(it);

    for (size_t i = 0; i < chunks.size(); i++) {
      if (chunks[i].va_base == meta.chunk_base) {
        chunks[i].active_allocs--;
        if (chunks[i].active_allocs <= 0) {
          cuMemUnmap(chunks[i].va_base, chunks[i].cap);
          cuMemRelease(chunks[i].handle);
          cuMemAddressFree(chunks[i].va_base, chunks[i].cap);
          total_slab_bytes -= chunks[i].cap;
          chunks.erase(chunks.begin() + (ptrdiff_t)i);
        } else {
          // Insert & coalesce free range so repeated comm init/destroy churn never leaks holes
          auto& fr = chunks[i].free_ranges;
          CtrlFreeRange nr = {meta.chunk_offset, meta.aligned_bytes};
          auto pos = std::lower_bound(fr.begin(), fr.end(), nr,
                                      [](const CtrlFreeRange& a, const CtrlFreeRange& b) { return a.offset < b.offset; });
          pos = fr.insert(pos, nr);
          if (pos + 1 != fr.end() && pos->offset + pos->bytes == (pos + 1)->offset) {
            pos->bytes += (pos + 1)->bytes;
            fr.erase(pos + 1);
          }
          if (pos != fr.begin() && (pos - 1)->offset + (pos - 1)->bytes == pos->offset) {
            (pos - 1)->bytes += pos->bytes;
            fr.erase(pos);
          }
          if (!fr.empty() && fr.back().offset + fr.back().bytes == chunks[i].offset) {
            chunks[i].offset = fr.back().offset;
            fr.pop_back();
          }
        }
        break;
      }
    }
    return true;
  }

  bool freePtr(void* ptr) {
    std::lock_guard<std::mutex> lk(mtx);
    return freePtrLocked(ptr);
  }

  void freeMany(const std::vector<void*>& ptrs) {
    if (ptrs.empty()) return;
    std::lock_guard<std::mutex> lk(mtx);
    for (void* ptr : ptrs) freePtrLocked(ptr);
  }

  size_t slabBytes() {
    std::lock_guard<std::mutex> lk(mtx);
    return total_slab_bytes;
  }
};

static DeviceCtrlCompactionPool g_ctrl_pools[VCOMM_MAX_DEVS];
static inline DeviceCtrlCompactionPool& getCtrlPool(int cuda_dev) {
  int idx = (cuda_dev >= 0 && (size_t)cuda_dev < VCOMM_MAX_DEVS) ? cuda_dev : 0;
  return g_ctrl_pools[idx];
}

// =========================================================================
// Persistent Per-Device Mapped Host Staging Pool (Opt 1a)
// =========================================================================
struct ArenaSlot {
  void* host_ptr = nullptr;
  void* dev_ptr = nullptr;
  size_t capacity = 0;
  bool in_use = false;
};

struct DeviceStagingPool {
  std::mutex mtx;
  bool stream_ready = false;
  cudaStream_t pack_stream = nullptr;
  vcommPackSlice* slices_host = nullptr;
  vcommPackSlice* slices_dev = nullptr;
  int slices_cap = 0;
  size_t total_pooled_bytes = 0;
  std::vector<ArenaSlot> slots;

  vcommResult_t ensureResourcesLocked(int cuda_dev, int min_slices) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&mode);
    vcommResult_t ret = VCOMM_SUCCESS;

    if (!stream_ready) {
      if (cudaSetDevice(cuda_dev) != cudaSuccess ||
          cudaStreamCreateWithFlags(&pack_stream, cudaStreamNonBlocking) != cudaSuccess) {
        ret = VCOMM_ERR_CUDA;
        goto out;
      }
      stream_ready = true;
    }

    if (min_slices > slices_cap) {
      int new_cap = (slices_cap == 0) ? 4096 : slices_cap;
      while (new_cap < min_slices) new_cap *= 2;
      if (cudaSetDevice(cuda_dev) != cudaSuccess) {
        ret = VCOMM_ERR_CUDA;
        goto out;
      }
      if (slices_host) {
        cudaFreeHost(slices_host);
        slices_host = nullptr;
        slices_dev = nullptr;
      }
      if (cudaHostAlloc((void**)&slices_host, (size_t)new_cap * sizeof(vcommPackSlice),
                        cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
          cudaHostGetDevicePointer((void**)&slices_dev, slices_host, 0) != cudaSuccess) {
        ret = VCOMM_ERR_CUDA;
        goto out;
      }
      slices_cap = new_cap;
    }

  out:
    cudaThreadExchangeStreamCaptureMode(&mode);
    return ret;
  }

  vcommResult_t acquireSlot(int cuda_dev, size_t needed, int* out_idx, void** out_host, void** out_dev) {
    if (needed == 0) {
      *out_idx = -1;
      *out_host = nullptr;
      *out_dev = nullptr;
      return VCOMM_SUCCESS;
    }
    size_t cap = alignUp(std::max(needed, VCOMM_ARENA_MIN_SLAB), VCOMM_ARENA_ALIGN);
    std::lock_guard<std::mutex> lk(mtx);

    int best = -1;
    for (size_t i = 0; i < slots.size(); i++) {
      if (!slots[i].in_use && slots[i].capacity >= cap) {
        if (best < 0 || slots[i].capacity < slots[best].capacity) best = (int)i;
      }
    }
    if (best >= 0) {
      slots[best].in_use = true;
      *out_idx = best;
      *out_host = slots[best].host_ptr;
      *out_dev = slots[best].dev_ptr;
      return VCOMM_SUCCESS;
    }

    int reuse = -1;
    for (size_t i = 0; i < slots.size(); i++) {
      if (!slots[i].in_use) {
        reuse = (int)i;
        break;
      }
    }

    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaThreadExchangeStreamCaptureMode(&mode);
    vcommResult_t ret = VCOMM_SUCCESS;
    void *new_h = nullptr, *new_d = nullptr;

    if (cudaSetDevice(cuda_dev) != cudaSuccess) {
      ret = VCOMM_ERR_CUDA;
      goto finish;
    }
    if (reuse >= 0 && slots[reuse].host_ptr) {
      total_pooled_bytes -= slots[reuse].capacity;
      cudaFreeHost(slots[reuse].host_ptr);
      slots[reuse] = {};
    }
    if (cudaHostAlloc(&new_h, cap, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer(&new_d, new_h, 0) != cudaSuccess) {
      if (new_h) cudaFreeHost(new_h);
      ret = VCOMM_ERR_CUDA;
      goto finish;
    }
    total_pooled_bytes += cap;
    if (reuse >= 0) {
      slots[reuse] = {new_h, new_d, cap, true};
      *out_idx = reuse;
    } else {
      slots.push_back({new_h, new_d, cap, true});
      *out_idx = (int)slots.size() - 1;
    }
    *out_host = new_h;
    *out_dev = new_d;

  finish:
    cudaThreadExchangeStreamCaptureMode(&mode);
    return ret;
  }

  void releaseSlot(int idx) {
    if (idx < 0) return;
    std::lock_guard<std::mutex> lk(mtx);
    if ((size_t)idx < slots.size()) slots[idx].in_use = false;
  }

  size_t pooledBytes() {
    std::lock_guard<std::mutex> lk(mtx);
    return total_pooled_bytes;
  }
};

static DeviceStagingPool g_staging_pools[VCOMM_MAX_DEVS];
static inline DeviceStagingPool& getStagingPool(int cuda_dev) {
  int idx = (cuda_dev >= 0 && (size_t)cuda_dev < VCOMM_MAX_DEVS) ? cuda_dev : 0;
  return g_staging_pools[idx];
}

// Persistent worker pool for Opt 4 (avoids per-cycle std::thread spawn + CUDA TLS init)
struct PersistentWorkerPool {
  static constexpr int kMaxWorkers = 8;
  std::mutex mtx;
  std::condition_variable cv_work;
  std::condition_variable cv_done;
  std::vector<std::thread> threads;
  bool started = false;
  bool stop = false;
  uint64_t gen = 0;
  int pending = 0;
  int active_workers = 0;
  int task_cuda_dev = 0;
  std::function<void(int worker_id, int n_workers)> fn;

  void ensureStartedLocked() {
    if (started) return;
    started = true;
    threads.reserve(kMaxWorkers);
    for (int w = 0; w < kMaxWorkers; w++) {
      threads.emplace_back([this, w]() {
        uint64_t local_gen = 0;
        int bound_dev = -1;
        while (true) {
          std::function<void(int, int)> local_fn;
          int nw = 0;
          int dev = 0;
          {
            std::unique_lock<std::mutex> lk(mtx);
            cv_work.wait(lk, [&]() { return stop || gen != local_gen; });
            if (stop) return;
            local_gen = gen;
            if (w >= active_workers) continue;
            local_fn = fn;
            nw = active_workers;
            dev = task_cuda_dev;
          }
          if (bound_dev != dev) {
            cudaSetDevice(dev);
            bound_dev = dev;
          }
          local_fn(w, nw);
          {
            std::lock_guard<std::mutex> lk(mtx);
            if (--pending == 0) cv_done.notify_one();
          }
        }
      });
    }
  }

  void run(int cuda_dev, int n_workers, std::function<void(int, int)> task) {
    if (n_workers <= 1) {
      task(0, 1);
      return;
    }
    if (n_workers > kMaxWorkers) n_workers = kMaxWorkers;
    std::unique_lock<std::mutex> lk(mtx);
    ensureStartedLocked();
    fn = std::move(task);
    task_cuda_dev = cuda_dev;
    active_workers = n_workers;
    pending = n_workers;
    gen++;
    cv_work.notify_all();
    cv_done.wait(lk, [&]() { return pending == 0; });
    fn = nullptr;
  }

  ~PersistentWorkerPool() {
    {
      std::lock_guard<std::mutex> lk(mtx);
      stop = true;
    }
    cv_work.notify_all();
    for (auto& t : threads) {
      if (t.joinable()) t.join();
    }
  }
};

static PersistentWorkerPool g_worker_pool;

// =========================================================================
// ConnectX-6/7/8 Per-PD Loopback UMR Engine (Indirect MKey + Local_Inv Fence)
// =========================================================================
struct NicPdUmrCtx {
  std::mutex mtx;
  struct ibv_pd* pd = nullptr;
  struct ibv_cq* umr_cq = nullptr;
  struct ibv_qp* umr_qp = nullptr;
  int port_num = 1;
  int gid_index = 3;
  bool umr_supported = false;
  bool initialized = false;
};

static std::mutex g_nic_pd_mtx;
static std::unordered_map<struct ibv_pd*, std::unique_ptr<NicPdUmrCtx>> g_nic_pd_map;

static NicPdUmrCtx* getOrInitNicPdCtx(struct ibv_pd* pd, bool require_umr) {
  std::lock_guard<std::mutex> lk(g_nic_pd_mtx);
  auto& up = g_nic_pd_map[pd];
  if (!up) {
    up = std::make_unique<NicPdUmrCtx>();
    up->pd = pd;
    up->port_num = readEnvInt("VCOMM_IB_PORT", 1);
    up->gid_index = readEnvInt("NCCL_IB_GID_INDEX", 3);
  }
  NicPdUmrCtx* ctx = up.get();
  if (ctx->initialized || !require_umr) return ctx;

  // Attempt to set up ConnectX mlx5dv loopback UMR QP on this PD
  ctx->initialized = true;
  if (!pd || !pd->context || !mlx5dv_is_supported(pd->context->device)) {
    ctx->umr_supported = false;
    return ctx;
  }

  struct ibv_port_attr pattr = {};
  union ibv_gid gid = {};
  if (ibv_query_port(pd->context, ctx->port_num, &pattr) != 0 ||
      ibv_query_gid(pd->context, ctx->port_num, ctx->gid_index, &gid) != 0) {
    ctx->umr_supported = false;
    return ctx;
  }

  ctx->umr_cq = ibv_create_cq(pd->context, 128, nullptr, nullptr, 0);
  if (!ctx->umr_cq) return ctx;

  struct ibv_qp_init_attr_ex qa = {};
  qa.send_cq = ctx->umr_cq;
  qa.recv_cq = ctx->umr_cq;
  qa.cap.max_send_wr = 128;
  qa.cap.max_recv_wr = 16;
  qa.cap.max_send_sge = 16;
  qa.cap.max_recv_sge = 1;
  qa.cap.max_inline_data = 512;
  qa.qp_type = IBV_QPT_RC;
  qa.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
  qa.pd = pd;
  qa.send_ops_flags = IBV_QP_EX_WITH_SEND | IBV_QP_EX_WITH_LOCAL_INV;

  struct mlx5dv_qp_init_attr mqa = {};
  mqa.comp_mask = MLX5DV_QP_INIT_ATTR_MASK_SEND_OPS_FLAGS;
  mqa.send_ops_flags = MLX5DV_QP_EX_WITH_MKEY_CONFIGURE;

  ctx->umr_qp = mlx5dv_create_qp(pd->context, &qa, &mqa);
  if (!ctx->umr_qp) {
    ibv_destroy_cq(ctx->umr_cq);
    ctx->umr_cq = nullptr;
    return ctx;
  }

  // Loopback connect umr_qp to itself: INIT -> RTR -> RTS
  struct ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_INIT;
  attr.pkey_index = 0;
  attr.port_num = ctx->port_num;
  attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  if (ibv_modify_qp(ctx->umr_qp, &attr,
                    IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
    goto fail_qp;
  }

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTR;
  attr.path_mtu = pattr.active_mtu;
  attr.dest_qp_num = ctx->umr_qp->qp_num;
  attr.rq_psn = 0;
  attr.max_dest_rd_atomic = 8;
  attr.min_rnr_timer = 12;
  attr.ah_attr.is_global = 1;
  memcpy(&attr.ah_attr.grh.dgid, &gid, 16);
  attr.ah_attr.grh.sgid_index = ctx->gid_index;
  attr.ah_attr.grh.hop_limit = 64;
  attr.ah_attr.dlid = pattr.lid;
  attr.ah_attr.port_num = ctx->port_num;
  if (ibv_modify_qp(ctx->umr_qp, &attr,
                    IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
    goto fail_qp;
  }

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTS;
  attr.timeout = 14;
  attr.retry_cnt = 6;
  attr.rnr_retry = 6;
  attr.sq_psn = 0;
  attr.max_rd_atomic = 8;
  if (ibv_modify_qp(ctx->umr_qp, &attr,
                    IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                        IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
    goto fail_qp;
  }

  ctx->umr_supported = true;
  return ctx;

fail_qp:
  ibv_destroy_qp(ctx->umr_qp);
  ibv_destroy_cq(ctx->umr_cq);
  ctx->umr_qp = nullptr;
  ctx->umr_cq = nullptr;
  ctx->umr_supported = false;
  return ctx;
}

static vcommResult_t pollUmrCqOne(NicPdUmrCtx* nic) {
  struct ibv_wc wc = {};
  while (true) {
    int n = ibv_poll_cq(nic->umr_cq, 1, &wc);
    if (n < 0) return VCOMM_ERR_RDMA;
    if (n > 0) return (wc.status == IBV_WC_SUCCESS) ? VCOMM_SUCCESS : VCOMM_ERR_RDMA;
  }
}

static vcommResult_t umrBindRegion(NicPdUmrCtx* nic, struct mlx5dv_mkey* imkey, CUdeviceptr va, size_t bytes,
                                   struct ibv_mr* leaf_mr, int access_flags) {
  const size_t max_chunk = 1ULL << 30; // 1 GiB per SGE (< uint32_t limit)
  std::vector<ibv_sge> sges;
  for (size_t off = 0; off < bytes; off += max_chunk) {
    ibv_sge s = {};
    s.addr = (uint64_t)va + off;
    s.length = (uint32_t)std::min(max_chunk, bytes - off);
    s.lkey = leaf_mr->lkey;
    sges.push_back(s);
  }
  std::lock_guard<std::mutex> lk(nic->mtx);
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(nic->umr_qp);
  struct mlx5dv_qp_ex* mqpx = mlx5dv_qp_ex_from_ibv_qp_ex(qpx);
  ibv_wr_start(qpx);
  qpx->wr_id = 1;
  qpx->wr_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
  struct mlx5dv_mkey_conf_attr conf = {};
  mlx5dv_wr_mkey_configure(mqpx, imkey, 2, &conf);
  mlx5dv_wr_set_mkey_access_flags(mqpx, access_flags);
  mlx5dv_wr_set_mkey_layout_list(mqpx, (uint16_t)sges.size(), sges.data());
  if (ibv_wr_complete(qpx) != 0) return VCOMM_ERR_RDMA;
  return pollUmrCqOne(nic);
}

static vcommResult_t umrFenceInvalidate(NicPdUmrCtx* nic, struct mlx5dv_mkey* imkey) {
  std::lock_guard<std::mutex> lk(nic->mtx);
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(nic->umr_qp);
  ibv_wr_start(qpx);
  qpx->wr_id = 2;
  qpx->wr_flags = IBV_SEND_SIGNALED;
  ibv_wr_local_inv(qpx, imkey->rkey);
  if (ibv_wr_complete(qpx) != 0) return VCOMM_ERR_RDMA;
  return pollUmrCqOne(nic);
}

static struct ibv_mr* regGpuDmabufMr(struct ibv_pd* pd, CUdeviceptr va, size_t bytes, int access_flags) {
  constexpr uint64_t kGpuPage = 65536ULL;
  uint64_t a = (uint64_t)va & ~(kGpuPage - 1ULL);
  uint64_t e = alignUp((uint64_t)va + bytes, kGpuPage);
  size_t aligned_bytes = (size_t)(e - a);
  int fd = -1;
  CUresult cr = cuMemGetHandleForAddressRange(&fd, (CUdeviceptr)a, aligned_bytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
  if (cr != CUDA_SUCCESS || fd < 0) {
    return ibv_reg_mr(pd, (void*)a, aligned_bytes, access_flags);
  }
  struct ibv_mr* mr = ibv_reg_dmabuf_mr(pd, 0, aligned_bytes, a, fd, access_flags);
  close(fd);
  return mr;
}

// =========================================================================
// Internal Pool Data Structures
// =========================================================================
struct AllocEntry {
  void* ptr = nullptr;
  size_t aligned_size = 0;
  size_t payload_size = 0;
  uint32_t flags = 0;
  CUmemGenericAllocationHandle handle = 0;
  bool from_va_slab = false;
  bool covered_by_superslab = false;
  bool ipc_exported = false;
  bool active = true;

  // CPU backup during suspend (either inside Host Arena or standalone cudaHostAlloc when Opt 1 OFF)
  void* cpu_backup = nullptr;
  bool backup_from_arena = false;
};

struct PhysicalSuperSlab {
  CUdeviceptr va_base = 0;
  size_t bytes = 0;
  CUmemGenericAllocationHandle handle = 0;
};

struct UmbrellaBackingMr {
  struct ibv_pd* pd = nullptr;
  CUdeviceptr va_base = 0;
  size_t bytes = 0;
  int access_flags = 0;
  struct ibv_mr* leaf_mr = nullptr; // Real kernel dmabuf MR (nullptr while suspended)
};

struct RegisteredMrSlot {
  vcommStableMr_t handle = {};      // Returned to upper layer as `struct ibv_mr*`
  struct ibv_pd* pd = nullptr;
  void* ptr = nullptr;
  size_t size = 0;
  int access_flags = 0;
  vcommMrMode_t mode = VCOMM_MR_MODE_UMBRELLA_VALID;

  // Backing resources (owned or shared via Umbrella)
  struct ibv_mr* dedicated_leaf_mr = nullptr; // Used when Opt 3 OFF or standalone entry
  struct mlx5dv_mkey* imkey = nullptr;        // Persistent ConnectX Indirect MKey when INVARIANT_MKEY
  NicPdUmrCtx* nic_ctx = nullptr;
  int ref_count = 1;
};

struct CtrlOwnedMeta {
  size_t aligned_bytes = 0;
  size_t payload_bytes = 0;
};

} // namespace

struct vcommPool {
  std::mutex mtx;
  vcommPoolConfig_t cfg = {};
  CUdevice cu_dev = 0;
  size_t granularity = 2ULL * 1024 * 1024;
  int gdr_vmm_supported = 0;

  // Contiguous virtual address reservation (0 HBM when unmapped)
  CUdeviceptr va_slab_base = 0;
  size_t va_slab_cap = 0;
  size_t va_slab_offset = 0;

  // Tracked dynamic sub-allocations & coalesced physical SuperSlabs
  std::vector<std::unique_ptr<AllocEntry>> allocs;
  std::vector<PhysicalSuperSlab> superslabs;

  // Tracked Opt 1b compacted small control-plane allocations owned by this pool
  std::unordered_map<void*, CtrlOwnedMeta> ctrl_allocs;
  size_t ctrl_compacted_aligned_bytes = 0;
  size_t ctrl_compacted_payload_bytes = 0;

  // Registered RDMA MRs & SuperSlab Umbrella leaf MRs
  std::vector<std::unique_ptr<RegisteredMrSlot>> mr_slots;
  std::vector<UmbrellaBackingMr> umbrella_mrs;

  int active_arena_slot = -1;
  bool is_suspended = false;
  vcommPoolStats_t stats = {};
};

// =========================================================================
// Global Pool Registry (Enables O(1) Auto-Lookup for Thin Library Adapters)
// =========================================================================
namespace {

static std::mutex g_registry_mtx;
static std::vector<vcommPool*> g_all_pools;

static void registerPoolGlobal(vcommPool* p) {
  std::lock_guard<std::mutex> lk(g_registry_mtx);
  g_all_pools.push_back(p);
}

static void unregisterPoolGlobal(vcommPool* p) {
  std::lock_guard<std::mutex> lk(g_registry_mtx);
  g_all_pools.erase(std::remove(g_all_pools.begin(), g_all_pools.end(), p), g_all_pools.end());
}

static vcommPool* findPoolContainingPtr(const void* ptr, size_t size) {
  uintptr_t a = (uintptr_t)ptr;
  uintptr_t e = a + size;
  std::lock_guard<std::mutex> lk(g_registry_mtx);
  for (vcommPool* p : g_all_pools) {
    if (p->va_slab_base != 0) {
      uintptr_t sb = (uintptr_t)p->va_slab_base;
      if (a >= sb && e <= sb + p->va_slab_cap) return p;
    }
    std::lock_guard<std::mutex> plk(p->mtx);
    for (const auto& ent : p->allocs) {
      uintptr_t eb = (uintptr_t)ent->ptr;
      if (a >= eb && e <= eb + ent->aligned_size) return p;
    }
    if (!p->ctrl_allocs.empty()) {
      auto cit = p->ctrl_allocs.find((void*)ptr);
      if (cit != p->ctrl_allocs.end() && size <= cit->second.aligned_bytes) return p;
      if (size > 1) {
        for (const auto& kv : p->ctrl_allocs) {
          uintptr_t cb = (uintptr_t)kv.first;
          if (a >= cb && e <= cb + kv.second.aligned_bytes) return p;
        }
      }
    }
  }
  return nullptr;
}

static bool querySuperSlabLocked(vcommPool* p, const void* ptr, size_t size, CUdeviceptr* out_base, size_t* out_bytes) {
  uintptr_t a = (uintptr_t)ptr;
  uintptr_t e = a + size;
  for (const auto& s : p->superslabs) {
    uintptr_t sb = (uintptr_t)s.va_base;
    if (a >= sb && e <= sb + s.bytes) {
      *out_base = s.va_base;
      *out_bytes = s.bytes;
      return true;
    }
  }
  return false;
}

static struct ibv_mr* getOrRegUmbrellaLeafLocked(vcommPool* p, struct ibv_pd* pd, CUdeviceptr slab_base,
                                                 size_t slab_bytes, int access_flags) {
  int full_flags = access_flags | IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ |
                   IBV_ACCESS_REMOTE_ATOMIC;
  for (auto& u : p->umbrella_mrs) {
    if (u.pd == pd && u.va_base == slab_base && u.bytes == slab_bytes && u.access_flags == full_flags &&
        u.leaf_mr != nullptr) {
      return u.leaf_mr;
    }
  }
  struct ibv_mr* mr = regGpuDmabufMr(pd, slab_base, slab_bytes, full_flags);
  if (!mr) return nullptr;
  p->umbrella_mrs.push_back({pd, slab_base, slab_bytes, full_flags, mr});
  return mr;
}

static vcommResult_t suspendPoolMrLayerLocked(vcommPool* p) {
  // 1. Hardware safety fence on all Indirect MKeys FIRST (~1.48 us each)
  for (auto& slot : p->mr_slots) {
    if (slot->mode == VCOMM_MR_MODE_INVARIANT_MKEY && slot->imkey && slot->nic_ctx && slot->nic_ctx->umr_supported) {
      vcommResult_t rc = umrFenceInvalidate(slot->nic_ctx, slot->imkey);
      if (rc != VCOMM_SUCCESS) return rc;
    }
  }
  // 2. Deregister all dedicated & umbrella backing leaf MRs -> drops kernel ib_umem_dmabuf refs to 0!
  for (auto& slot : p->mr_slots) {
    if (slot->dedicated_leaf_mr) {
      ibv_dereg_mr(slot->dedicated_leaf_mr);
      slot->dedicated_leaf_mr = nullptr;
    }
    if (!slot->handle.is_invariant_mkey) {
      slot->handle.pub.lkey = 0;
      slot->handle.pub.rkey = 0;
    }
  }
  for (auto& u : p->umbrella_mrs) {
    if (u.leaf_mr) {
      ibv_dereg_mr(u.leaf_mr);
      u.leaf_mr = nullptr;
    }
  }
  p->umbrella_mrs.clear();
  return VCOMM_SUCCESS;
}

static vcommResult_t resumePoolMrLayerLocked(vcommPool* p) {
  const bool use_umbrella = (p->cfg.enable_opt_umbrella_mr != 0);
  for (auto& slot : p->mr_slots) {
    CUdeviceptr slab_base = 0;
    size_t slab_bytes = 0;
    bool in_slab = use_umbrella && querySuperSlabLocked(p, slot->ptr, slot->size, &slab_base, &slab_bytes);

    struct ibv_mr* backing = nullptr;
    if (in_slab) {
      backing = getOrRegUmbrellaLeafLocked(p, slot->pd, slab_base, slab_bytes, slot->access_flags);
      if (!backing) return VCOMM_ERR_RDMA;
    } else {
      backing = regGpuDmabufMr(slot->pd, (CUdeviceptr)slot->ptr, slot->size, slot->access_flags);
      if (!backing) return VCOMM_ERR_RDMA;
      slot->dedicated_leaf_mr = backing;
    }

    if (slot->mode == VCOMM_MR_MODE_INVARIANT_MKEY && slot->imkey && slot->nic_ctx && slot->nic_ctx->umr_supported) {
      // Purely local 2.83 us UMR KLM rebind: pub.rkey & pub.lkey remain BITWISE INVARIANT!
      vcommResult_t rc =
          umrBindRegion(slot->nic_ctx, slot->imkey, (CUdeviceptr)slot->ptr, slot->size, backing, slot->access_flags);
      if (rc != VCOMM_SUCCESS) return rc;
      slot->handle.pub.lkey = slot->imkey->lkey;
      slot->handle.pub.rkey = slot->imkey->rkey;
    } else {
      // Atomic in-place refresh of stable struct ibv_mr*: transparent to NCCL net_ib/p2p.cc!
      slot->handle.pub.lkey = backing->lkey;
      slot->handle.pub.rkey = backing->rkey;
      slot->handle.pub.handle = backing->handle;
    }
  }
  return VCOMM_SUCCESS;
}

static void unmapSinglePoolVmm(vcommPool* p) {
  cudaSetDevice(p->cfg.cuda_dev);
  std::lock_guard<std::mutex> lk(p->mtx);

  // Fast O(1) SuperSlab teardown
  for (auto& s : p->superslabs) {
    if (s.bytes > 0) cuMemUnmap(s.va_base, s.bytes);
    if (s.handle != 0) cuMemRelease(s.handle);
  }
  p->superslabs.clear();

  // Any remaining standalone allocations (e.g., Cold Iter 0 before coalescing, or Opt 2 OFF, or IPC-exported)
  for (auto& ent : p->allocs) {
    if (!ent->active) continue;
    if (!ent->covered_by_superslab && ent->handle != 0) {
      cuMemUnmap((CUdeviceptr)ent->ptr, ent->aligned_size);
      cuMemRelease(ent->handle);
    }
    ent->handle = 0;
    ent->covered_by_superslab = false;
    ent->active = false;
  }
  p->is_suspended = true;
}

static vcommResult_t mapSinglePoolVmm(vcommPool* p) {
  if (cudaSetDevice(p->cfg.cuda_dev) != cudaSuccess) return VCOMM_ERR_CUDA;
  std::lock_guard<std::mutex> lk(p->mtx);
  p->superslabs.clear();

  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = p->cu_dev;
  if (p->gdr_vmm_supported) prop.allocFlags.gpuDirectRDMACapable = 1;

  CUmemAccessDesc acc = {};
  acc.location = prop.location;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

  // Opt 2: Coalesce contiguous VA slab runs into O(1) physical SuperSlabs
  if (p->cfg.enable_opt_superslab_vmm) {
    std::vector<AllocEntry*> cands;
    for (auto& ent : p->allocs) {
      if (!ent->active && ent->from_va_slab && !ent->ipc_exported) {
        cands.push_back(ent.get());
      }
    }
    std::sort(cands.begin(), cands.end(),
              [](const AllocEntry* a, const AllocEntry* b) { return (uintptr_t)a->ptr < (uintptr_t)b->ptr; });

    size_t i = 0;
    while (i < cands.size()) {
      uintptr_t run_start = (uintptr_t)cands[i]->ptr;
      size_t run_bytes = cands[i]->aligned_size;
      size_t j = i + 1;
      while (j < cands.size() && (uintptr_t)cands[j]->ptr == run_start + run_bytes &&
             run_bytes + cands[j]->aligned_size <= p->cfg.max_superslab_bytes) {
        run_bytes += cands[j]->aligned_size;
        j++;
      }

      CUmemGenericAllocationHandle h = 0;
      if (cuMemCreate(&h, run_bytes, &prop, 0) != CUDA_SUCCESS) return VCOMM_ERR_CUDA;
      if (cuMemMap((CUdeviceptr)run_start, run_bytes, 0, h, 0) != CUDA_SUCCESS ||
          cuMemSetAccess((CUdeviceptr)run_start, run_bytes, &acc, 1) != CUDA_SUCCESS) {
        cuMemUnmap((CUdeviceptr)run_start, run_bytes);
        cuMemRelease(h);
        return VCOMM_ERR_CUDA;
      }
      p->superslabs.push_back({(CUdeviceptr)run_start, run_bytes, h});
      for (size_t u = i; u < j; u++) {
        cands[u]->handle = 0;
        cands[u]->covered_by_superslab = true;
        cands[u]->active = true;
      }
      i = j;
    }
  }

  // Remaining standalone allocations (Opt 2 OFF, or IPC-exported, or non-slab)
  for (auto& ent : p->allocs) {
    if (ent->active) continue;
    CUmemGenericAllocationHandle h = 0;
    if (cuMemCreate(&h, ent->aligned_size, &prop, 0) != CUDA_SUCCESS) return VCOMM_ERR_CUDA;
    if (cuMemMap((CUdeviceptr)ent->ptr, ent->aligned_size, 0, h, 0) != CUDA_SUCCESS ||
        cuMemSetAccess((CUdeviceptr)ent->ptr, ent->aligned_size, &acc, 1) != CUDA_SUCCESS) {
      cuMemUnmap((CUdeviceptr)ent->ptr, ent->aligned_size);
      cuMemRelease(h);
      return VCOMM_ERR_CUDA;
    }
    ent->handle = h;
    ent->covered_by_superslab = false;
    ent->active = true;
  }

  return VCOMM_SUCCESS;
}

} // namespace

// =========================================================================
// Public C API Implementation
// =========================================================================
extern "C" {

void vcommPoolDefaultConfig(vcommPoolConfig_t* cfg, int cuda_dev) {
  if (!cfg) return;
  memset(cfg, 0, sizeof(*cfg));
  cfg->cuda_dev = cuda_dev;
  cfg->va_slab_cap_bytes = VCOMM_DEFAULT_VA_SLAB_CAP;
  cfg->max_superslab_bytes = VCOMM_DEFAULT_MAX_SUPERSLAB;
  cfg->fixed_va_hint = 0;
  cfg->fixed_va_exact = 0;

  cfg->enable_offload = readEnvInt("VCOMM_POOL_ENABLE_OFFLOAD", 1);
  cfg->enable_opt_payload_arena = readEnvInt("VCOMM_POOL_OPT_ARENA", 1);
  cfg->enable_opt_superslab_vmm = readEnvInt("VCOMM_POOL_OPT_SUPERSLAB", 1);
  cfg->enable_opt_umbrella_mr = readEnvInt("VCOMM_POOL_OPT_UMBRELLA", 1);
  cfg->enable_opt_parallel_batch = readEnvInt("VCOMM_POOL_OPT_BATCH", 1);
  // Opt 1b defaults to ON (or follows OPT_ARENA when legacy 4-flag Base sets OPT_ARENA=0),
  // and can always be toggled independently via VCOMM_POOL_OPT_CTRL_COMPACT=0|1.
  cfg->enable_opt_ctrl_compaction = readEnvInt("VCOMM_POOL_OPT_CTRL_COMPACT", cfg->enable_opt_payload_arena);
}

vcommResult_t vcommPoolConfigureNicPd(struct ibv_pd* pd, int port_num, int gid_index) {
  if (!pd) return VCOMM_ERR_INVALID;
  std::lock_guard<std::mutex> lk(g_nic_pd_mtx);
  auto& up = g_nic_pd_map[pd];
  if (!up) up = std::make_unique<NicPdUmrCtx>();
  up->pd = pd;
  up->port_num = port_num;
  up->gid_index = gid_index;
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolCreate(const vcommPoolConfig_t* cfg, vcommPool_t* out_pool) {
  if (!cfg || !out_pool) return VCOMM_ERR_INVALID;
  auto* p = new vcommPool();
  p->cfg = *cfg;
  if (p->cfg.va_slab_cap_bytes == 0) p->cfg.va_slab_cap_bytes = VCOMM_DEFAULT_VA_SLAB_CAP;
  if (p->cfg.max_superslab_bytes == 0) p->cfg.max_superslab_bytes = VCOMM_DEFAULT_MAX_SUPERSLAB;

  if (cudaSetDevice(p->cfg.cuda_dev) != cudaSuccess || cudaFree(0) != cudaSuccess) {
    delete p;
    return VCOMM_ERR_CUDA;
  }
  if (cuDeviceGet(&p->cu_dev, p->cfg.cuda_dev) != CUDA_SUCCESS) {
    delete p;
    return VCOMM_ERR_CUDA;
  }
  cuDeviceGetAttribute(&p->gdr_vmm_supported, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, p->cu_dev);

  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = p->cu_dev;
  if (p->gdr_vmm_supported) prop.allocFlags.gpuDirectRDMACapable = 1;
  cuMemGetAllocationGranularity(&p->granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
  if (p->granularity == 0) p->granularity = 2ULL * 1024 * 1024;

  // Reserve contiguous VA slab up front (0 physical HBM cost!) if SuperSlab or fixed symmetric hint requested
  if (p->cfg.enable_opt_superslab_vmm || p->cfg.fixed_va_hint != 0) {
    size_t cap = alignUp(p->cfg.va_slab_cap_bytes, p->granularity);
    size_t align = std::max<size_t>(p->granularity, 2ULL * 1024 * 1024);
    CUdeviceptr base = 0;
    CUresult rc = cuMemAddressReserve(&base, cap, align, p->cfg.fixed_va_hint, 0);
    if (rc == CUDA_SUCCESS && base != 0 && (!p->cfg.fixed_va_exact || base == p->cfg.fixed_va_hint)) {
      p->va_slab_base = base;
      p->va_slab_cap = cap;
      p->va_slab_offset = 0;
    } else if (p->cfg.fixed_va_exact) {
      if (rc == CUDA_SUCCESS && base != 0) cuMemAddressFree(base, cap);
      delete p;
      return VCOMM_ERR_CUDA;
    }
  }

  registerPoolGlobal(p);
  *out_pool = p;
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolDestroy(vcommPool_t pool) {
  if (!pool) return VCOMM_ERR_INVALID;
  unregisterPoolGlobal(pool);
  cudaSetDevice(pool->cfg.cuda_dev);

  {
    std::lock_guard<std::mutex> lk(pool->mtx);
    for (auto& slot : pool->mr_slots) {
      if (slot->imkey) {
        if (slot->nic_ctx && slot->nic_ctx->umr_supported && !pool->is_suspended) {
          umrFenceInvalidate(slot->nic_ctx, slot->imkey);
        }
        mlx5dv_destroy_mkey(slot->imkey);
        slot->imkey = nullptr;
      }
      if (slot->dedicated_leaf_mr) {
        ibv_dereg_mr(slot->dedicated_leaf_mr);
        slot->dedicated_leaf_mr = nullptr;
      }
    }
    pool->mr_slots.clear();
    for (auto& u : pool->umbrella_mrs) {
      if (u.leaf_mr) ibv_dereg_mr(u.leaf_mr);
    }
    pool->umbrella_mrs.clear();

    if (pool->active_arena_slot >= 0) {
      getStagingPool(pool->cfg.cuda_dev).releaseSlot(pool->active_arena_slot);
      pool->active_arena_slot = -1;
    }
    for (auto& s : pool->superslabs) {
      if (s.bytes > 0) cuMemUnmap(s.va_base, s.bytes);
      if (s.handle != 0) cuMemRelease(s.handle);
    }
    pool->superslabs.clear();

    for (auto& ent : pool->allocs) {
      if (ent->cpu_backup && !ent->backup_from_arena) cudaFreeHost(ent->cpu_backup);
      if (ent->active && !ent->covered_by_superslab && ent->handle != 0) {
        cuMemUnmap((CUdeviceptr)ent->ptr, ent->aligned_size);
        cuMemRelease(ent->handle);
      }
      if (!ent->from_va_slab && ent->ptr) {
        cuMemAddressFree((CUdeviceptr)ent->ptr, ent->aligned_size);
      }
    }
    pool->allocs.clear();

    if (!pool->ctrl_allocs.empty()) {
      std::vector<void*> c_ptrs;
      c_ptrs.reserve(pool->ctrl_allocs.size());
      for (const auto& kv : pool->ctrl_allocs) c_ptrs.push_back(kv.first);
      pool->ctrl_allocs.clear();
      pool->ctrl_compacted_aligned_bytes = 0;
      pool->ctrl_compacted_payload_bytes = 0;
      getCtrlPool(pool->cfg.cuda_dev).freeMany(c_ptrs);
    }

    if (pool->va_slab_base != 0) {
      cuMemAddressFree(pool->va_slab_base, pool->va_slab_cap);
      pool->va_slab_base = 0;
    }
  }
  delete pool;
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolAlloc(vcommPool_t pool, size_t requested_bytes, uint32_t alloc_flags,
                             void** out_ptr, size_t* out_aligned_bytes,
                             CUmemGenericAllocationHandle* out_handle) {
  if (!pool || requested_bytes == 0 || !out_ptr) return VCOMM_ERR_INVALID;
  if (cudaSetDevice(pool->cfg.cuda_dev) != cudaSuccess) return VCOMM_ERR_CUDA;

  std::lock_guard<std::mutex> lk(pool->mtx);
  if (pool->is_suspended) return VCOMM_ERR_STATE;

  // Opt 1b: Compact small local non-shareable STATEFUL control-plane structs (<= 256 KB)
  // into a per-device shared 2 MiB persistent GPU slab (eliminates 2 MiB VMM padding bloat
  // during active training AND achieves true 0-byte PCIe copy / 0 KB Host Arena during sleep).
  // Larger (> 256 KB), symmetric, IPC-exportable, or handle-returning STATEFUL allocations
  // fall through seamlessly to VMM + Opt 1a Payload-Trimmed Host Arena!
  const bool eligible_ctrl_compact =
      (pool->cfg.enable_opt_ctrl_compaction != 0) &&
      ((alloc_flags & VCOMM_ALLOC_STATEFUL) != 0) &&
      ((alloc_flags & (VCOMM_ALLOC_SCRATCH | VCOMM_ALLOC_SYMMETRIC | VCOMM_ALLOC_IPC_EXPORTABLE)) == 0) &&
      (out_handle == nullptr) &&
      (requested_bytes <= VCOMM_CTRL_COMPACT_MAX_OBJ);
  if (eligible_ctrl_compact) {
    void* cptr = nullptr;
    size_t caligned = 0;
    vcommResult_t crc = getCtrlPool(pool->cfg.cuda_dev)
                            .alloc(pool->cu_dev, pool->gdr_vmm_supported, pool->granularity, requested_bytes, &cptr,
                                   &caligned);
    if (crc == VCOMM_SUCCESS && cptr != nullptr) {
      pool->ctrl_allocs[cptr] = {caligned, requested_bytes};
      pool->ctrl_compacted_aligned_bytes += caligned;
      pool->ctrl_compacted_payload_bytes += requested_bytes;
      *out_ptr = cptr;
      if (out_aligned_bytes) *out_aligned_bytes = caligned;
      return VCOMM_SUCCESS;
    }
  }

  size_t aligned = alignUp(requested_bytes, pool->granularity);
  size_t live_payload = alignUp(requested_bytes, 16);
  if (live_payload > aligned) live_payload = aligned;

  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = pool->cu_dev;
  if (pool->gdr_vmm_supported) prop.allocFlags.gpuDirectRDMACapable = 1;

  CUmemAccessDesc acc = {};
  acc.location = prop.location;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

  CUmemGenericAllocationHandle h = 0;
  if (cuMemCreate(&h, aligned, &prop, 0) != CUDA_SUCCESS) return VCOMM_ERR_CUDA;

  CUdeviceptr va = 0;
  bool from_slab = false;
  if (pool->va_slab_base != 0) {
    size_t off = alignUp(pool->va_slab_offset, pool->granularity);
    if (off + aligned <= pool->va_slab_cap) {
      va = pool->va_slab_base + off;
      pool->va_slab_offset = off + aligned;
      from_slab = true;
    }
  }
  if (!from_slab) {
    if (cuMemAddressReserve(&va, aligned, pool->granularity, 0, 0) != CUDA_SUCCESS) {
      cuMemRelease(h);
      return VCOMM_ERR_CUDA;
    }
  }

  if (cuMemMap(va, aligned, 0, h, 0) != CUDA_SUCCESS ||
      cuMemSetAccess(va, aligned, &acc, 1) != CUDA_SUCCESS) {
    cuMemUnmap(va, aligned);
    cuMemRelease(h);
    if (!from_slab) cuMemAddressFree(va, aligned);
    return VCOMM_ERR_CUDA;
  }

  auto ent = std::make_unique<AllocEntry>();
  ent->ptr = (void*)va;
  ent->aligned_size = aligned;
  ent->payload_size = live_payload;
  ent->flags = alloc_flags;
  ent->handle = h;
  ent->from_va_slab = from_slab;
  ent->ipc_exported = ((alloc_flags & VCOMM_ALLOC_IPC_EXPORTABLE) != 0);
  ent->active = true;
  pool->allocs.push_back(std::move(ent));

  *out_ptr = (void*)va;
  if (out_aligned_bytes) *out_aligned_bytes = aligned;
  if (out_handle) *out_handle = h;
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolFree(vcommPool_t pool, void* ptr) {
  if (!pool || !ptr) return VCOMM_ERR_INVALID;
  std::lock_guard<std::mutex> lk(pool->mtx);
  auto cit = pool->ctrl_allocs.find(ptr);
  if (cit != pool->ctrl_allocs.end()) {
    pool->ctrl_compacted_aligned_bytes -= cit->second.aligned_bytes;
    pool->ctrl_compacted_payload_bytes -= cit->second.payload_bytes;
    pool->ctrl_allocs.erase(cit);
    getCtrlPool(pool->cfg.cuda_dev).freePtr(ptr);
    return VCOMM_SUCCESS;
  }
  for (auto it = pool->allocs.begin(); it != pool->allocs.end(); ++it) {
    if ((*it)->ptr == ptr) {
      AllocEntry* ent = it->get();
      if (ent->cpu_backup && !ent->backup_from_arena) cudaFreeHost(ent->cpu_backup);
      if (ent->active && !ent->covered_by_superslab && ent->handle != 0) {
        cuMemUnmap((CUdeviceptr)ent->ptr, ent->aligned_size);
        cuMemRelease(ent->handle);
      }
      if (!ent->from_va_slab) {
        cuMemAddressFree((CUdeviceptr)ent->ptr, ent->aligned_size);
      }
      pool->allocs.erase(it);
      return VCOMM_SUCCESS;
    }
  }
  return VCOMM_NOT_MANAGED;
}

vcommResult_t vcommPoolTryFree(void* ptr) {
  if (!ptr) return VCOMM_ERR_INVALID;
  vcommPool* p = findPoolContainingPtr(ptr, 1);
  if (!p) return VCOMM_NOT_MANAGED;
  return vcommPoolFree(p, ptr);
}

vcommResult_t vcommPoolMarkIpcExported(vcommPool_t pool, void* ptr) {
  if (!pool || !ptr) return VCOMM_ERR_INVALID;
  std::lock_guard<std::mutex> lk(pool->mtx);
  for (auto& ent : pool->allocs) {
    if (ent->ptr == ptr) {
      ent->ipc_exported = true;
      return VCOMM_SUCCESS;
    }
  }
  return VCOMM_NOT_MANAGED;
}

vcommResult_t vcommPoolRegMr(vcommPool_t pool, struct ibv_pd* pd, void* ptr, size_t size,
                             int access_flags, vcommMrMode_t mr_mode, vcommStableMr_t** out_mr) {
  if (!pool || !pd || !ptr || size == 0 || !out_mr) return VCOMM_ERR_INVALID;
  std::lock_guard<std::mutex> lk(pool->mtx);
  if (pool->is_suspended) return VCOMM_ERR_STATE;

  // Resolve AUTO mode
  vcommMrMode_t mode = mr_mode;
  if (mode == VCOMM_MR_MODE_AUTO) {
    bool is_symm = false;
    for (const auto& ent : pool->allocs) {
      if ((uintptr_t)ptr >= (uintptr_t)ent->ptr &&
          (uintptr_t)ptr + size <= (uintptr_t)ent->ptr + ent->aligned_size) {
        if (ent->flags & VCOMM_ALLOC_SYMMETRIC) is_symm = true;
        break;
      }
    }
    mode = is_symm ? VCOMM_MR_MODE_INVARIANT_MKEY : VCOMM_MR_MODE_UMBRELLA_VALID;
  }

  // Deduplicate exact (pd, ptr, size, mode)
  for (auto& slot : pool->mr_slots) {
    if (slot->pd == pd && slot->ptr == ptr && slot->size == size && slot->mode == mode) {
      slot->ref_count++;
      *out_mr = &slot->handle;
      return VCOMM_SUCCESS;
    }
  }

  auto slot = std::make_unique<RegisteredMrSlot>();
  slot->pd = pd;
  slot->ptr = ptr;
  slot->size = size;
  slot->access_flags = access_flags;
  slot->mode = mode;

  // Register initial backing leaf dmabuf MR (reusing SuperSlab Umbrella MR if already coalesced!)
  CUdeviceptr slab_base = 0;
  size_t slab_bytes = 0;
  bool in_slab = pool->cfg.enable_opt_umbrella_mr && querySuperSlabLocked(pool, ptr, size, &slab_base, &slab_bytes);
  struct ibv_mr* backing = nullptr;
  if (in_slab) {
    backing = getOrRegUmbrellaLeafLocked(pool, pd, slab_base, slab_bytes, access_flags);
  } else {
    backing = regGpuDmabufMr(pd, (CUdeviceptr)ptr, size, access_flags);
    slot->dedicated_leaf_mr = backing;
  }
  if (!backing) return VCOMM_ERR_RDMA;

  slot->handle.pub.context = pd->context;
  slot->handle.pub.pd = pd;
  slot->handle.pub.addr = ptr;
  slot->handle.pub.length = size;
  slot->handle.pub.handle = backing->handle;
  slot->handle.owner_pool = pool;
  slot->handle.internal_slot = slot.get();

  if (mode == VCOMM_MR_MODE_INVARIANT_MKEY) {
    NicPdUmrCtx* nic = getOrInitNicPdCtx(pd, /*require_umr=*/true);
    if (!nic || !nic->umr_supported) {
      if (slot->dedicated_leaf_mr) ibv_dereg_mr(slot->dedicated_leaf_mr);
      return VCOMM_ERR_UNSUPPORTED;
    }
    struct mlx5dv_mkey_init_attr mk_attr = {};
    mk_attr.pd = pd;
    mk_attr.create_flags = MLX5DV_MKEY_INIT_ATTR_FLAGS_INDIRECT;
    mk_attr.max_entries = 64;
    struct mlx5dv_mkey* imkey = mlx5dv_create_mkey(&mk_attr);
    if (!imkey) {
      if (slot->dedicated_leaf_mr) ibv_dereg_mr(slot->dedicated_leaf_mr);
      return VCOMM_ERR_RDMA;
    }
    vcommResult_t rc = umrBindRegion(nic, imkey, (CUdeviceptr)ptr, size, backing, access_flags);
    if (rc != VCOMM_SUCCESS) {
      mlx5dv_destroy_mkey(imkey);
      if (slot->dedicated_leaf_mr) ibv_dereg_mr(slot->dedicated_leaf_mr);
      return rc;
    }
    slot->imkey = imkey;
    slot->nic_ctx = nic;
    slot->handle.pub.lkey = imkey->lkey;
    slot->handle.pub.rkey = imkey->rkey;
    slot->handle.remote_base_addr = 0ULL; // Zero-based Indirect MKey
    slot->handle.invariant_rkey = imkey->rkey;
    slot->handle.is_invariant_mkey = 1;
  } else {
    slot->handle.pub.lkey = backing->lkey;
    slot->handle.pub.rkey = backing->rkey;
    slot->handle.remote_base_addr = (uint64_t)ptr;
    slot->handle.invariant_rkey = 0;
    slot->handle.is_invariant_mkey = 0;
  }

  vcommStableMr_t* ret_ptr = &slot->handle;
  pool->mr_slots.push_back(std::move(slot));
  *out_mr = ret_ptr;
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolDeregMr(vcommStableMr_t* mr) {
  if (!mr || !mr->owner_pool) return VCOMM_ERR_INVALID;
  vcommPool* p = mr->owner_pool;
  std::lock_guard<std::mutex> lk(p->mtx);
  for (auto it = p->mr_slots.begin(); it != p->mr_slots.end(); ++it) {
    if (&(*it)->handle == mr) {
      if (--(*it)->ref_count > 0) return VCOMM_SUCCESS;
      if ((*it)->imkey) {
        if ((*it)->nic_ctx && (*it)->nic_ctx->umr_supported && !p->is_suspended) {
          umrFenceInvalidate((*it)->nic_ctx, (*it)->imkey);
        }
        mlx5dv_destroy_mkey((*it)->imkey);
      }
      if ((*it)->dedicated_leaf_mr) ibv_dereg_mr((*it)->dedicated_leaf_mr);
      p->mr_slots.erase(it);
      return VCOMM_SUCCESS;
    }
  }
  return VCOMM_NOT_MANAGED;
}

vcommResult_t vcommPoolTryRegMr(struct ibv_pd* pd, void* ptr, size_t size, int access_flags,
                                vcommMrMode_t mr_mode, struct ibv_mr** out_ibv_mr) {
  if (!pd || !ptr || size == 0 || !out_ibv_mr) return VCOMM_ERR_INVALID;
  vcommPool* p = findPoolContainingPtr(ptr, size);
  if (!p) return VCOMM_NOT_MANAGED;
  vcommStableMr_t* smr = nullptr;
  vcommResult_t rc = vcommPoolRegMr(p, pd, ptr, size, access_flags, mr_mode, &smr);
  if (rc == VCOMM_SUCCESS) *out_ibv_mr = &smr->pub;
  return rc;
}

vcommResult_t vcommPoolTryDeregMr(struct ibv_mr* ibv_mr) {
  if (!ibv_mr) return VCOMM_ERR_INVALID;
  std::lock_guard<std::mutex> lk(g_registry_mtx);
  for (vcommPool* p : g_all_pools) {
    std::lock_guard<std::mutex> plk(p->mtx);
    for (auto it = p->mr_slots.begin(); it != p->mr_slots.end(); ++it) {
      if (&(*it)->handle.pub == ibv_mr) {
        if (--(*it)->ref_count > 0) return VCOMM_SUCCESS;
        if ((*it)->imkey) {
          if ((*it)->nic_ctx && (*it)->nic_ctx->umr_supported && !p->is_suspended) {
            umrFenceInvalidate((*it)->nic_ctx, (*it)->imkey);
          }
          mlx5dv_destroy_mkey((*it)->imkey);
        }
        if ((*it)->dedicated_leaf_mr) ibv_dereg_mr((*it)->dedicated_leaf_mr);
        p->mr_slots.erase(it);
        return VCOMM_SUCCESS;
      }
    }
  }
  return VCOMM_NOT_MANAGED;
}

// =========================================================================
// Unified Pool-Level SuspendBatch & ResumeBatch (Cleanly Isolating Opt 1..4)
// =========================================================================
vcommResult_t vcommPoolSuspendBatch(vcommPool_t* pools, int n_pools) {
  if (n_pools <= 0 || !pools) return VCOMM_SUCCESS;
  int cuda_dev = pools[0]->cfg.cuda_dev;
  if (!pools[0]->cfg.enable_offload) return VCOMM_SUCCESS;

  auto t_all0 = Clock::now();
  if (cudaSetDevice(cuda_dev) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
    return VCOMM_ERR_CUDA;
  }

  const bool use_arena = (pools[0]->cfg.enable_opt_payload_arena != 0);
  const bool use_overlap = (pools[0]->cfg.enable_opt_umbrella_mr != 0);
  const bool use_parallel = (pools[0]->cfg.enable_opt_parallel_batch != 0) && (n_pools > 1);

  // When Opt 4 (Batch) + Opt 1a (Arena) + Opt 3 (Overlap) are active, enqueue async GPU Pack FIRST
  // so it runs on GPU concurrently with CPU NIC Local_Inv + leaf MR deregistration!
  // Note: When Opt 1b compacts all small STATEFUL objects, `has_dynamic_stateful` is false so
  // 0 bytes of host pinned memory are allocated and 0 bytes are copied over PCIe!
  auto t_pack0 = Clock::now();
  bool has_dynamic_stateful = false;
  for (int k = 0; k < n_pools && !has_dynamic_stateful; k++) {
    vcommPool* p = pools[k];
    std::lock_guard<std::mutex> lk(p->mtx);
    for (const auto& ent : p->allocs) {
      if (ent->active && (ent->flags & VCOMM_ALLOC_STATEFUL)) {
        has_dynamic_stateful = true;
        break;
      }
    }
  }

  bool pack_pending_sync = false;
  DeviceStagingPool& st = getStagingPool(cuda_dev);
  if (has_dynamic_stateful && use_arena && use_overlap && use_parallel) {
    std::vector<vcommPackSlice> host_slices;
    host_slices.reserve((size_t)n_pools * 64);
    {
      std::lock_guard<std::mutex> lk(st.mtx);
      vcommResult_t rc = st.ensureResourcesLocked(cuda_dev, 0);
      if (rc != VCOMM_SUCCESS) return rc;
    }
    for (int k = 0; k < n_pools; k++) {
      vcommPool* p = pools[k];
      std::lock_guard<std::mutex> lk(p->mtx);
      if (p->is_suspended) return VCOMM_ERR_STATE;
      size_t needed = 0;
      for (const auto& ent : p->allocs) {
        if (ent->active && (ent->flags & VCOMM_ALLOC_STATEFUL)) needed += alignUp(ent->payload_size, 16);
      }
      int slot_idx = -1;
      void *arena_h = nullptr, *arena_d = nullptr;
      if (needed > 0) {
        vcommResult_t rc = st.acquireSlot(cuda_dev, needed, &slot_idx, &arena_h, &arena_d);
        if (rc != VCOMM_SUCCESS) return rc;
      }
      p->active_arena_slot = slot_idx;
      size_t cursor = 0;
      for (auto& ent : p->allocs) {
        if (!ent->active || !(ent->flags & VCOMM_ALLOC_STATEFUL)) continue;
        size_t bytes = ent->payload_size;
        size_t abytes = alignUp(bytes, 16);
        ent->cpu_backup = (char*)arena_h + cursor;
        ent->backup_from_arena = true;
        if (bytes <= VCOMM_PACK_KERNEL_THRESHOLD) {
          for (size_t off = 0; off < bytes; off += VCOMM_PACK_SLICE_BYTES) {
            uint32_t chunk = (uint32_t)std::min<size_t>(bytes - off, VCOMM_PACK_SLICE_BYTES);
            host_slices.push_back({(char*)ent->ptr + off, (char*)arena_d + cursor + off, chunk, 0});
          }
        } else {
          if (cudaMemcpyAsync((char*)arena_h + cursor, ent->ptr, bytes, cudaMemcpyDeviceToHost, st.pack_stream) !=
              cudaSuccess) {
            return VCOMM_ERR_CUDA;
          }
          pack_pending_sync = true;
        }
        cursor += abytes;
      }
    }
    if (!host_slices.empty()) {
      std::lock_guard<std::mutex> lk(st.mtx);
      vcommResult_t rc = st.ensureResourcesLocked(cuda_dev, (int)host_slices.size());
      if (rc != VCOMM_SUCCESS) return rc;
      memcpy(st.slices_host, host_slices.data(), host_slices.size() * sizeof(vcommPackSlice));
      if (vcommLaunchPackKernel(st.slices_dev, (int)host_slices.size(), st.pack_stream) != cudaSuccess) {
        return VCOMM_ERR_CUDA;
      }
      pack_pending_sync = true;
    }
  }

  // Stage 1: NIC Hardware Fencing (1.48 us Local_Inv) + leaf dma-buf MR Unpinning
  auto t_mr0 = Clock::now();
  for (int k = 0; k < n_pools; k++) {
    std::lock_guard<std::mutex> lk(pools[k]->mtx);
    if (pools[k]->is_suspended) return VCOMM_ERR_STATE;
    vcommResult_t rc = suspendPoolMrLayerLocked(pools[k]);
    if (rc != VCOMM_SUCCESS) return rc;
  }
  auto t_mr1 = Clock::now();

  // Stage 2: Complete STATEFUL Control-Plane Backup (0-op when all small STATEFUL objects are compacted!)
  auto t_pack_start = (has_dynamic_stateful && use_arena && use_overlap && use_parallel) ? t_pack0 : Clock::now();
  if (!has_dynamic_stateful) {
    // True 0-byte PCIe zero-copy path (Opt 1b compacted all control-plane objects)
  } else if (use_arena && use_overlap && use_parallel) {
    if (pack_pending_sync && cudaStreamSynchronize(st.pack_stream) != cudaSuccess) return VCOMM_ERR_CUDA;
  } else if (use_arena) {
    std::vector<vcommPackSlice> host_slices;
    host_slices.reserve((size_t)n_pools * 64);
    bool need_sync = false;
    {
      std::lock_guard<std::mutex> lk(st.mtx);
      vcommResult_t rc = st.ensureResourcesLocked(cuda_dev, 0);
      if (rc != VCOMM_SUCCESS) return rc;
    }

    for (int k = 0; k < n_pools; k++) {
      vcommPool* p = pools[k];
      std::lock_guard<std::mutex> lk(p->mtx);
      size_t needed = 0;
      for (const auto& ent : p->allocs) {
        if (ent->active && (ent->flags & VCOMM_ALLOC_STATEFUL)) {
          needed += alignUp(ent->payload_size, 16);
        }
      }
      int slot_idx = -1;
      void *arena_h = nullptr, *arena_d = nullptr;
      if (needed > 0) {
        vcommResult_t rc = st.acquireSlot(cuda_dev, needed, &slot_idx, &arena_h, &arena_d);
        if (rc != VCOMM_SUCCESS) return rc;
      }
      p->active_arena_slot = slot_idx;

      size_t cursor = 0;
      for (auto& ent : p->allocs) {
        if (!ent->active || !(ent->flags & VCOMM_ALLOC_STATEFUL)) continue;
        size_t bytes = ent->payload_size;
        size_t abytes = alignUp(bytes, 16);
        ent->cpu_backup = (char*)arena_h + cursor;
        ent->backup_from_arena = true;
        if (bytes <= VCOMM_PACK_KERNEL_THRESHOLD) {
          for (size_t off = 0; off < bytes; off += VCOMM_PACK_SLICE_BYTES) {
            uint32_t chunk = (uint32_t)std::min<size_t>(bytes - off, VCOMM_PACK_SLICE_BYTES);
            host_slices.push_back({(char*)ent->ptr + off, (char*)arena_d + cursor + off, chunk, 0});
          }
        } else {
          if (cudaMemcpyAsync((char*)arena_h + cursor, ent->ptr, bytes, cudaMemcpyDeviceToHost, st.pack_stream) !=
              cudaSuccess) {
            return VCOMM_ERR_CUDA;
          }
          need_sync = true;
        }
        cursor += abytes;
      }
    }

    if (!host_slices.empty()) {
      std::lock_guard<std::mutex> lk(st.mtx);
      vcommResult_t rc = st.ensureResourcesLocked(cuda_dev, (int)host_slices.size());
      if (rc != VCOMM_SUCCESS) return rc;
      memcpy(st.slices_host, host_slices.data(), host_slices.size() * sizeof(vcommPackSlice));
      if (vcommLaunchPackKernel(st.slices_dev, (int)host_slices.size(), st.pack_stream) != cudaSuccess) {
        return VCOMM_ERR_CUDA;
      }
      need_sync = true;
    }
    if (need_sync && cudaStreamSynchronize(st.pack_stream) != cudaSuccess) return VCOMM_ERR_CUDA;
  } else {
    // Naive baseline (Opt 1 OFF): per-entry cudaHostAlloc + full 2MB-padded synchronous cudaMemcpy!
    for (int k = 0; k < n_pools; k++) {
      vcommPool* p = pools[k];
      std::lock_guard<std::mutex> lk(p->mtx);
      for (auto& ent : p->allocs) {
        if (!ent->active || !(ent->flags & VCOMM_ALLOC_STATEFUL)) continue;
        if (cudaHostAlloc(&ent->cpu_backup, ent->aligned_size, cudaHostAllocDefault) != cudaSuccess) {
          return VCOMM_ERR_NOMEM;
        }
        ent->backup_from_arena = false;
        if (cudaMemcpy(ent->cpu_backup, ent->ptr, ent->aligned_size, cudaMemcpyDeviceToHost) != cudaSuccess) {
          return VCOMM_ERR_CUDA;
        }
      }
    }
  }
  auto t_pack1 = Clock::now();

  // Stage 3: VMM Unmap & Physical HBM Release
  // Note: On NVIDIA drivers, cuMemUnmap + cuMemRelease serialize on the single per-GPU RM lock;
  // multi-threading teardown causes severe RM lock contention (+12ms). Keep teardown single-threaded!
  auto t_vmm0 = Clock::now();
  for (int k = 0; k < n_pools; k++) unmapSinglePoolVmm(pools[k]);
  auto t_vmm1 = Clock::now();

  double fence_dereg_us = elapsedUs(t_mr0, t_mr1);
  double pack_us = elapsedUs(t_pack_start, t_pack1);
  double vmm_us = elapsedUs(t_vmm0, t_vmm1);
  double tot_us = elapsedUs(t_all0, t_vmm1);
  for (int k = 0; k < n_pools; k++) {
    pools[k]->stats.last_susp_fence_dereg_us = fence_dereg_us;
    pools[k]->stats.last_susp_pack_us = pack_us;
    pools[k]->stats.last_susp_vmm_unmap_us = vmm_us;
    pools[k]->stats.last_susp_total_us = tot_us;
  }
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolResumeBatch(vcommPool_t* pools, int n_pools) {
  if (n_pools <= 0 || !pools) return VCOMM_SUCCESS;
  int cuda_dev = pools[0]->cfg.cuda_dev;
  if (!pools[0]->cfg.enable_offload) return VCOMM_SUCCESS;

  auto t_all0 = Clock::now();
  if (cudaSetDevice(cuda_dev) != cudaSuccess) return VCOMM_ERR_CUDA;

  DeviceStagingPool& st = getStagingPool(cuda_dev);
  {
    std::lock_guard<std::mutex> lk(st.mtx);
    // Pass min_slices=0 so we create only `pack_stream` (0 B host memory allocated when Opt 1b compacts all STATEFUL)
    vcommResult_t rc = st.ensureResourcesLocked(cuda_dev, 0);
    if (rc != VCOMM_SUCCESS) return rc;
  }

  // Stage 1: VMM Create & Map (Opt 2 = SuperSlab coalescing; Opt 4 = 1 worker per distinct GPU
  // so distinct GPUs run in parallel while avoiding single-GPU NVIDIA RM lock contention)
  auto t_vmm0 = Clock::now();
  const bool use_parallel = (pools[0]->cfg.enable_opt_parallel_batch != 0) && (n_pools > 1);
  std::unordered_map<int, std::vector<vcommPool*>> pools_by_dev;
  for (int k = 0; k < n_pools; k++) pools_by_dev[pools[k]->cfg.cuda_dev].push_back(pools[k]);
  if (use_parallel && pools_by_dev.size() > 1) {
    std::vector<std::vector<vcommPool*>> dev_groups;
    dev_groups.reserve(pools_by_dev.size());
    for (auto& kv : pools_by_dev) dev_groups.push_back(std::move(kv.second));
    int n_workers = std::min<int>((int)dev_groups.size(), PersistentWorkerPool::kMaxWorkers);
    std::vector<vcommResult_t> errs(n_workers, VCOMM_SUCCESS);
    g_worker_pool.run(cuda_dev, n_workers, [&](int w, int nw) {
      for (int g = w; g < (int)dev_groups.size(); g += nw) {
        for (vcommPool* p : dev_groups[g]) {
          vcommResult_t r = mapSinglePoolVmm(p);
          if (r != VCOMM_SUCCESS && errs[w] == VCOMM_SUCCESS) errs[w] = r;
        }
      }
    });
    for (vcommResult_t e : errs) {
      if (e != VCOMM_SUCCESS) return e;
    }
  } else {
    for (int k = 0; k < n_pools; k++) {
      vcommResult_t r = mapSinglePoolVmm(pools[k]);
      if (r != VCOMM_SUCCESS) return r;
    }
  }
  auto t_vmm1 = Clock::now();

  // Stage 2: Enqueue Async GPU Scrub (0) strictly BEFORE STATEFUL Unpack on `pack_stream`
  auto t_gpu0 = Clock::now();
  const bool use_arena = (pools[0]->cfg.enable_opt_payload_arena != 0);
  const bool use_overlap = (pools[0]->cfg.enable_opt_umbrella_mr != 0);
  std::vector<vcommPackSlice> host_slices;
  host_slices.reserve((size_t)n_pools * 64);
  bool need_sync = false;

  for (int k = 0; k < n_pools; k++) {
    vcommPool* p = pools[k];
    std::lock_guard<std::mutex> lk(p->mtx);
    // 2a. Zero-scrub SuperSlabs & standalone SCRATCH regions FIRST
    for (const auto& s : p->superslabs) {
      if (s.bytes > 0) {
        if (cudaMemsetAsync((void*)s.va_base, 0, s.bytes, st.pack_stream) != cudaSuccess) return VCOMM_ERR_CUDA;
        need_sync = true;
      }
    }
    for (const auto& ent : p->allocs) {
      if (!ent->covered_by_superslab && (ent->flags & VCOMM_ALLOC_SCRATCH)) {
        if (cudaMemsetAsync(ent->ptr, 0, ent->aligned_size, st.pack_stream) != cudaSuccess) return VCOMM_ERR_CUDA;
        need_sync = true;
      }
    }

    // 2b. Restore STATEFUL control metadata SECOND (strictly ordered on pack_stream!)
    void *arena_h = nullptr, *arena_d = nullptr;
    if (use_arena && p->active_arena_slot >= 0) {
      std::lock_guard<std::mutex> slk(st.mtx);
      if ((size_t)p->active_arena_slot < st.slots.size()) {
        arena_h = st.slots[p->active_arena_slot].host_ptr;
        arena_d = st.slots[p->active_arena_slot].dev_ptr;
      }
    }
    for (auto& ent : p->allocs) {
      if (!(ent->flags & VCOMM_ALLOC_STATEFUL) || !ent->cpu_backup) continue;
      if (ent->backup_from_arena && arena_h && arena_d) {
        size_t aoff = (size_t)((char*)ent->cpu_backup - (char*)arena_h);
        size_t bytes = ent->payload_size;
        if (bytes <= VCOMM_PACK_KERNEL_THRESHOLD) {
          for (size_t off = 0; off < bytes; off += VCOMM_PACK_SLICE_BYTES) {
            uint32_t chunk = (uint32_t)std::min<size_t>(bytes - off, VCOMM_PACK_SLICE_BYTES);
            host_slices.push_back({(char*)ent->ptr + off, (char*)arena_d + aoff + off, chunk, 0});
          }
        } else {
          if (cudaMemcpyAsync(ent->ptr, ent->cpu_backup, bytes, cudaMemcpyHostToDevice, st.pack_stream) !=
              cudaSuccess) {
            return VCOMM_ERR_CUDA;
          }
          need_sync = true;
        }
      } else {
        if (need_sync) {
          cudaStreamSynchronize(st.pack_stream);
          need_sync = false;
        }
        if (cudaMemcpy(ent->ptr, ent->cpu_backup, ent->aligned_size, cudaMemcpyHostToDevice) != cudaSuccess) {
          return VCOMM_ERR_CUDA;
        }
        cudaFreeHost(ent->cpu_backup);
        ent->cpu_backup = nullptr;
      }
    }
  }

  if (!host_slices.empty()) {
    std::lock_guard<std::mutex> lk(st.mtx);
    vcommResult_t rc = st.ensureResourcesLocked(cuda_dev, (int)host_slices.size());
    if (rc != VCOMM_SUCCESS) return rc;
    memcpy(st.slices_host, host_slices.data(), host_slices.size() * sizeof(vcommPackSlice));
    if (vcommLaunchUnpackKernel(st.slices_dev, (int)host_slices.size(), st.pack_stream) != cudaSuccess) {
      return VCOMM_ERR_CUDA;
    }
    need_sync = true;
  }

  // If Opt 3 (Overlap) is OFF, sync GPU before starting CPU MR registration
  if (!use_overlap && need_sync) {
    if (cudaStreamSynchronize(st.pack_stream) != cudaSuccess) return VCOMM_ERR_CUDA;
    need_sync = false;
  }
  auto t_gpu1 = Clock::now();

  // Stage 3: NIC MR Re-Binding (Umbrella leaf MR + 2.83 us UMR / atomic in-place key refresh)
  // Runs CONCURRENTLY while GPU executes Stage 2 when Opt 3 is ON!
  auto t_mr0 = Clock::now();
  for (int k = 0; k < n_pools; k++) {
    std::lock_guard<std::mutex> lk(pools[k]->mtx);
    vcommResult_t rc = resumePoolMrLayerLocked(pools[k]);
    if (rc != VCOMM_SUCCESS) return rc;
    pools[k]->is_suspended = false;
  }
  auto t_mr1 = Clock::now();

  // Stage 4: Wait for overlapped GPU scrub + unpack stream and recycle Host Arena slots
  auto t_sync0 = Clock::now();
  if (need_sync && cudaStreamSynchronize(st.pack_stream) != cudaSuccess) return VCOMM_ERR_CUDA;
  for (int k = 0; k < n_pools; k++) {
    vcommPool* p = pools[k];
    std::lock_guard<std::mutex> lk(p->mtx);
    for (auto& ent : p->allocs) {
      if (ent->backup_from_arena) {
        ent->cpu_backup = nullptr;
        ent->backup_from_arena = false;
      }
    }
    if (p->active_arena_slot >= 0) {
      st.releaseSlot(p->active_arena_slot);
      p->active_arena_slot = -1;
    }
  }
  auto t_sync1 = Clock::now();

  double vmm_us = elapsedUs(t_vmm0, t_vmm1);
  double gpu_enq_us = elapsedUs(t_gpu0, t_gpu1);
  double mr_us = elapsedUs(t_mr0, t_mr1);
  double gpu_sync_us = elapsedUs(t_sync0, t_sync1);
  double tot_us = elapsedUs(t_all0, t_sync1);
  for (int k = 0; k < n_pools; k++) {
    pools[k]->stats.last_res_vmm_map_us = vmm_us;
    pools[k]->stats.last_res_gpu_enqueue_us = gpu_enq_us;
    pools[k]->stats.last_res_mr_rebind_us = mr_us;
    pools[k]->stats.last_res_gpu_sync_us = gpu_sync_us;
    pools[k]->stats.last_res_total_us = tot_us;
  }
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolSuspend(vcommPool_t pool) {
  return vcommPoolSuspendBatch(&pool, 1);
}

vcommResult_t vcommPoolResume(vcommPool_t pool) {
  return vcommPoolResumeBatch(&pool, 1);
}

vcommResult_t vcommPoolGetStats(vcommPool_t pool, vcommPoolStats_t* out_stats) {
  if (!pool || !out_stats) return VCOMM_ERR_INVALID;
  std::lock_guard<std::mutex> lk(pool->mtx);
  vcommPoolStats_t s = pool->stats;
  s.total_aligned_bytes = 0;
  s.total_scratch_bytes = 0;
  s.total_stateful_bytes = 0;
  s.total_live_payload = 0;
  for (const auto& ent : pool->allocs) {
    s.total_aligned_bytes += ent->aligned_size;
    if (ent->flags & VCOMM_ALLOC_STATEFUL) {
      s.total_stateful_bytes += ent->aligned_size;
      s.total_live_payload += ent->payload_size;
    } else {
      s.total_scratch_bytes += ent->aligned_size;
    }
  }
  s.host_arena_bytes = getStagingPool(pool->cfg.cuda_dev).pooledBytes();
  s.num_allocs = (int)pool->allocs.size();
  s.num_superslabs = (int)pool->superslabs.size();
  s.num_registered_mrs = (int)pool->mr_slots.size();
  int leaf_cnt = (int)pool->umbrella_mrs.size();
  int imkey_cnt = 0;
  for (const auto& slot : pool->mr_slots) {
    if (slot->dedicated_leaf_mr) leaf_cnt++;
    if (slot->imkey) imkey_cnt++;
  }
  s.num_backing_leaf_mrs = leaf_cnt;
  s.num_indirect_mkeys = imkey_cnt;
  s.is_suspended = pool->is_suspended ? 1 : 0;
  s.total_ctrl_compacted_bytes = pool->ctrl_compacted_aligned_bytes;
  s.total_ctrl_compacted_payload = pool->ctrl_compacted_payload_bytes;
  s.ctrl_pool_slab_bytes = getCtrlPool(pool->cfg.cuda_dev).slabBytes();
  s.num_ctrl_compacted_allocs = (int)pool->ctrl_allocs.size();
  *out_stats = s;
  return VCOMM_SUCCESS;
}

} // extern "C"
