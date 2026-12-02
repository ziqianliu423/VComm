/*************************************************************************
 * VCommPool Core Implementation (libvcomm_pool)
 *
 * Standalone, library-agnostic GPU-NIC virtualized communication memory pool.
 * Zero dependency on NCCL, NVSHMEM, DeepEP, or PyTorch.
 *
 * SPDX-License-Identifier: Apache-2.0
 *************************************************************************/

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "vcomm_pool.h"

#include <endian.h>
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <pthread.h>
#ifdef __linux__
#include <sys/syscall.h>
#endif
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
static constexpr size_t VCOMM_STATEFUL_ALIGN = 256;               // 256 B CUDA struct alignment inside packed slab
static constexpr size_t VCOMM_DEFAULT_VA_SLAB_CAP = 2ULL << 30;   // 2 GiB contiguous SCRATCH VA reservation (0 HBM unmapped)
static constexpr size_t VCOMM_DEFAULT_STATEFUL_VA_CAP = 512ULL << 20; // 512 MiB contiguous STATEFUL VA reservation (0 HBM unmapped)
static constexpr size_t VCOMM_DEFAULT_MAX_SUPERSLAB = 2ULL << 30;
static constexpr size_t VCOMM_HOST_BUF_ALIGN = 65536;
static constexpr size_t VCOMM_IPC_SLAB_CAP = 4ULL << 30;          // 4 GiB aligned VA slab per pool for IPC exports/imports (0 HBM unmapped)
static constexpr size_t VCOMM_IPC_SUB_ALIGN = 4096;               // 4 KiB page sub-alignment inside IPC SuperSlab (compacts 256B ncclSendMem)
static constexpr size_t VCOMM_IPC_INIT_CHUNK = 64ULL << 20;       // 64 MiB shared VMM chunk during cold init when Opt 2 ON
static constexpr int VCOMM_CU_HANDLE_FABRIC = 0x8;                // CU_MEM_HANDLE_TYPE_FABRIC

// =========================================================================
// Lightweight Per-Device Non-Blocking Stream (for async SCRATCH zero-scrub
// and contiguous STATEFUL high-water DMA overlapping with CPU Umbrella MR)
// =========================================================================
struct DeviceScrubStream {
  std::mutex mtx;
  bool ready = false;
  cudaStream_t stream = nullptr;

  vcommResult_t get(int cuda_dev, cudaStream_t* out_stream) {
    std::lock_guard<std::mutex> lk(mtx);
    if (!ready) {
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      cudaThreadExchangeStreamCaptureMode(&mode);
      vcommResult_t ret = VCOMM_SUCCESS;
      if (cudaSetDevice(cuda_dev) != cudaSuccess ||
          cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        ret = VCOMM_ERR_CUDA;
      } else {
        ready = true;
      }
      cudaThreadExchangeStreamCaptureMode(&mode);
      if (ret != VCOMM_SUCCESS) return ret;
    }
    *out_stream = stream;
    return VCOMM_SUCCESS;
  }
};

static DeviceScrubStream g_scrub_streams[VCOMM_MAX_DEVS];
static inline DeviceScrubStream& getScrubStream(int cuda_dev) {
  int idx = (cuda_dev >= 0 && (size_t)cuda_dev < VCOMM_MAX_DEVS) ? cuda_dev : 0;
  return g_scrub_streams[idx];
}

// Persistent worker pool for Opt 4 (avoids per-cycle std::thread spawn + CUDA TLS init)
struct PersistentWorkerPool {
  static constexpr int kMaxWorkers = 8;
  static constexpr size_t kWakeupRingCap = 2048;
  std::mutex mtx;
  std::condition_variable cv_work;
  std::condition_variable cv_done;
  std::condition_variable cv_ready;
  std::vector<std::thread> threads;
  int32_t worker_tids[kMaxWorkers] = {};
  int ready_workers = 0;
  bool started = false;
  bool stop = false;
  uint64_t gen = 0;
  int pending = 0;
  int active_workers = 0;
  int task_cuda_dev = -1;
  Clock::time_point notify_tp = {};
  double cur_batch_max_wake_us = 0.0;
  double last_wakeup_us = 0.0;
  uint64_t wakeup_samples = 0;
  double wakeup_ring[kWakeupRingCap] = {};
  std::function<void(int worker_id, int n_workers)> fn;

  void ensureStartedLocked() {
    if (started) return;
    started = true;
    ready_workers = 0;
    threads.reserve(kMaxWorkers);
    for (int w = 0; w < kMaxWorkers; w++) {
      threads.emplace_back([this, w]() {
#ifdef __linux__
        char tname[16];
        snprintf(tname, sizeof(tname), "vcomm_wk_%d", w);
        pthread_setname_np(pthread_self(), tname);
        int32_t tid = (int32_t)syscall(SYS_gettid);
#else
        int32_t tid = w + 1;
#endif
        {
          std::lock_guard<std::mutex> lk(mtx);
          worker_tids[w] = tid;
          if (++ready_workers == kMaxWorkers) cv_ready.notify_all();
        }
        uint64_t local_gen = 0;
        int bound_dev = -1;
        while (true) {
          std::function<void(int, int)> local_fn;
          int nw = 0;
          int dev = -1;
          {
            std::unique_lock<std::mutex> lk(mtx);
            cv_work.wait(lk, [&]() { return stop || gen != local_gen; });
            if (stop) return;
            auto wake_tp = Clock::now();
            local_gen = gen;
            if (w >= active_workers) continue;
            double wake_us = elapsedUs(notify_tp, wake_tp);
            if (wake_us > cur_batch_max_wake_us) cur_batch_max_wake_us = wake_us;
            local_fn = fn;
            nw = active_workers;
            dev = task_cuda_dev;
          }
          if (dev >= 0 && bound_dev != dev) {
            cudaSetDevice(dev);
            bound_dev = dev;
          }
          local_fn(w, nw);
          {
            std::lock_guard<std::mutex> lk(mtx);
            if (--pending == 0) {
              last_wakeup_us = cur_batch_max_wake_us;
              wakeup_ring[wakeup_samples % kWakeupRingCap] = cur_batch_max_wake_us;
              wakeup_samples++;
              cv_done.notify_one();
            }
          }
        }
      });
    }
  }

  void ensureStarted() {
    std::unique_lock<std::mutex> lk(mtx);
    ensureStartedLocked();
    cv_ready.wait(lk, [&]() { return ready_workers >= kMaxWorkers; });
  }

  void resetWakeupStats() {
    std::lock_guard<std::mutex> lk(mtx);
    last_wakeup_us = 0.0;
    wakeup_samples = 0;
    memset(wakeup_ring, 0, sizeof(wakeup_ring));
  }

  void run(int cuda_dev, int n_workers, std::function<void(int, int)> task) {
    if (n_workers <= 1) {
      task(0, 1);
      return;
    }
    if (n_workers > kMaxWorkers) n_workers = kMaxWorkers;
    std::unique_lock<std::mutex> lk(mtx);
    ensureStartedLocked();
    cv_ready.wait(lk, [&]() { return ready_workers >= kMaxWorkers; });
    fn = std::move(task);
    task_cuda_dev = cuda_dev;
    active_workers = n_workers;
    pending = n_workers;
    cur_batch_max_wake_us = 0.0;
    gen++;
    notify_tp = Clock::now();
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
static std::atomic<uint64_t> g_last_susp_d2h_ops{0};
static std::atomic<uint64_t> g_last_res_memset_ops{0};
static std::atomic<uint64_t> g_last_res_h2d_ops{0};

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
  bool raw_wqe_supported = false;
  bool initialized = false;
};

static std::mutex g_nic_pd_mtx;
static std::unordered_map<struct ibv_pd*, std::unique_ptr<NicPdUmrCtx>> g_nic_pd_map;

static bool isNonZeroGid(const union ibv_gid& g) {
  for (int i = 0; i < 16; i++) {
    if (g.raw[i] != 0) return true;
  }
  return false;
}

static NicPdUmrCtx* getOrInitNicPdCtx(struct ibv_pd* pd, bool require_umr) {
  std::lock_guard<std::mutex> lk(g_nic_pd_mtx);
  auto& up = g_nic_pd_map[pd];
  if (!up) {
    up = std::make_unique<NicPdUmrCtx>();
    up->pd = pd;
    up->port_num = readEnvInt("VCOMM_IB_PORT", 1);
    up->gid_index = readEnvInt("NCCL_IB_GID_INDEX", -1);
  }
  NicPdUmrCtx* ctx = up.get();
  if (ctx->initialized || !require_umr) return ctx;

  // Attempt to set up ConnectX mlx5dv loopback UMR QP on this PD (supports both InfiniBand and RoCE v2)
  ctx->initialized = true;
  if (!pd || !pd->context || !mlx5dv_is_supported(pd->context->device)) {
    ctx->umr_supported = false;
    return ctx;
  }

  struct ibv_port_attr pattr = {};
  if (ibv_query_port(pd->context, ctx->port_num, &pattr) != 0) {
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
  qa.cap.max_inline_data = 896;
  qa.qp_type = IBV_QPT_RC;
  qa.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
  qa.pd = pd;
  qa.send_ops_flags = IBV_QP_EX_WITH_SEND | IBV_QP_EX_WITH_LOCAL_INV;

  struct mlx5dv_qp_init_attr mqa = {};
  mqa.comp_mask = MLX5DV_QP_INIT_ATTR_MASK_SEND_OPS_FLAGS;

  // Try MKEY_CONFIGURE | RAW_WQE across descending max_inline_data (ConnectX-7 bonded HCAs reject 896 with EINVAL but accept 512!)
  const uint32_t raw_inl_cands[3] = {896, 512, 256};
  for (int ci = 0; ci < 3 && !ctx->umr_qp; ci++) {
    qa.cap.max_inline_data = raw_inl_cands[ci];
    mqa.send_ops_flags = MLX5DV_QP_EX_WITH_MKEY_CONFIGURE | MLX5DV_QP_EX_WITH_RAW_WQE;
    ctx->umr_qp = mlx5dv_create_qp(pd->context, &qa, &mqa);
    if (ctx->umr_qp) {
      ctx->raw_wqe_supported = true;
    }
  }
  if (!ctx->umr_qp) {
    qa.cap.max_inline_data = 512;
    mqa.send_ops_flags = MLX5DV_QP_EX_WITH_MKEY_CONFIGURE;
    ctx->umr_qp = mlx5dv_create_qp(pd->context, &qa, &mqa);
    if (!ctx->umr_qp) {
      ibv_destroy_cq(ctx->umr_cq);
      ctx->umr_cq = nullptr;
      return ctx;
    }
  }

  // Loopback connect umr_qp to itself: INIT -> RTR -> RTS
  struct ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_INIT;
  attr.pkey_index = 0;
  attr.port_num = ctx->port_num;
  attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                         IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC;
  if (ibv_modify_qp(ctx->umr_qp, &attr,
                    IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
    goto fail_qp;
  }

  if (pattr.link_layer == IBV_LINK_LAYER_INFINIBAND && pattr.lid != 0) {
    memset(&attr, 0, sizeof(attr));
    attr.qp_state = IBV_QPS_RTR;
    attr.path_mtu = pattr.active_mtu;
    attr.dest_qp_num = ctx->umr_qp->qp_num;
    attr.rq_psn = 0;
    attr.max_dest_rd_atomic = 8;
    attr.min_rnr_timer = 12;
    attr.ah_attr.is_global = 0;
    attr.ah_attr.dlid = pattr.lid;
    attr.ah_attr.port_num = ctx->port_num;
    if (ibv_modify_qp(ctx->umr_qp, &attr,
                      IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                          IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
      goto fail_qp;
    }
  } else {
    int candidates[5] = {ctx->gid_index, 3, 0, 1, 2};
    bool rtr_ok = false;
    for (int ci = 0; ci < 5; ci++) {
      int gidx = candidates[ci];
      if (gidx < 0) continue;
      union ibv_gid gid = {};
      if (ibv_query_gid(pd->context, ctx->port_num, gidx, &gid) != 0 || !isNonZeroGid(gid)) continue;
      memset(&attr, 0, sizeof(attr));
      attr.qp_state = IBV_QPS_RTR;
      attr.path_mtu = pattr.active_mtu;
      attr.dest_qp_num = ctx->umr_qp->qp_num;
      attr.rq_psn = 0;
      attr.max_dest_rd_atomic = 8;
      attr.min_rnr_timer = 12;
      attr.ah_attr.is_global = 1;
      memcpy(&attr.ah_attr.grh.dgid, &gid, 16);
      attr.ah_attr.grh.sgid_index = (uint8_t)gidx;
      attr.ah_attr.grh.hop_limit = 64;
      attr.ah_attr.dlid = pattr.lid;
      attr.ah_attr.port_num = ctx->port_num;
      if (ibv_modify_qp(ctx->umr_qp, &attr,
                        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0) {
        ctx->gid_index = gidx;
        rtr_ok = true;
        break;
      }
    }
    if (!rtr_ok) goto fail_qp;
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
  ctx->raw_wqe_supported = false;
  return ctx;
}

static vcommResult_t pollUmrCqOne(NicPdUmrCtx* nic) {
  struct ibv_wc wc = {};
  while (true) {
    int n = ibv_poll_cq(nic->umr_cq, 1, &wc);
    if (n < 0) return VCOMM_ERR_RDMA;
    if (n > 0) {
      if (wc.status != IBV_WC_SUCCESS) {
        fprintf(stderr, "[VCommPool] UMR CQE error: status=%d (%s) vendor_err=0x%x wr_id=%llu\n",
                (int)wc.status, ibv_wc_status_str(wc.status), (unsigned)wc.vendor_err,
                (unsigned long long)wc.wr_id);
        return VCOMM_ERR_RDMA;
      }
      return VCOMM_SUCCESS;
    }
  }
}

static vcommResult_t umrBindRegionWithIova(NicPdUmrCtx* nic, struct mlx5dv_mkey* imkey, CUdeviceptr va,
                                           size_t bytes, uint64_t iova, struct ibv_mr* leaf_mr, int access_flags) {
  const size_t max_chunk = 1ULL << 30; // 1 GiB per SGE (< uint32_t / 2 GiB KLM limit)
  std::vector<ibv_sge> sges;
  for (size_t off = 0; off < bytes; off += max_chunk) {
    ibv_sge s = {};
    s.addr = (uint64_t)va + off;
    s.length = (uint32_t)std::min(max_chunk, bytes - off);
    s.lkey = leaf_mr->lkey;
    sges.push_back(s);
  }
  const int umr_access = access_flags & (IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                                         IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC);

  std::lock_guard<std::mutex> lk(nic->mtx);
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(nic->umr_qp);
  struct mlx5dv_qp_ex* mqpx = mlx5dv_qp_ex_from_ibv_qp_ex(qpx);

  if (iova == 0ULL) {
    ibv_wr_start(qpx);
    qpx->wr_id = 1;
    qpx->wr_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    struct mlx5dv_mkey_conf_attr conf = {};
    mlx5dv_wr_mkey_configure(mqpx, imkey, 2, &conf);
    mlx5dv_wr_set_mkey_access_flags(mqpx, umr_access);
    mlx5dv_wr_set_mkey_layout_list(mqpx, (uint16_t)sges.size(), sges.data());
    if (ibv_wr_complete(qpx) != 0) return VCOMM_ERR_RDMA;
    return pollUmrCqOne(nic);
  }

  // Non-zero IOVA (VA-based Indirect MKey for NVSHMEM IBGDA / RMA Proxy / standard Verbs):
  if (!nic->raw_wqe_supported || sges.size() > 48) return VCOMM_ERR_UNSUPPORTED;

  const size_t n_klms = sges.size();
  const size_t klm_oct = alignUp(n_klms, 4); // 4 octowords (64 B WQEBB) alignment
  const size_t ds = 8 + klm_oct;             // 16B ctrl + 48B uctrl + 64B mctx + klm_oct * 16B
  std::vector<uint8_t> raw_wqe(ds * 16, 0);

  auto* ctrl = reinterpret_cast<struct mlx5_wqe_ctrl_seg*>(raw_wqe.data());
  auto* uctrl = reinterpret_cast<struct mlx5_wqe_umr_ctrl_seg*>(raw_wqe.data() + 16);
  auto* mctx = reinterpret_cast<struct mlx5_wqe_mkey_context_seg*>(raw_wqe.data() + 64);
  auto* klm = reinterpret_cast<struct mlx5_wqe_umr_klm_seg*>(raw_wqe.data() + 128);

  mlx5dv_set_ctrl_seg(ctrl, /*pi=*/0, MLX5_OPCODE_UMR, /*opmod=*/0, nic->umr_qp->qp_num,
                      MLX5_WQE_CTRL_CQ_UPDATE, (uint8_t)ds, /*sig=*/0, htobe32(imkey->lkey));

  uctrl->flags = MLX5_WQE_UMR_CTRL_FLAG_INLINE;
  uctrl->klm_octowords = htobe16((uint16_t)klm_oct);
  uint64_t mkey_mask = (uint64_t)MLX5_WQE_UMR_CTRL_MKEY_MASK_LEN |
                       (uint64_t)MLX5_WQE_UMR_CTRL_MKEY_MASK_START_ADDR |
                       (uint64_t)MLX5_WQE_UMR_CTRL_MKEY_MASK_MKEY |
                       (uint64_t)MLX5_WQE_UMR_CTRL_MKEY_MASK_ACCESS_LOCAL_WRITE |
                       (uint64_t)MLX5_WQE_UMR_CTRL_MKEY_MASK_ACCESS_REMOTE_READ |
                       (uint64_t)MLX5_WQE_UMR_CTRL_MKEY_MASK_ACCESS_REMOTE_WRITE |
                       (uint64_t)MLX5_WQE_UMR_CTRL_MKEY_MASK_ACCESS_ATOMIC |
                       (uint64_t)MLX5_WQE_UMR_CTRL_MKEY_MASK_FREE;
  uctrl->mkey_mask = htobe64(mkey_mask);

  uint8_t macc = 0;
  if (umr_access & IBV_ACCESS_LOCAL_WRITE)  macc |= MLX5_WQE_MKEY_CONTEXT_ACCESS_FLAGS_LOCAL_WRITE;
  if (umr_access & IBV_ACCESS_REMOTE_READ)  macc |= MLX5_WQE_MKEY_CONTEXT_ACCESS_FLAGS_REMOTE_READ;
  if (umr_access & IBV_ACCESS_REMOTE_WRITE) macc |= MLX5_WQE_MKEY_CONTEXT_ACCESS_FLAGS_REMOTE_WRITE;
  if (umr_access & IBV_ACCESS_REMOTE_ATOMIC) macc |= MLX5_WQE_MKEY_CONTEXT_ACCESS_FLAGS_ATOMIC;
  mctx->free = 0;
  mctx->access_flags = macc;
  mctx->qpn_mkey = htobe32(0xffffff00U | (imkey->lkey & 0xffU));
  mctx->start_addr = htobe64(iova);
  mctx->len = htobe64((uint64_t)bytes);

  for (size_t i = 0; i < n_klms; i++) {
    klm[i].byte_count = htobe32(sges[i].length);
    klm[i].mkey = htobe32(sges[i].lkey);
    klm[i].address = htobe64(sges[i].addr);
  }
  for (size_t i = n_klms; i < klm_oct; i++) {
    klm[i].byte_count = 0;
    klm[i].mkey = htobe32(0x100U); // MLX5_INVALID_LKEY padding sentinel
    klm[i].address = 0;
  }

  ibv_wr_start(qpx);
  qpx->wr_id = 1;
  qpx->wr_flags = IBV_SEND_SIGNALED;
  mlx5dv_wr_raw_wqe(mqpx, raw_wqe.data());
  if (ibv_wr_complete(qpx) != 0) return VCOMM_ERR_RDMA;
  return pollUmrCqOne(nic);
}

static vcommResult_t umrBindRegion(NicPdUmrCtx* nic, struct mlx5dv_mkey* imkey, CUdeviceptr va, size_t bytes,
                                   struct ibv_mr* leaf_mr, int access_flags) {
  return umrBindRegionWithIova(nic, imkey, va, bytes, /*iova=*/0ULL, leaf_mr, access_flags);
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

  // CPU backup during suspend (only for rare >256 KB / shareable STATEFUL fallback, or when Opt 1 is OFF)
  void* cpu_backup = nullptr;
  size_t cpu_backup_bytes = 0;
  size_t cpu_backup_cap = 0;
  bool cpu_backup_valid = false;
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

struct StatefulFreeRange {
  size_t offset = 0;
  size_t bytes = 0;
};

struct StatefulAllocMeta {
  size_t offset = 0;
  size_t aligned_bytes = 0;
  size_t payload_bytes = 0;
};

struct IpcBackingChunk {
  CUdeviceptr va_base = 0;
  size_t offset_bytes = 0;
  size_t bytes = 0;
  CUmemGenericAllocationHandle handle = 0;
  uint8_t fabric_data[64] = {};
};

struct IpcSubAlloc {
  size_t slab_offset = 0;
  size_t aligned_bytes = 0;
  size_t total_bytes = 0;
  size_t stateful_prefix_bytes = 0; // <= 4 KiB header (ncclSendMem / ncclRecvMem) or 0 for PXN scratch
  size_t host_buf_offset = 0;
  size_t backup_bytes = 0;
  bool active = true;
};

struct MappedPeerChunk {
  size_t offset_bytes = 0;
  size_t size_bytes = 0;
  CUmemGenericAllocationHandle imp_handle = 0;
};

struct PeerImportedRange {
  size_t offset_bytes = 0;
  size_t size_bytes = 0;
};

struct PeerIpcSlab {
  int peer_rank = -1;
  uint64_t owner_slab_base = 0;
  CUdeviceptr peer_va_base = 0;
  size_t peer_va_cap = 0;
  int active_sub_refs = 0;
  std::vector<MappedPeerChunk> chunks;
  std::vector<PeerImportedRange> imported_ranges;
};

} // namespace

struct vcommPool {
  std::mutex mtx;
  vcommPoolConfig_t cfg = {};
  CUdevice cu_dev = 0;
  size_t granularity = 2ULL * 1024 * 1024;
  int gdr_vmm_supported = 0;

  // Contiguous SCRATCH virtual address reservation (0 HBM when unmapped)
  CUdeviceptr va_slab_base = 0;
  size_t va_slab_cap = 0;
  size_t va_slab_offset = 0;

  // Tracked standalone/SCRATCH sub-allocations & coalesced physical SuperSlabs
  std::vector<std::unique_ptr<AllocEntry>> allocs;
  std::vector<PhysicalSuperSlab> superslabs;

  // Opt 1: Whole-Pool Packed STATEFUL Slab (objects of ANY size packed densely into contiguous VA chunks;
  // pool-level offload decision via stateful_resident_threshold_bytes; adjacent chunks coalesce into
  // 1 physical SuperSlab on resume when Opt 2 is ON!)
  CUdeviceptr stateful_va_base = 0;
  size_t stateful_va_cap = 0;
  size_t stateful_mapped_bytes = 0;
  size_t stateful_high_water = 0;
  std::vector<PhysicalSuperSlab> stateful_chunks;
  std::vector<StatefulFreeRange> stateful_free_ranges;
  std::unordered_map<void*, StatefulAllocMeta> stateful_allocs;
  size_t stateful_used_aligned_bytes = 0;
  size_t stateful_used_payload_bytes = 0;
  void* stateful_host_buf = nullptr;
  size_t stateful_host_cap = 0;
  size_t stateful_backup_bytes = 0;
  bool stateful_offloaded = false;

  // Intra-Node IPC SuperSlab (Owner exported P2P / PXN slab + Header-Only stateful backup + Peer mirror slabs)
  CUdeviceptr ipc_va_base = 0;
  size_t ipc_va_cap = 0;
  size_t ipc_mapped_bytes = 0;
  size_t ipc_high_water = 0;
  int ipc_handle_type = 0;
  std::vector<IpcBackingChunk> ipc_chunks;
  std::vector<IpcSubAlloc> ipc_allocs;
  void* ipc_host_buf = nullptr;
  size_t ipc_host_cap = 0;
  size_t ipc_backup_bytes = 0;
  std::vector<PeerIpcSlab> peer_ipc_slabs;

  // Registered RDMA MRs & SuperSlab Umbrella leaf MRs
  std::vector<std::unique_ptr<RegisteredMrSlot>> mr_slots;
  std::vector<UmbrellaBackingMr> umbrella_mrs;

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
    if (p->stateful_va_base != 0) {
      uintptr_t stb = (uintptr_t)p->stateful_va_base;
      if (a >= stb && e <= stb + p->stateful_va_cap) return p;
    }
    if (p->ipc_va_base != 0) {
      uintptr_t ib = (uintptr_t)p->ipc_va_base;
      if (a >= ib && e <= ib + p->ipc_va_cap) return p;
    }
    for (const auto& ps : p->peer_ipc_slabs) {
      if (ps.peer_va_base != 0) {
        uintptr_t pb = (uintptr_t)ps.peer_va_base;
        if (a >= pb && e <= pb + ps.peer_va_cap) return p;
      }
    }
    for (const auto& ent : p->allocs) {
      uintptr_t eb = (uintptr_t)ent->ptr;
      if (a >= eb && e <= eb + ent->aligned_size) return p;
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
  for (const auto& s : p->stateful_chunks) {
    uintptr_t sb = (uintptr_t)s.va_base;
    if (a >= sb && e <= sb + s.bytes) {
      *out_base = s.va_base;
      *out_bytes = s.bytes;
      return true;
    }
  }
  for (const auto& ic : p->ipc_chunks) {
    uintptr_t sb = (uintptr_t)ic.va_base;
    if (a >= sb && e <= sb + ic.bytes) {
      *out_base = ic.va_base;
      *out_bytes = ic.bytes;
      return true;
    }
  }
  return false;
}

static inline bool shouldOffloadStatefulLocked(const vcommPool* p) {
  if (p->stateful_mapped_bytes == 0) return false;
  return p->stateful_mapped_bytes > p->cfg.stateful_resident_threshold_bytes;
}

static vcommResult_t ensureStatefulHostBufLocked(vcommPool* p, size_t needed) {
  if (needed == 0) return VCOMM_SUCCESS;
  if (p->stateful_host_buf != nullptr && p->stateful_host_cap >= needed) return VCOMM_SUCCESS;
  size_t cap = alignUp(needed, VCOMM_HOST_BUF_ALIGN);
  void* new_buf = nullptr;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  cudaThreadExchangeStreamCaptureMode(&mode);
  cudaError_t ce = cudaHostAlloc(&new_buf, cap, cudaHostAllocDefault);
  cudaThreadExchangeStreamCaptureMode(&mode);
  if (ce != cudaSuccess || !new_buf) return VCOMM_ERR_NOMEM;
  if (p->stateful_host_buf) cudaFreeHost(p->stateful_host_buf);
  p->stateful_host_buf = new_buf;
  p->stateful_host_cap = cap;
  return VCOMM_SUCCESS;
}

static vcommResult_t allocFromStatefulPoolLocked(vcommPool* p, size_t requested_bytes, void** out_ptr,
                                                 size_t* out_aligned_bytes) {
  size_t aligned = alignUp(requested_bytes, VCOMM_STATEFUL_ALIGN);

  if (p->stateful_va_base == 0) {
    size_t cap = alignUp(p->cfg.stateful_va_cap_bytes, p->granularity);
    size_t align = std::max<size_t>(p->granularity, 2ULL << 20);
    CUdeviceptr base = 0;
    if (cuMemAddressReserve(&base, cap, align, 0, 0) != CUDA_SUCCESS || base == 0) {
      return VCOMM_ERR_CUDA;
    }
    p->stateful_va_base = base;
    p->stateful_va_cap = cap;
  }

  // 1. First-fit reuse of a freed span below stateful_high_water
  for (size_t r = 0; r < p->stateful_free_ranges.size(); r++) {
    if (p->stateful_free_ranges[r].bytes >= aligned) {
      size_t off = p->stateful_free_ranges[r].offset;
      if (p->stateful_free_ranges[r].bytes == aligned) {
        p->stateful_free_ranges.erase(p->stateful_free_ranges.begin() + (ptrdiff_t)r);
      } else {
        p->stateful_free_ranges[r].offset += aligned;
        p->stateful_free_ranges[r].bytes -= aligned;
      }
      void* ptr = (void*)(p->stateful_va_base + off);
      p->stateful_allocs[ptr] = {off, aligned, requested_bytes};
      p->stateful_used_aligned_bytes += aligned;
      p->stateful_used_payload_bytes += requested_bytes;
      *out_ptr = ptr;
      if (out_aligned_bytes) *out_aligned_bytes = aligned;
      return VCOMM_SUCCESS;
    }
  }

  // 2. Bump-allocate inside contiguous stateful_va_base (any object size, spanning chunks seamlessly)
  size_t off = p->stateful_high_water;
  size_t new_end = off + aligned;
  if (new_end > p->stateful_va_cap) return VCOMM_ERR_NOMEM;

  if (new_end > p->stateful_mapped_bytes) {
    size_t target = alignUp(new_end, p->granularity);
    if (target > p->stateful_va_cap) return VCOMM_ERR_NOMEM;

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = p->cu_dev;
    if (p->gdr_vmm_supported) prop.allocFlags.gpuDirectRDMACapable = 1;

    CUmemAccessDesc acc = {};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    size_t step = p->cfg.enable_opt_superslab_vmm ? p->cfg.max_superslab_bytes : p->granularity;
    size_t cur = p->stateful_mapped_bytes;
    while (cur < target) {
      size_t chunk_bytes = std::min(step, target - cur);
      CUmemGenericAllocationHandle h = 0;
      if (cuMemCreate(&h, chunk_bytes, &prop, 0) != CUDA_SUCCESS) return VCOMM_ERR_CUDA;
      CUdeviceptr va = p->stateful_va_base + cur;
      if (cuMemMap(va, chunk_bytes, 0, h, 0) != CUDA_SUCCESS ||
          cuMemSetAccess(va, chunk_bytes, &acc, 1) != CUDA_SUCCESS) {
        cuMemUnmap(va, chunk_bytes);
        cuMemRelease(h);
        return VCOMM_ERR_CUDA;
      }
      p->stateful_chunks.push_back({va, chunk_bytes, h});
      cur += chunk_bytes;
      p->stateful_mapped_bytes = cur;
    }
  }

  p->stateful_high_water = new_end;
  void* ptr = (void*)(p->stateful_va_base + off);
  p->stateful_allocs[ptr] = {off, aligned, requested_bytes};
  p->stateful_used_aligned_bytes += aligned;
  p->stateful_used_payload_bytes += requested_bytes;
  *out_ptr = ptr;
  if (out_aligned_bytes) *out_aligned_bytes = aligned;
  return VCOMM_SUCCESS;
}

static bool freeFromStatefulPoolLocked(vcommPool* p, void* ptr) {
  auto it = p->stateful_allocs.find(ptr);
  if (it == p->stateful_allocs.end()) return false;
  StatefulAllocMeta meta = it->second;
  p->stateful_allocs.erase(it);
  p->stateful_used_aligned_bytes -= meta.aligned_bytes;
  p->stateful_used_payload_bytes -= meta.payload_bytes;

  auto& fr = p->stateful_free_ranges;
  StatefulFreeRange nr = {meta.offset, meta.aligned_bytes};
  auto pos = std::lower_bound(fr.begin(), fr.end(), nr,
                              [](const StatefulFreeRange& a, const StatefulFreeRange& b) { return a.offset < b.offset; });
  pos = fr.insert(pos, nr);
  if (pos + 1 != fr.end() && pos->offset + pos->bytes == (pos + 1)->offset) {
    pos->bytes += (pos + 1)->bytes;
    fr.erase(pos + 1);
  }
  if (pos != fr.begin() && (pos - 1)->offset + (pos - 1)->bytes == pos->offset) {
    (pos - 1)->bytes += pos->bytes;
    fr.erase(pos);
  }
  if (!fr.empty() && fr.back().offset + fr.back().bytes == p->stateful_high_water) {
    p->stateful_high_water = fr.back().offset;
    fr.pop_back();
  }

  if (p->stateful_allocs.empty()) {
    p->stateful_high_water = 0;
    p->stateful_free_ranges.clear();
    if (!p->is_suspended) {
      for (auto& sc : p->stateful_chunks) {
        if (sc.bytes > 0) cuMemUnmap(sc.va_base, sc.bytes);
        if (sc.handle != 0) cuMemRelease(sc.handle);
      }
      p->stateful_chunks.clear();
      p->stateful_mapped_bytes = 0;
    }
  }
  return true;
}

static vcommResult_t ensureIpcHostBufLocked(vcommPool* p, size_t needed) {
  if (needed == 0) return VCOMM_SUCCESS;
  if (p->ipc_host_buf != nullptr && p->ipc_host_cap >= needed) return VCOMM_SUCCESS;
  size_t cap = alignUp(needed, VCOMM_HOST_BUF_ALIGN);
  void* new_buf = nullptr;
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  cudaThreadExchangeStreamCaptureMode(&mode);
  cudaError_t ce = cudaHostAlloc(&new_buf, cap, cudaHostAllocDefault);
  cudaThreadExchangeStreamCaptureMode(&mode);
  if (ce != cudaSuccess || !new_buf) return VCOMM_ERR_NOMEM;
  if (p->ipc_host_buf) cudaFreeHost(p->ipc_host_buf);
  p->ipc_host_buf = new_buf;
  p->ipc_host_cap = cap;
  return VCOMM_SUCCESS;
}

static vcommResult_t createIpcPhysicalChunkLocked(vcommPool* p, size_t off_bytes, size_t chunk_bytes,
                                                  IpcBackingChunk* out_chunk) {
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = p->cu_dev;
  prop.requestedHandleTypes = (CUmemAllocationHandleType)p->ipc_handle_type;
  if (p->gdr_vmm_supported) prop.allocFlags.gpuDirectRDMACapable = 1;

  size_t gran = p->granularity;
  if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
    gran = p->granularity;
  }
  chunk_bytes = alignUp(chunk_bytes, gran);

  CUmemGenericAllocationHandle h = 0;
  CUresult cr = cuMemCreate(&h, chunk_bytes, &prop, 0);
  if (cr != CUDA_SUCCESS && prop.allocFlags.gpuDirectRDMACapable) {
    prop.allocFlags.gpuDirectRDMACapable = 0;
    cr = cuMemCreate(&h, chunk_bytes, &prop, 0);
  }
  if (cr != CUDA_SUCCESS) return VCOMM_ERR_CUDA;

  CUmemAccessDesc acc = {};
  acc.location = prop.location;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CUdeviceptr va = p->ipc_va_base + off_bytes;
  if (cuMemMap(va, chunk_bytes, 0, h, 0) != CUDA_SUCCESS ||
      cuMemSetAccess(va, chunk_bytes, &acc, 1) != CUDA_SUCCESS) {
    cuMemUnmap(va, chunk_bytes);
    cuMemRelease(h);
    return VCOMM_ERR_CUDA;
  }

  IpcBackingChunk c = {};
  c.va_base = va;
  c.offset_bytes = off_bytes;
  c.bytes = chunk_bytes;
  c.handle = h;
  if (p->ipc_handle_type == VCOMM_CU_HANDLE_FABRIC) {
    if (cuMemExportToShareableHandle(c.fabric_data, h, (CUmemAllocationHandleType)p->ipc_handle_type, 0) !=
        CUDA_SUCCESS) {
      cuMemUnmap(va, chunk_bytes);
      cuMemRelease(h);
      return VCOMM_ERR_CUDA;
    }
  }
  *out_chunk = c;
  return VCOMM_SUCCESS;
}

static bool freeFromIpcOwnerLocked(vcommPool* p, void* ptr) {
  if (p->ipc_va_base == 0) return false;
  uintptr_t a = (uintptr_t)ptr;
  uintptr_t b = (uintptr_t)p->ipc_va_base;
  if (a < b || a >= b + p->ipc_va_cap) return false;
  size_t off = (size_t)(a - b);
  bool matched = false;
  size_t new_hw = 0;
  for (auto& sub : p->ipc_allocs) {
    if (sub.active && sub.slab_offset == off) {
      sub.active = false;
      matched = true;
    }
    if (sub.active && sub.slab_offset + sub.aligned_bytes > new_hw) {
      new_hw = sub.slab_offset + sub.aligned_bytes;
    }
  }
  if (!matched) return true; // Still owned by IPC slab VA range
  p->ipc_high_water = new_hw;
  if (new_hw == 0) {
    p->ipc_allocs.clear();
    if (!p->is_suspended) {
      for (auto& ic : p->ipc_chunks) {
        if (ic.bytes > 0) cuMemUnmap(ic.va_base, ic.bytes);
        if (ic.handle != 0) cuMemRelease(ic.handle);
      }
      p->ipc_chunks.clear();
    }
    p->ipc_mapped_bytes = 0;
  }
  return true;
}

static bool freeFromPeerIpcLocked(vcommPool* p, void* ptr) {
  uintptr_t a = (uintptr_t)ptr;
  for (auto it = p->peer_ipc_slabs.begin(); it != p->peer_ipc_slabs.end(); ++it) {
    if (it->peer_va_base == 0) continue;
    uintptr_t pb = (uintptr_t)it->peer_va_base;
    if (a >= pb && a < pb + it->peer_va_cap) {
      if (--it->active_sub_refs <= 0) {
        for (auto& mc : it->chunks) {
          if (mc.size_bytes > 0) cuMemUnmap(it->peer_va_base + mc.offset_bytes, mc.size_bytes);
          if (mc.imp_handle != 0) cuMemRelease(mc.imp_handle);
        }
        it->chunks.clear();
        it->imported_ranges.clear();
        cuMemAddressFree(it->peer_va_base, it->peer_va_cap);
        p->peer_ipc_slabs.erase(it);
      }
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

  // Unmap peer-imported mirror IPC slabs first (drops local mappings & imported handle refs)
  for (auto& ps : p->peer_ipc_slabs) {
    for (auto& mc : ps.chunks) {
      if (mc.size_bytes > 0) cuMemUnmap(ps.peer_va_base + mc.offset_bytes, mc.size_bytes);
      if (mc.imp_handle != 0) cuMemRelease(mc.imp_handle);
    }
    ps.chunks.clear();
  }

  // Tear down local exported IPC SuperSlab chunks
  for (auto& ic : p->ipc_chunks) {
    if (ic.bytes > 0) cuMemUnmap(ic.va_base, ic.bytes);
    if (ic.handle != 0) cuMemRelease(ic.handle);
  }
  p->ipc_chunks.clear();

  // Fast O(1) SuperSlab teardown (SCRATCH)
  for (auto& s : p->superslabs) {
    if (s.bytes > 0) cuMemUnmap(s.va_base, s.bytes);
    if (s.handle != 0) cuMemRelease(s.handle);
  }
  p->superslabs.clear();

  // Whole-pool packed STATEFUL chunk teardown (only when offloaded by pool-level decision!)
  if (p->stateful_offloaded) {
    for (auto& sc : p->stateful_chunks) {
      if (sc.bytes > 0) cuMemUnmap(sc.va_base, sc.bytes);
      if (sc.handle != 0) cuMemRelease(sc.handle);
    }
    p->stateful_chunks.clear();
  }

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

  // Whole-pool packed STATEFUL slab remap: coalesces ALL adjacent STATEFUL chunks into
  // O(1) physical SuperSlab(s) when Opt 2 is ON (and auto-shrinks if trailing objects were freed!).
  if (p->stateful_offloaded) {
    p->stateful_chunks.clear();
    size_t target = (p->stateful_high_water > 0) ? alignUp(p->stateful_high_water, p->granularity) : 0;
    if (target > 0) {
      size_t step = p->cfg.enable_opt_superslab_vmm ? p->cfg.max_superslab_bytes : p->granularity;
      for (size_t off = 0; off < target; off += step) {
        size_t chunk_bytes = std::min(step, target - off);
        CUmemGenericAllocationHandle h = 0;
        if (cuMemCreate(&h, chunk_bytes, &prop, 0) != CUDA_SUCCESS) return VCOMM_ERR_CUDA;
        CUdeviceptr va = p->stateful_va_base + off;
        if (cuMemMap(va, chunk_bytes, 0, h, 0) != CUDA_SUCCESS ||
            cuMemSetAccess(va, chunk_bytes, &acc, 1) != CUDA_SUCCESS) {
          cuMemUnmap(va, chunk_bytes);
          cuMemRelease(h);
          return VCOMM_ERR_CUDA;
        }
        p->stateful_chunks.push_back({va, chunk_bytes, h});
      }
    }
    p->stateful_mapped_bytes = target;
  }

  // Exported IPC SuperSlab remap: coalesces ALL local P2P/PXN chunks into O(1) physical
  // SuperSlab handle(s) when Opt 2 is ON; when Opt 2 is OFF (Layer-1 baseline), recreates
  // 1 physical VMM handle per active sub-allocation (matching cold-init per-buffer VMM).
  if (p->ipc_high_water > 0 && p->ipc_va_base != 0) {
    p->ipc_chunks.clear();
    if (!p->cfg.enable_opt_superslab_vmm && !p->ipc_allocs.empty()) {
      size_t max_end = 0;
      for (const auto& sub : p->ipc_allocs) {
        if (!sub.active) continue;
        size_t c_off = (sub.slab_offset / p->granularity) * p->granularity;
        size_t c_end = alignUp(sub.slab_offset + sub.aligned_bytes, p->granularity);
        if (c_off < max_end) c_off = max_end;
        if (c_end <= c_off) continue;
        IpcBackingChunk ic = {};
        vcommResult_t rc = createIpcPhysicalChunkLocked(p, c_off, c_end - c_off, &ic);
        if (rc != VCOMM_SUCCESS) return rc;
        p->ipc_chunks.push_back(ic);
        max_end = c_end;
      }
      p->ipc_mapped_bytes = max_end;
    } else {
      size_t target = alignUp(p->ipc_high_water, p->granularity);
      size_t step = p->cfg.enable_opt_superslab_vmm ? p->cfg.max_superslab_bytes : p->granularity;
      size_t cur = 0;
      while (cur < target) {
        size_t want = std::min(step, target - cur);
        IpcBackingChunk ic = {};
        vcommResult_t rc = createIpcPhysicalChunkLocked(p, cur, want, &ic);
        if (rc != VCOMM_SUCCESS) return rc;
        p->ipc_chunks.push_back(ic);
        cur += ic.bytes;
      }
      p->ipc_mapped_bytes = cur;
    }
  }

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
  // Opt 1: Whole-pool packed STATEFUL slab (env: VCOMM_POOL_OPT_CTRL_COMPACT; aliases: OPT_COMPACT / OPT_ARENA)
  if (getenv("VCOMM_POOL_OPT_CTRL_COMPACT")) {
    cfg->enable_opt_ctrl_compaction = readEnvInt("VCOMM_POOL_OPT_CTRL_COMPACT", 1);
  } else if (getenv("VCOMM_POOL_OPT_COMPACT")) {
    cfg->enable_opt_ctrl_compaction = readEnvInt("VCOMM_POOL_OPT_COMPACT", 1);
  } else {
    cfg->enable_opt_ctrl_compaction = readEnvInt("VCOMM_POOL_OPT_ARENA", 1);
  }
  cfg->enable_opt_superslab_vmm = readEnvInt("VCOMM_POOL_OPT_SUPERSLAB", 1);
  cfg->enable_opt_umbrella_mr = readEnvInt("VCOMM_POOL_OPT_UMBRELLA", 1);
  cfg->enable_opt_parallel_batch = readEnvInt("VCOMM_POOL_OPT_BATCH", 1);

  cfg->stateful_va_cap_bytes = VCOMM_DEFAULT_STATEFUL_VA_CAP;
  // Default 0 = offload every pool's packed STATEFUL slab by live high-water mark (0 B sleep residual!).
  // Set VCOMM_POOL_STATEFUL_RESIDENT_MB=2 (etc.) to keep small STATEFUL pools <= N MiB resident (0 B PCIe).
  int res_mb = readEnvInt("VCOMM_POOL_STATEFUL_RESIDENT_MB", 0);
  cfg->stateful_resident_threshold_bytes = (res_mb > 0) ? ((size_t)res_mb << 20) : 0;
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
  if (p->cfg.stateful_va_cap_bytes == 0) p->cfg.stateful_va_cap_bytes = VCOMM_DEFAULT_STATEFUL_VA_CAP;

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

  if (p->cfg.enable_opt_parallel_batch != 0) {
    g_worker_pool.ensureStarted();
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

    for (auto& s : pool->superslabs) {
      if (s.bytes > 0) cuMemUnmap(s.va_base, s.bytes);
      if (s.handle != 0) cuMemRelease(s.handle);
    }
    pool->superslabs.clear();

    for (auto& ent : pool->allocs) {
      if (ent->cpu_backup) {
        cudaFreeHost(ent->cpu_backup);
        ent->cpu_backup = nullptr;
        ent->cpu_backup_bytes = 0;
        ent->cpu_backup_cap = 0;
        ent->cpu_backup_valid = false;
      }
      if (ent->active && !ent->covered_by_superslab && ent->handle != 0) {
        cuMemUnmap((CUdeviceptr)ent->ptr, ent->aligned_size);
        cuMemRelease(ent->handle);
      }
      if (!ent->from_va_slab && ent->ptr) {
        cuMemAddressFree((CUdeviceptr)ent->ptr, ent->aligned_size);
      }
    }
    pool->allocs.clear();

    for (auto& sc : pool->stateful_chunks) {
      if (sc.bytes > 0) cuMemUnmap(sc.va_base, sc.bytes);
      if (sc.handle != 0) cuMemRelease(sc.handle);
    }
    pool->stateful_chunks.clear();
    pool->stateful_allocs.clear();
    pool->stateful_free_ranges.clear();
    pool->stateful_mapped_bytes = 0;
    pool->stateful_high_water = 0;
    pool->stateful_used_aligned_bytes = 0;
    pool->stateful_used_payload_bytes = 0;
    if (pool->stateful_host_buf) {
      cudaFreeHost(pool->stateful_host_buf);
      pool->stateful_host_buf = nullptr;
      pool->stateful_host_cap = 0;
    }
    if (pool->stateful_va_base != 0) {
      cuMemAddressFree(pool->stateful_va_base, pool->stateful_va_cap);
      pool->stateful_va_base = 0;
    }

    for (auto& ps : pool->peer_ipc_slabs) {
      for (auto& mc : ps.chunks) {
        if (mc.size_bytes > 0) cuMemUnmap(ps.peer_va_base + mc.offset_bytes, mc.size_bytes);
        if (mc.imp_handle != 0) cuMemRelease(mc.imp_handle);
      }
      ps.chunks.clear();
      ps.imported_ranges.clear();
      if (ps.peer_va_base != 0) cuMemAddressFree(ps.peer_va_base, ps.peer_va_cap);
    }
    pool->peer_ipc_slabs.clear();

    for (auto& ic : pool->ipc_chunks) {
      if (ic.bytes > 0) cuMemUnmap(ic.va_base, ic.bytes);
      if (ic.handle != 0) cuMemRelease(ic.handle);
    }
    pool->ipc_chunks.clear();
    pool->ipc_allocs.clear();
    pool->ipc_mapped_bytes = 0;
    pool->ipc_high_water = 0;
    if (pool->ipc_host_buf) {
      cudaFreeHost(pool->ipc_host_buf);
      pool->ipc_host_buf = nullptr;
      pool->ipc_host_cap = 0;
    }
    if (pool->ipc_va_base != 0) {
      cuMemAddressFree(pool->ipc_va_base, pool->ipc_va_cap);
      pool->ipc_va_base = 0;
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

  // Opt 1: Whole-pool packed STATEFUL chunk slab — NO per-object size cliff!
  // ALL local non-shareable STATEFUL objects (64 B, 4 KB, 300 KB, or 10 MiB) pack densely
  // into this pool's contiguous `stateful_va_base` chunks (256B aligned, free-range reuse).
  // Offload vs resident decision happens at the WHOLE-POOL level during Suspend!
  const bool eligible_stateful_pack =
      (pool->cfg.enable_opt_ctrl_compaction != 0) &&
      ((alloc_flags & VCOMM_ALLOC_STATEFUL) != 0) &&
      ((alloc_flags & (VCOMM_ALLOC_SCRATCH | VCOMM_ALLOC_SYMMETRIC | VCOMM_ALLOC_IPC_EXPORTABLE)) == 0) &&
      (out_handle == nullptr);
  if (eligible_stateful_pack) {
    void* sptr = nullptr;
    size_t saligned = 0;
    if (allocFromStatefulPoolLocked(pool, requested_bytes, &sptr, &saligned) == VCOMM_SUCCESS && sptr != nullptr) {
      *out_ptr = sptr;
      if (out_aligned_bytes) *out_aligned_bytes = saligned;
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
  if (freeFromStatefulPoolLocked(pool, ptr)) return VCOMM_SUCCESS;
  if (freeFromIpcOwnerLocked(pool, ptr)) return VCOMM_SUCCESS;
  if (freeFromPeerIpcLocked(pool, ptr)) return VCOMM_SUCCESS;
  for (auto it = pool->allocs.begin(); it != pool->allocs.end(); ++it) {
    if ((*it)->ptr == ptr) {
      AllocEntry* ent = it->get();
      if (ent->cpu_backup) {
        cudaFreeHost(ent->cpu_backup);
        ent->cpu_backup = nullptr;
        ent->cpu_backup_bytes = 0;
        ent->cpu_backup_cap = 0;
        ent->cpu_backup_valid = false;
      }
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
  if (pool->ipc_va_base != 0 && (uintptr_t)ptr >= (uintptr_t)pool->ipc_va_base &&
      (uintptr_t)ptr < (uintptr_t)pool->ipc_va_base + pool->ipc_va_cap) {
    return VCOMM_SUCCESS;
  }
  for (auto& ent : pool->allocs) {
    if (ent->ptr == ptr) {
      ent->ipc_exported = true;
      return VCOMM_SUCCESS;
    }
  }
  return VCOMM_NOT_MANAGED;
}

vcommResult_t vcommPoolAllocIpc(vcommPool_t pool, size_t total_bytes, size_t stateful_prefix_bytes,
                                int handle_type, void** out_ptr,
                                CUmemGenericAllocationHandle* out_chunk_handle,
                                void* out_fabric_handle_64b, uint64_t* out_ipc_tag) {
  if (!pool || total_bytes == 0 || !out_ptr) return VCOMM_ERR_INVALID;
  if (cudaSetDevice(pool->cfg.cuda_dev) != cudaSuccess) return VCOMM_ERR_CUDA;

  std::lock_guard<std::mutex> lk(pool->mtx);
  if (pool->is_suspended) return VCOMM_ERR_STATE;

  if (pool->ipc_va_base == 0) {
    CUdeviceptr base = 0;
    if (cuMemAddressReserve(&base, VCOMM_IPC_SLAB_CAP, VCOMM_IPC_SLAB_CAP, 0, 0) != CUDA_SUCCESS || base == 0) {
      return VCOMM_ERR_CUDA;
    }
    pool->ipc_va_base = base;
    pool->ipc_va_cap = VCOMM_IPC_SLAB_CAP;
    pool->ipc_handle_type = handle_type;
  } else if (pool->ipc_handle_type != handle_type) {
    return VCOMM_ERR_INVALID;
  }

  const bool use_compact = (pool->cfg.enable_opt_ctrl_compaction != 0);
  const bool use_superslab = (pool->cfg.enable_opt_superslab_vmm != 0);
  size_t sub_align = use_compact ? VCOMM_IPC_SUB_ALIGN : pool->granularity;
  size_t aligned_req = alignUp(total_bytes, sub_align);
  if (stateful_prefix_bytes > total_bytes) stateful_prefix_bytes = total_bytes;

  size_t alloc_off = alignUp(pool->ipc_high_water, sub_align);
  IpcBackingChunk chosen = {};
  bool found_chunk = false;

  // Reuse current tail chunk if this sub-allocation fits wholly inside it (zero extra cuMemCreate!)
  if (use_superslab && !pool->ipc_chunks.empty()) {
    const IpcBackingChunk& tail = pool->ipc_chunks.back();
    if (alloc_off >= tail.offset_bytes && alloc_off + aligned_req <= tail.offset_bytes + tail.bytes) {
      chosen = tail;
      found_chunk = true;
    }
  }

  if (!found_chunk) {
    alloc_off = pool->ipc_mapped_bytes;
    size_t min_chunk = alignUp(aligned_req, pool->granularity);
    size_t want_chunk = use_superslab ? std::max<size_t>(VCOMM_IPC_INIT_CHUNK, min_chunk) : min_chunk;
    if (alloc_off + want_chunk > pool->ipc_va_cap) return VCOMM_ERR_NOMEM;
    vcommResult_t rc = createIpcPhysicalChunkLocked(pool, alloc_off, want_chunk, &chosen);
    if (rc != VCOMM_SUCCESS) return rc;
    pool->ipc_chunks.push_back(chosen);
    pool->ipc_mapped_bytes = alloc_off + chosen.bytes;
  }

  pool->ipc_high_water = alloc_off + aligned_req;
  IpcSubAlloc sub = {};
  sub.slab_offset = alloc_off;
  sub.aligned_bytes = aligned_req;
  sub.total_bytes = total_bytes;
  sub.stateful_prefix_bytes = stateful_prefix_bytes;
  sub.active = true;
  pool->ipc_allocs.push_back(sub);

  *out_ptr = (void*)(pool->ipc_va_base + alloc_off);
  if (out_chunk_handle) *out_chunk_handle = chosen.handle;
  if (out_fabric_handle_64b && handle_type == VCOMM_CU_HANDLE_FABRIC) {
    memcpy(out_fabric_handle_64b, chosen.fabric_data, 64);
  }
  if (out_ipc_tag) {
    uint64_t off_mb = chosen.offset_bytes >> 20;
    uint64_t sz_mb = chosen.bytes >> 20;
    *out_ipc_tag = (VCOMM_IPC_TAG_MAGIC << 48) | ((off_mb & 0xFFFFFFULL) << 24) | (sz_mb & 0xFFFFFFULL);
  }
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolLookupSamePidIpcChunk(const void* owner_ptr, uint64_t* out_owner_slab_base,
                                             size_t* out_sub_offset, size_t* out_chunk_offset,
                                             size_t* out_chunk_bytes,
                                             CUmemGenericAllocationHandle* out_retained_handle) {
  if (!owner_ptr) return VCOMM_ERR_INVALID;
  uintptr_t a = (uintptr_t)owner_ptr;
  std::lock_guard<std::mutex> lk(g_registry_mtx);
  for (vcommPool* p : g_all_pools) {
    std::lock_guard<std::mutex> plk(p->mtx);
    if (p->ipc_va_base == 0) continue;
    uintptr_t ib = (uintptr_t)p->ipc_va_base;
    if (a < ib || a >= ib + p->ipc_va_cap) continue;
    size_t sub_off = (size_t)(a - ib);
    for (const auto& ic : p->ipc_chunks) {
      if (sub_off >= ic.offset_bytes && sub_off < ic.offset_bytes + ic.bytes) {
        if (out_retained_handle) {
          CUmemGenericAllocationHandle rh = 0;
          if (cuMemRetainAllocationHandle(&rh, (void*)ic.va_base) != CUDA_SUCCESS) return VCOMM_ERR_CUDA;
          *out_retained_handle = rh;
        }
        if (out_owner_slab_base) *out_owner_slab_base = (uint64_t)p->ipc_va_base;
        if (out_sub_offset) *out_sub_offset = sub_off;
        if (out_chunk_offset) *out_chunk_offset = ic.offset_bytes;
        if (out_chunk_bytes) *out_chunk_bytes = ic.bytes;
        return VCOMM_SUCCESS;
      }
    }
  }
  return VCOMM_NOT_MANAGED;
}

vcommResult_t vcommPoolPreparePeerIpcImport(vcommPool_t pool, int peer_rank, const void* owner_ptr,
                                            uint64_t ipc_tag, void** out_dev_ptr, int* out_need_import,
                                            uint64_t* out_owner_slab_base, size_t* out_sub_offset,
                                            size_t* out_chunk_offset, size_t* out_chunk_bytes) {
  if (!pool || !owner_ptr || !out_dev_ptr || !out_need_import) return VCOMM_ERR_INVALID;
  if ((ipc_tag >> 48) != VCOMM_IPC_TAG_MAGIC) return VCOMM_NOT_MANAGED;

  uint64_t owner_slab_base = (uint64_t)((uintptr_t)owner_ptr & ~(VCOMM_IPC_SLAB_CAP - 1ULL));
  size_t sub_offset = (size_t)((uintptr_t)owner_ptr - (uintptr_t)owner_slab_base);
  size_t chunk_offset = (size_t)((ipc_tag >> 24) & 0xFFFFFFULL) << 20;
  size_t chunk_bytes = (size_t)(ipc_tag & 0xFFFFFFULL) << 20;
  if (chunk_bytes == 0 || sub_offset < chunk_offset || sub_offset >= chunk_offset + chunk_bytes) {
    return VCOMM_ERR_INVALID;
  }

  std::lock_guard<std::mutex> lk(pool->mtx);
  PeerIpcSlab* ps = nullptr;
  for (auto& s : pool->peer_ipc_slabs) {
    if (s.peer_rank == peer_rank && s.owner_slab_base == owner_slab_base) {
      ps = &s;
      break;
    }
  }
  if (!ps) {
    CUdeviceptr pbase = 0;
    size_t align = std::max<size_t>(pool->granularity, 2ULL << 20);
    if (cuMemAddressReserve(&pbase, VCOMM_IPC_SLAB_CAP, align, 0, 0) != CUDA_SUCCESS || pbase == 0) {
      return VCOMM_ERR_CUDA;
    }
    PeerIpcSlab ns = {};
    ns.peer_rank = peer_rank;
    ns.owner_slab_base = owner_slab_base;
    ns.peer_va_base = pbase;
    ns.peer_va_cap = VCOMM_IPC_SLAB_CAP;
    pool->peer_ipc_slabs.push_back(std::move(ns));
    ps = &pool->peer_ipc_slabs.back();
  }

  if (out_owner_slab_base) *out_owner_slab_base = owner_slab_base;
  if (out_sub_offset) *out_sub_offset = sub_offset;
  if (out_chunk_offset) *out_chunk_offset = chunk_offset;
  if (out_chunk_bytes) *out_chunk_bytes = chunk_bytes;

  bool range_recorded = false;
  for (const auto& ir : ps->imported_ranges) {
    if (ir.offset_bytes == chunk_offset && ir.size_bytes == chunk_bytes) {
      range_recorded = true;
      break;
    }
  }
  if (!range_recorded) {
    ps->imported_ranges.push_back({chunk_offset, chunk_bytes});
  }

  for (const auto& mc : ps->chunks) {
    if (sub_offset >= mc.offset_bytes && sub_offset < mc.offset_bytes + mc.size_bytes) {
      ps->active_sub_refs++;
      *out_dev_ptr = (void*)(ps->peer_va_base + sub_offset);
      *out_need_import = 0;
      return VCOMM_SUCCESS;
    }
  }

  *out_dev_ptr = nullptr;
  *out_need_import = 1;
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolBindPeerIpcChunk(vcommPool_t pool, int peer_rank, uint64_t owner_slab_base,
                                        size_t sub_offset, size_t chunk_offset, size_t chunk_bytes,
                                        CUmemGenericAllocationHandle imported_handle, void** out_dev_ptr) {
  if (!pool || imported_handle == 0 || chunk_bytes == 0 || !out_dev_ptr) return VCOMM_ERR_INVALID;
  if (cudaSetDevice(pool->cfg.cuda_dev) != cudaSuccess) return VCOMM_ERR_CUDA;

  std::lock_guard<std::mutex> lk(pool->mtx);
  PeerIpcSlab* ps = nullptr;
  for (auto& s : pool->peer_ipc_slabs) {
    if (s.peer_rank == peer_rank && s.owner_slab_base == owner_slab_base) {
      ps = &s;
      break;
    }
  }
  if (!ps || chunk_offset + chunk_bytes > ps->peer_va_cap) return VCOMM_ERR_STATE;

  CUdeviceptr map_va = ps->peer_va_base + chunk_offset;
  CUmemAccessDesc acc = {};
  acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc.location.id = pool->cu_dev;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (cuMemMap(map_va, chunk_bytes, 0, imported_handle, 0) != CUDA_SUCCESS ||
      cuMemSetAccess(map_va, chunk_bytes, &acc, 1) != CUDA_SUCCESS) {
    cuMemUnmap(map_va, chunk_bytes);
    return VCOMM_ERR_CUDA;
  }

  ps->chunks.push_back({chunk_offset, chunk_bytes, imported_handle});
  ps->active_sub_refs++;
  *out_dev_ptr = (void*)(ps->peer_va_base + sub_offset);
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolGetIpcExportHeader(vcommPool_t pool, vcommIpcExportHeader_t* out_hdr) {
  if (!pool || !out_hdr) return VCOMM_ERR_INVALID;
  std::lock_guard<std::mutex> lk(pool->mtx);
  memset(out_hdr, 0, sizeof(*out_hdr));
  if (pool->ipc_va_base != 0 && pool->ipc_mapped_bytes > 0 && !pool->ipc_chunks.empty()) {
    out_hdr->owner_slab_base = (uint64_t)pool->ipc_va_base;
    out_hdr->total_mapped_bytes = (uint64_t)pool->ipc_mapped_bytes;
    out_hdr->handle_type = pool->ipc_handle_type;
    out_hdr->num_chunks = (int32_t)pool->ipc_chunks.size();
  }
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolGetIpcExportChunks(vcommPool_t pool, vcommIpcExportChunk_t* out_chunks, int max_chunks) {
  if (!pool || (max_chunks > 0 && !out_chunks)) return VCOMM_ERR_INVALID;
  std::lock_guard<std::mutex> lk(pool->mtx);
  int n = std::min<int>((int)pool->ipc_chunks.size(), max_chunks);
  for (int i = 0; i < n; i++) {
    memset(&out_chunks[i], 0, sizeof(out_chunks[i]));
    out_chunks[i].offset_bytes = pool->ipc_chunks[i].offset_bytes;
    out_chunks[i].size_bytes = pool->ipc_chunks[i].bytes;
    out_chunks[i].raw_handle = (uint64_t)pool->ipc_chunks[i].handle;
    memcpy(out_chunks[i].fabric_data, pool->ipc_chunks[i].fabric_data, 64);
  }
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolGetPeerIpcImportCount(vcommPool_t pool, int* out_count) {
  if (!pool || !out_count) return VCOMM_ERR_INVALID;
  std::lock_guard<std::mutex> lk(pool->mtx);
  *out_count = pool->cfg.enable_offload ? (int)pool->peer_ipc_slabs.size() : 0;
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolGetPeerIpcImportReqs(vcommPool_t pool, vcommPeerIpcImportReq_t* out_reqs, int max_reqs) {
  if (!pool || (max_reqs > 0 && !out_reqs)) return VCOMM_ERR_INVALID;
  std::lock_guard<std::mutex> lk(pool->mtx);
  int n = std::min<int>((int)pool->peer_ipc_slabs.size(), max_reqs);
  for (int i = 0; i < n; i++) {
    out_reqs[i].peer_rank = pool->peer_ipc_slabs[i].peer_rank;
    out_reqs[i].reserved = 0;
    out_reqs[i].owner_slab_base = pool->peer_ipc_slabs[i].owner_slab_base;
    out_reqs[i].peer_va_base = pool->peer_ipc_slabs[i].peer_va_base;
  }
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolRemapPeerIpcChunk(vcommPool_t pool, int peer_rank, uint64_t owner_slab_base,
                                         size_t chunk_offset, size_t chunk_bytes,
                                         CUmemGenericAllocationHandle imported_handle) {
  if (!pool || imported_handle == 0 || chunk_bytes == 0) return VCOMM_ERR_INVALID;
  if (cudaSetDevice(pool->cfg.cuda_dev) != cudaSuccess) return VCOMM_ERR_CUDA;

  std::lock_guard<std::mutex> lk(pool->mtx);
  for (auto& ps : pool->peer_ipc_slabs) {
    if (ps.peer_rank == peer_rank && ps.owner_slab_base == owner_slab_base) {
      if (chunk_offset + chunk_bytes > ps.peer_va_cap) return VCOMM_ERR_INVALID;
      CUdeviceptr map_va = ps.peer_va_base + chunk_offset;
      CUmemAccessDesc acc = {};
      acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      acc.location.id = pool->cu_dev;
      acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      if (cuMemMap(map_va, chunk_bytes, 0, imported_handle, 0) != CUDA_SUCCESS ||
          cuMemSetAccess(map_va, chunk_bytes, &acc, 1) != CUDA_SUCCESS) {
        cuMemUnmap(map_va, chunk_bytes);
        return VCOMM_ERR_CUDA;
      }
      ps.chunks.push_back({chunk_offset, chunk_bytes, imported_handle});
      return VCOMM_SUCCESS;
    }
  }
  return VCOMM_NOT_MANAGED;
}

int vcommPoolDoesPeerSlabUseChunk(vcommPool_t pool, int peer_rank, uint64_t owner_slab_base,
                                  size_t chunk_offset, size_t chunk_bytes) {
  if (!pool || chunk_bytes == 0) return 0;
  std::lock_guard<std::mutex> lk(pool->mtx);
  for (const auto& ps : pool->peer_ipc_slabs) {
    if (ps.peer_rank == peer_rank && ps.owner_slab_base == owner_slab_base) {
      if (ps.imported_ranges.empty()) return 1;
      size_t c_end = chunk_offset + chunk_bytes;
      for (const auto& ir : ps.imported_ranges) {
        size_t r_end = ir.offset_bytes + ir.size_bytes;
        if (chunk_offset < r_end && c_end > ir.offset_bytes) {
          return 1;
        }
      }
      return 0;
    }
  }
  return 0;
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
vcommResult_t vcommPoolSuspendBatch(vcommPool_t* in_pools, int in_n_pools) {
  if (in_n_pools <= 0 || !in_pools) return VCOMM_SUCCESS;
  std::vector<vcommPool_t> uniq_pools;
  uniq_pools.reserve((size_t)in_n_pools);
  for (int k = 0; k < in_n_pools; k++) {
    vcommPool_t p = in_pools[k];
    if (!p) continue;
    std::lock_guard<std::mutex> lk(p->mtx);
    if (p->is_suspended) continue;
    if (std::find(uniq_pools.begin(), uniq_pools.end(), p) == uniq_pools.end()) {
      uniq_pools.push_back(p);
    }
  }
  if (uniq_pools.empty()) return VCOMM_SUCCESS;
  vcommPool_t* pools = uniq_pools.data();
  int n_pools = (int)uniq_pools.size();
  int cuda_dev = pools[0]->cfg.cuda_dev;
  if (!pools[0]->cfg.enable_offload) return VCOMM_SUCCESS;

  auto t_all0 = Clock::now();
  if (cudaSetDevice(cuda_dev) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
    return VCOMM_ERR_CUDA;
  }

  const bool use_compact = (pools[0]->cfg.enable_opt_ctrl_compaction != 0);
  const bool use_overlap = (pools[0]->cfg.enable_opt_umbrella_mr != 0);

  // Decide per-pool whether the packed STATEFUL slab should be offloaded or kept resident,
  // compute IPC SuperSlab header-only backup offsets, and check if any backup DMA is needed.
  auto t_pack0 = Clock::now();
  const bool use_parallel = (pools[0]->cfg.enable_opt_parallel_batch != 0) && (n_pools > 1);
  std::atomic<int> state_err{0};
  std::atomic<int> any_backup_flag{0};
  auto prepOnePool = [&](int k) {
    vcommPool* p = pools[k];
    std::lock_guard<std::mutex> lk(p->mtx);
    if (p->is_suspended) {
      state_err.store(1, std::memory_order_relaxed);
      return;
    }
    p->stateful_offloaded = shouldOffloadStatefulLocked(p);
    p->stateful_backup_bytes = 0;
    if (p->stateful_offloaded && p->stateful_high_water > 0) {
      any_backup_flag.store(1, std::memory_order_relaxed);
    }

    size_t ipc_off = 0;
    for (auto& sub : p->ipc_allocs) {
      if (!sub.active) {
        sub.backup_bytes = 0;
        continue;
      }
      sub.backup_bytes = use_compact ? std::min(sub.stateful_prefix_bytes, sub.aligned_bytes) : sub.aligned_bytes;
      sub.host_buf_offset = ipc_off;
      ipc_off += sub.backup_bytes;
    }
    p->ipc_backup_bytes = ipc_off;
    if (p->ipc_backup_bytes > 0) {
      any_backup_flag.store(1, std::memory_order_relaxed);
    }

    for (const auto& ent : p->allocs) {
      if (ent->active && (ent->flags & VCOMM_ALLOC_STATEFUL)) {
        any_backup_flag.store(1, std::memory_order_relaxed);
        break;
      }
    }
  };
  if (use_parallel) {
    int nw = std::min<int>(n_pools, PersistentWorkerPool::kMaxWorkers);
    g_worker_pool.run(-1, nw, [&](int w, int n_w) {
      for (int k = w; k < n_pools; k += n_w) prepOnePool(k);
    });
  } else {
    for (int k = 0; k < n_pools; k++) prepOnePool(k);
  }
  if (state_err.load(std::memory_order_relaxed) != 0) return VCOMM_ERR_STATE;
  bool has_any_backup = (any_backup_flag.load(std::memory_order_relaxed) != 0);
  uint64_t susp_d2h_ops = 0;

  auto enqueueAsyncBackup = [&](cudaStream_t stream, bool* out_sync) -> vcommResult_t {
    for (int k = 0; k < n_pools; k++) {
      vcommPool* p = pools[k];
      std::lock_guard<std::mutex> lk(p->mtx);
      // 1. Whole-pool packed STATEFUL slab: 1 single contiguous D2H DMA up to live high-water mark!
      if (p->stateful_offloaded && p->stateful_high_water > 0) {
        vcommResult_t rc = ensureStatefulHostBufLocked(p, p->stateful_high_water);
        if (rc != VCOMM_SUCCESS) return rc;
        if (cudaMemcpyAsync(p->stateful_host_buf, (void*)p->stateful_va_base, p->stateful_high_water,
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
          return VCOMM_ERR_CUDA;
        }
        p->stateful_backup_bytes = p->stateful_high_water;
        susp_d2h_ops++;
        *out_sync = true;
      }
      // 2. Exported IPC SuperSlab header-only backup (merges adjacent 4 KiB ncclSendMem headers into 1 DMA!)
      if (p->ipc_backup_bytes > 0 && p->ipc_va_base != 0) {
        vcommResult_t rc = ensureIpcHostBufLocked(p, p->ipc_backup_bytes);
        if (rc != VCOMM_SUCCESS) return rc;
        size_t i = 0;
        while (i < p->ipc_allocs.size()) {
          const auto& s0 = p->ipc_allocs[i];
          if (!s0.active || s0.backup_bytes == 0) {
            i++;
            continue;
          }
          size_t gpu_off = s0.slab_offset;
          size_t host_off = s0.host_buf_offset;
          size_t copy_len = s0.backup_bytes;
          size_t j = i + 1;
          while (j < p->ipc_allocs.size()) {
            const auto& sj = p->ipc_allocs[j];
            if (!sj.active || sj.backup_bytes == 0) {
              j++;
              continue;
            }
            if (sj.slab_offset == gpu_off + copy_len && sj.host_buf_offset == host_off + copy_len) {
              copy_len += sj.backup_bytes;
              j++;
            } else {
              break;
            }
          }
          if (cudaMemcpyAsync((char*)p->ipc_host_buf + host_off, (const void*)(p->ipc_va_base + gpu_off), copy_len,
                              cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return VCOMM_ERR_CUDA;
          }
          susp_d2h_ops++;
          *out_sync = true;
          i = j;
        }
      }
      // 3. Any standalone STATEFUL allocations
      for (auto& ent : p->allocs) {
        if (!ent->active || !(ent->flags & VCOMM_ALLOC_STATEFUL)) continue;
        size_t copy_bytes = ent->payload_size;
        if (!ent->cpu_backup || ent->cpu_backup_cap < copy_bytes) {
          if (ent->cpu_backup) {
            cudaFreeHost(ent->cpu_backup);
            ent->cpu_backup = nullptr;
            ent->cpu_backup_cap = 0;
          }
          if (cudaHostAlloc(&ent->cpu_backup, copy_bytes, cudaHostAllocDefault) != cudaSuccess) {
            return VCOMM_ERR_NOMEM;
          }
          ent->cpu_backup_cap = copy_bytes;
        }
        ent->cpu_backup_bytes = copy_bytes;
        ent->cpu_backup_valid = true;
        if (cudaMemcpyAsync(ent->cpu_backup, ent->ptr, copy_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
          return VCOMM_ERR_CUDA;
        }
        susp_d2h_ops++;
        *out_sync = true;
      }
    }
    return VCOMM_SUCCESS;
  };

  // When Opt 1 + Opt 3 (Overlap) are active, enqueue contiguous async STATEFUL D2H DMA FIRST
  // so it runs on GPU concurrently with CPU NIC Local_Inv + leaf MR deregistration!
  bool backup_pending_sync = false;
  cudaStream_t scrub_stream = nullptr;
  if (has_any_backup && use_compact && use_overlap) {
    vcommResult_t rc = getScrubStream(cuda_dev).get(cuda_dev, &scrub_stream);
    if (rc != VCOMM_SUCCESS) return rc;
    rc = enqueueAsyncBackup(scrub_stream, &backup_pending_sync);
    if (rc != VCOMM_SUCCESS) return rc;
  }

  // Stage 1: NIC Hardware Fencing (1.48 us Local_Inv) + leaf dma-buf MR Unpinning
  auto t_mr0 = Clock::now();
  for (int k = 0; k < n_pools; k++) {
    std::lock_guard<std::mutex> lk(pools[k]->mtx);
    vcommResult_t rc = suspendPoolMrLayerLocked(pools[k]);
    if (rc != VCOMM_SUCCESS) return rc;
  }
  auto t_mr1 = Clock::now();

  // Stage 2: Complete STATEFUL Backup (no-op 0 B PCIe if all pools skipped offload via resident threshold!)
  auto t_pack_start = (has_any_backup && use_compact && use_overlap) ? t_pack0 : Clock::now();
  if (!has_any_backup) {
    // 0-byte PCIe path (either no STATEFUL data or all pools <= stateful_resident_threshold_bytes)
  } else if (use_compact && use_overlap) {
    if (backup_pending_sync && cudaStreamSynchronize(scrub_stream) != cudaSuccess) return VCOMM_ERR_CUDA;
  } else if (use_compact) {
    vcommResult_t rc = getScrubStream(cuda_dev).get(cuda_dev, &scrub_stream);
    if (rc != VCOMM_SUCCESS) return rc;
    bool need_sync = false;
    rc = enqueueAsyncBackup(scrub_stream, &need_sync);
    if (rc != VCOMM_SUCCESS) return rc;
    if (need_sync && cudaStreamSynchronize(scrub_stream) != cudaSuccess) return VCOMM_ERR_CUDA;
  } else {
    // Naive baseline (Opt 1 OFF): per-entry cudaHostAlloc + full 2MB-padded synchronous cudaMemcpy!
    for (int k = 0; k < n_pools; k++) {
      vcommPool* p = pools[k];
      std::lock_guard<std::mutex> lk(p->mtx);
      if (p->ipc_backup_bytes > 0 && p->ipc_va_base != 0) {
        vcommResult_t rc = ensureIpcHostBufLocked(p, p->ipc_backup_bytes);
        if (rc != VCOMM_SUCCESS) return rc;
        for (const auto& sub : p->ipc_allocs) {
          if (!sub.active || sub.backup_bytes == 0) continue;
          if (cudaMemcpy((char*)p->ipc_host_buf + sub.host_buf_offset, (const void*)(p->ipc_va_base + sub.slab_offset),
                         sub.backup_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            return VCOMM_ERR_CUDA;
          }
        }
      }
      for (auto& ent : p->allocs) {
        if (!ent->active || !(ent->flags & VCOMM_ALLOC_STATEFUL)) continue;
        if (!ent->cpu_backup || ent->cpu_backup_cap < ent->aligned_size) {
          if (ent->cpu_backup) {
            cudaFreeHost(ent->cpu_backup);
            ent->cpu_backup = nullptr;
            ent->cpu_backup_cap = 0;
          }
          if (cudaHostAlloc(&ent->cpu_backup, ent->aligned_size, cudaHostAllocDefault) != cudaSuccess) {
            return VCOMM_ERR_NOMEM;
          }
          ent->cpu_backup_cap = ent->aligned_size;
        }
        ent->cpu_backup_bytes = ent->aligned_size;
        ent->cpu_backup_valid = true;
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
  g_last_susp_d2h_ops.store(susp_d2h_ops, std::memory_order_relaxed);
  for (int k = 0; k < n_pools; k++) {
    pools[k]->stats.last_susp_fence_dereg_us = fence_dereg_us;
    pools[k]->stats.last_susp_pack_us = pack_us;
    pools[k]->stats.last_susp_vmm_unmap_us = vmm_us;
    pools[k]->stats.last_susp_total_us = tot_us;
  }
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolResumeBatch(vcommPool_t* in_pools, int in_n_pools) {
  if (in_n_pools <= 0 || !in_pools) return VCOMM_SUCCESS;
  std::vector<vcommPool_t> uniq_pools;
  uniq_pools.reserve((size_t)in_n_pools);
  for (int k = 0; k < in_n_pools; k++) {
    vcommPool_t p = in_pools[k];
    if (!p) continue;
    std::lock_guard<std::mutex> lk(p->mtx);
    if (!p->is_suspended) continue;
    if (std::find(uniq_pools.begin(), uniq_pools.end(), p) == uniq_pools.end()) {
      uniq_pools.push_back(p);
    }
  }
  if (uniq_pools.empty()) return VCOMM_SUCCESS;
  vcommPool_t* pools = uniq_pools.data();
  int n_pools = (int)uniq_pools.size();
  int cuda_dev = pools[0]->cfg.cuda_dev;
  if (!pools[0]->cfg.enable_offload) return VCOMM_SUCCESS;

  auto t_all0 = Clock::now();
  if (cudaSetDevice(cuda_dev) != cudaSuccess) return VCOMM_ERR_CUDA;

  cudaStream_t scrub_stream = nullptr;
  {
    vcommResult_t rc = getScrubStream(cuda_dev).get(cuda_dev, &scrub_stream);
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

  // Stage 2: Enqueue Async GPU Scrub (0) on `scrub_stream` (+ restore any rare non-compacted STATEFUL backup)
  auto t_gpu0 = Clock::now();
  const bool use_compact = (pools[0]->cfg.enable_opt_ctrl_compaction != 0);
  const bool use_overlap = (pools[0]->cfg.enable_opt_umbrella_mr != 0);
  bool need_sync = false;
  uint64_t res_memset_ops = 0;
  uint64_t res_h2d_ops = 0;

  for (int k = 0; k < n_pools; k++) {
    vcommPool* p = pools[k];
    std::lock_guard<std::mutex> lk(p->mtx);
    // 2a. Zero-scrub SuperSlabs, IPC SuperSlabs & standalone SCRATCH regions FIRST
    for (const auto& s : p->superslabs) {
      if (s.bytes > 0) {
        if (cudaMemsetAsync((void*)s.va_base, 0, s.bytes, scrub_stream) != cudaSuccess) return VCOMM_ERR_CUDA;
        res_memset_ops++;
        need_sync = true;
      }
    }
    if (use_compact) {
      for (const auto& ic : p->ipc_chunks) {
        if (ic.bytes > 0) {
          if (cudaMemsetAsync((void*)ic.va_base, 0, ic.bytes, scrub_stream) != cudaSuccess) return VCOMM_ERR_CUDA;
          res_memset_ops++;
          need_sync = true;
        }
      }
    }
    for (const auto& ent : p->allocs) {
      if (!ent->covered_by_superslab && (ent->flags & VCOMM_ALLOC_SCRATCH)) {
        if (cudaMemsetAsync(ent->ptr, 0, ent->aligned_size, scrub_stream) != cudaSuccess) return VCOMM_ERR_CUDA;
        res_memset_ops++;
        need_sync = true;
      }
    }

    // 2b. Restore whole-pool packed STATEFUL slab in ONE contiguous H2D DMA (overlaps with Stage 3 MR rebind!)
    if (p->stateful_offloaded && p->stateful_backup_bytes > 0 && p->stateful_host_buf != nullptr) {
      if (cudaMemcpyAsync((void*)p->stateful_va_base, p->stateful_host_buf, p->stateful_backup_bytes,
                          cudaMemcpyHostToDevice, scrub_stream) != cudaSuccess) {
        return VCOMM_ERR_CUDA;
      }
      res_h2d_ops++;
      need_sync = true;
    }

    // 2c. Restore IPC SuperSlab headers (overlaps with Stage 3 MR rebind!)
    if (p->ipc_backup_bytes > 0 && p->ipc_host_buf != nullptr && p->ipc_va_base != 0) {
      if (use_compact) {
        size_t i = 0;
        while (i < p->ipc_allocs.size()) {
          const auto& s0 = p->ipc_allocs[i];
          if (!s0.active || s0.backup_bytes == 0) {
            i++;
            continue;
          }
          size_t gpu_off = s0.slab_offset;
          size_t host_off = s0.host_buf_offset;
          size_t copy_len = s0.backup_bytes;
          size_t j = i + 1;
          while (j < p->ipc_allocs.size()) {
            const auto& sj = p->ipc_allocs[j];
            if (!sj.active || sj.backup_bytes == 0) {
              j++;
              continue;
            }
            if (sj.slab_offset == gpu_off + copy_len && sj.host_buf_offset == host_off + copy_len) {
              copy_len += sj.backup_bytes;
              j++;
            } else {
              break;
            }
          }
          if (cudaMemcpyAsync((void*)(p->ipc_va_base + gpu_off), (const char*)p->ipc_host_buf + host_off, copy_len,
                              cudaMemcpyHostToDevice, scrub_stream) != cudaSuccess) {
            return VCOMM_ERR_CUDA;
          }
          res_h2d_ops++;
          need_sync = true;
          i = j;
        }
      } else {
        if (need_sync) {
          cudaStreamSynchronize(scrub_stream);
          need_sync = false;
        }
        for (const auto& sub : p->ipc_allocs) {
          if (!sub.active || sub.backup_bytes == 0) continue;
          if (cudaMemcpy((void*)(p->ipc_va_base + sub.slab_offset), (const char*)p->ipc_host_buf + sub.host_buf_offset,
                         sub.backup_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            return VCOMM_ERR_CUDA;
          }
          res_h2d_ops++;
        }
      }
    }

    // 2d. Restore any standalone (non-packed) STATEFUL buffers
    for (auto& ent : p->allocs) {
      if (!(ent->flags & VCOMM_ALLOC_STATEFUL) || !ent->cpu_backup || !ent->cpu_backup_valid) continue;
      if (use_compact) {
        if (cudaMemcpyAsync(ent->ptr, ent->cpu_backup, ent->cpu_backup_bytes, cudaMemcpyHostToDevice, scrub_stream) !=
            cudaSuccess) {
          return VCOMM_ERR_CUDA;
        }
        res_h2d_ops++;
        need_sync = true;
      } else {
        if (need_sync) {
          cudaStreamSynchronize(scrub_stream);
          need_sync = false;
        }
        if (cudaMemcpy(ent->ptr, ent->cpu_backup, ent->cpu_backup_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
          return VCOMM_ERR_CUDA;
        }
        res_h2d_ops++;
        ent->cpu_backup_valid = false;
        ent->cpu_backup_bytes = 0;
      }
    }
  }
  g_last_res_memset_ops.store(res_memset_ops, std::memory_order_relaxed);
  g_last_res_h2d_ops.store(res_h2d_ops, std::memory_order_relaxed);

  // If Opt 3 (Overlap) is OFF, sync GPU before starting CPU MR registration
  if (!use_overlap && need_sync) {
    if (cudaStreamSynchronize(scrub_stream) != cudaSuccess) return VCOMM_ERR_CUDA;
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

  // Stage 4: Wait for overlapped GPU scrub + STATEFUL restore stream and clean up transient state
  auto t_sync0 = Clock::now();
  if (need_sync && cudaStreamSynchronize(scrub_stream) != cudaSuccess) return VCOMM_ERR_CUDA;
  for (int k = 0; k < n_pools; k++) {
    vcommPool* p = pools[k];
    std::lock_guard<std::mutex> lk(p->mtx);
    p->stateful_offloaded = false;
    p->stateful_backup_bytes = 0;
    p->ipc_backup_bytes = 0;
    for (auto& ent : p->allocs) {
      if (ent->cpu_backup_valid) {
        ent->cpu_backup_valid = false;
        ent->cpu_backup_bytes = 0;
      }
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

vcommResult_t vcommPoolTrimAllHostArenas(void) {
  std::vector<vcommPool*> pools_copy;
  {
    std::lock_guard<std::mutex> glk(g_registry_mtx);
    pools_copy = g_all_pools;
  }
  for (vcommPool* p : pools_copy) {
    if (!p) continue;
    std::lock_guard<std::mutex> lk(p->mtx);
    if (p->is_suspended) continue;
    if (p->stateful_host_buf) {
      cudaFreeHost(p->stateful_host_buf);
      p->stateful_host_buf = nullptr;
      p->stateful_host_cap = 0;
    }
    if (p->ipc_host_buf) {
      cudaFreeHost(p->ipc_host_buf);
      p->ipc_host_buf = nullptr;
      p->ipc_host_cap = 0;
    }
    for (auto& ent : p->allocs) {
      if (ent->cpu_backup && !ent->cpu_backup_valid) {
        cudaFreeHost(ent->cpu_backup);
        ent->cpu_backup = nullptr;
        ent->cpu_backup_bytes = 0;
        ent->cpu_backup_cap = 0;
      }
    }
  }
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolGetStats(vcommPool_t pool, vcommPoolStats_t* out_stats) {
  if (!pool || !out_stats) return VCOMM_ERR_INVALID;
  std::lock_guard<std::mutex> lk(pool->mtx);
  vcommPoolStats_t s = pool->stats;
  s.total_aligned_bytes = 0;
  s.total_scratch_bytes = 0;
  s.total_stateful_bytes = 0;
  s.total_live_payload = 0;
  s.host_arena_bytes = pool->stateful_host_cap + pool->ipc_host_cap;
  for (const auto& ent : pool->allocs) {
    s.total_aligned_bytes += ent->aligned_size;
    s.host_arena_bytes += ent->cpu_backup_cap;
    if (ent->flags & VCOMM_ALLOC_STATEFUL) {
      s.total_stateful_bytes += ent->aligned_size;
      s.total_live_payload += ent->payload_size;
    } else {
      s.total_scratch_bytes += ent->aligned_size;
    }
  }
  size_t active_stateful_slab = 0;
  for (const auto& sc : pool->stateful_chunks) active_stateful_slab += sc.bytes;

  size_t active_ipc_exp = 0;
  for (const auto& ic : pool->ipc_chunks) active_ipc_exp += ic.bytes;
  size_t ipc_hdr_payload = 0;
  for (const auto& sub : pool->ipc_allocs) {
    if (sub.active) ipc_hdr_payload += std::min(sub.stateful_prefix_bytes, sub.aligned_bytes);
  }
  size_t active_ipc_imp = 0;
  for (const auto& ps : pool->peer_ipc_slabs) {
    for (const auto& mc : ps.chunks) active_ipc_imp += mc.size_bytes;
  }

  s.total_aligned_bytes += pool->ipc_mapped_bytes;
  s.total_scratch_bytes += (pool->ipc_mapped_bytes > ipc_hdr_payload) ? (pool->ipc_mapped_bytes - ipc_hdr_payload) : 0;
  s.total_stateful_bytes += ipc_hdr_payload;
  s.total_live_payload += ipc_hdr_payload;
  s.ipc_exported_slab_bytes = active_ipc_exp;
  s.ipc_exported_header_payload = ipc_hdr_payload;
  s.ipc_imported_slab_bytes = active_ipc_imp;
  s.num_ipc_exported_chunks = (int)pool->ipc_chunks.size();
  s.num_ipc_imported_slabs = (int)pool->peer_ipc_slabs.size();

  const bool will_offload_stateful = shouldOffloadStatefulLocked(pool);
  s.total_stateful_bytes += pool->stateful_mapped_bytes;
  if (will_offload_stateful) {
    s.total_aligned_bytes += pool->stateful_mapped_bytes;
    s.total_ctrl_compacted_bytes = 0;
  } else {
    s.total_ctrl_compacted_bytes = pool->stateful_mapped_bytes;
  }
  s.total_ctrl_compacted_payload = pool->stateful_used_payload_bytes;
  s.ctrl_pool_slab_bytes = active_stateful_slab;
  s.num_ctrl_compacted_allocs = (int)pool->stateful_allocs.size();

  s.num_allocs = (int)pool->allocs.size();
  s.num_superslabs = (int)pool->superslabs.size() + (int)pool->stateful_chunks.size() + (int)pool->ipc_chunks.size();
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
  *out_stats = s;
  return VCOMM_SUCCESS;
}

// =========================================================================
// Standalone Symmetric / One-Sided RDMA Invariant-MKey Registry
// (Powers NCCL GIN/GDAKI, RMA Proxy, and DeepEP V1 NVSHMEM IBGDA)
// =========================================================================
namespace {

struct StandaloneSymmMr {
  struct ibv_mr pub = {};
  struct ibv_pd* pd = nullptr;
  void* addr = nullptr;
  size_t size = 0;
  size_t page_aligned_size = 0;
  uint64_t iova = 0;
  int access_flags = 0;
  struct ibv_mr* leaf_mr = nullptr;
  struct mlx5dv_mkey* imkey = nullptr;
  NicPdUmrCtx* nic_ctx = nullptr;
  bool is_suspended = false;
};

static std::mutex g_symm_mr_mtx;
static std::vector<std::unique_ptr<StandaloneSymmMr>> g_symm_mrs;

static vcommResult_t suspendSymmMrLocked(StandaloneSymmMr* ent) {
  if (ent->is_suspended) return VCOMM_SUCCESS;
  if (ent->nic_ctx && ent->nic_ctx->umr_supported && ent->imkey) {
    vcommResult_t rc = umrFenceInvalidate(ent->nic_ctx, ent->imkey);
    if (rc != VCOMM_SUCCESS) return rc;
  }
  if (ent->leaf_mr) {
    if (ibv_dereg_mr(ent->leaf_mr) != 0) return VCOMM_ERR_RDMA;
    ent->leaf_mr = nullptr;
  }
  ent->is_suspended = true;
  return VCOMM_SUCCESS;
}

static vcommResult_t resumeSymmMrLocked(StandaloneSymmMr* ent) {
  if (!ent->is_suspended) return VCOMM_SUCCESS;
  struct ibv_mr* leaf = regGpuDmabufMr(ent->pd, (CUdeviceptr)ent->addr, ent->page_aligned_size, ent->access_flags);
  if (!leaf) return VCOMM_ERR_RDMA;
  vcommResult_t rc = umrBindRegionWithIova(ent->nic_ctx, ent->imkey, (CUdeviceptr)ent->addr,
                                           ent->page_aligned_size, ent->iova, leaf, ent->access_flags);
  if (rc != VCOMM_SUCCESS) {
    ibv_dereg_mr(leaf);
    return rc;
  }
  ent->leaf_mr = leaf;
  ent->pub.handle = leaf->handle;
  ent->is_suspended = false;
  return VCOMM_SUCCESS;
}

} // namespace

vcommResult_t vcommSymmMrReg(struct ibv_pd* pd, void* addr, size_t size, uint64_t iova,
                             int access_flags, struct ibv_mr** out_mr) {
  if (!pd || !addr || size == 0 || !out_mr) return VCOMM_ERR_INVALID;
  if (readEnvInt("VCOMM_POOL_ENABLE_OFFLOAD", 1) == 0) return VCOMM_ERR_UNSUPPORTED;

  NicPdUmrCtx* nic = getOrInitNicPdCtx(pd, /*require_umr=*/true);
  if (!nic || !nic->umr_supported) return VCOMM_ERR_UNSUPPORTED;
  if (iova != 0ULL && !nic->raw_wqe_supported) return VCOMM_ERR_UNSUPPORTED;

  size_t host_page = (size_t)sysconf(_SC_PAGESIZE);
  if (host_page == 0) host_page = 4096;
  size_t reg_size = alignUp(size, host_page);

  struct ibv_mr* leaf = regGpuDmabufMr(pd, (CUdeviceptr)addr, reg_size, access_flags);
  if (!leaf) return VCOMM_ERR_RDMA;

  struct mlx5dv_mkey_init_attr mk_attr = {};
  mk_attr.pd = pd;
  mk_attr.create_flags = MLX5DV_MKEY_INIT_ATTR_FLAGS_INDIRECT;
  mk_attr.max_entries = 64;
  struct mlx5dv_mkey* imkey = mlx5dv_create_mkey(&mk_attr);
  if (!imkey) {
    ibv_dereg_mr(leaf);
    return VCOMM_ERR_RDMA;
  }

  vcommResult_t rc = umrBindRegionWithIova(nic, imkey, (CUdeviceptr)addr, reg_size, iova, leaf, access_flags);
  if (rc != VCOMM_SUCCESS) {
    mlx5dv_destroy_mkey(imkey);
    ibv_dereg_mr(leaf);
    return rc;
  }

  auto ent = std::make_unique<StandaloneSymmMr>();
  ent->pd = pd;
  ent->addr = addr;
  ent->size = size;
  ent->page_aligned_size = reg_size;
  ent->iova = iova;
  ent->access_flags = access_flags;
  ent->leaf_mr = leaf;
  ent->imkey = imkey;
  ent->nic_ctx = nic;
  ent->is_suspended = false;

  ent->pub.context = pd->context;
  ent->pub.pd = pd;
  ent->pub.addr = addr;
  ent->pub.length = reg_size;
  ent->pub.handle = leaf->handle;
  ent->pub.lkey = imkey->lkey;
  ent->pub.rkey = imkey->rkey;

  struct ibv_mr* ret_mr = &ent->pub;
  {
    std::lock_guard<std::mutex> lk(g_symm_mr_mtx);
    g_symm_mrs.push_back(std::move(ent));
  }
  *out_mr = ret_mr;
  return VCOMM_SUCCESS;
}

vcommResult_t vcommSymmMrSuspend(struct ibv_mr* mr) {
  if (!mr) return VCOMM_ERR_INVALID;
  std::lock_guard<std::mutex> lk(g_symm_mr_mtx);
  for (auto& ent : g_symm_mrs) {
    if (&ent->pub == mr) return suspendSymmMrLocked(ent.get());
  }
  return VCOMM_NOT_MANAGED;
}

vcommResult_t vcommSymmMrResume(struct ibv_mr* mr) {
  if (!mr) return VCOMM_ERR_INVALID;
  std::lock_guard<std::mutex> lk(g_symm_mr_mtx);
  for (auto& ent : g_symm_mrs) {
    if (&ent->pub == mr) return resumeSymmMrLocked(ent.get());
  }
  return VCOMM_NOT_MANAGED;
}

vcommResult_t vcommSymmMrDereg(struct ibv_mr* mr) {
  if (!mr) return VCOMM_ERR_INVALID;
  std::lock_guard<std::mutex> lk(g_symm_mr_mtx);
  for (auto it = g_symm_mrs.begin(); it != g_symm_mrs.end(); ++it) {
    if (&(*it)->pub == mr) {
      StandaloneSymmMr* ent = it->get();
      if (!ent->is_suspended && ent->nic_ctx && ent->nic_ctx->umr_supported && ent->imkey) {
        (void)umrFenceInvalidate(ent->nic_ctx, ent->imkey);
      }
      if (ent->imkey) mlx5dv_destroy_mkey(ent->imkey);
      if (ent->leaf_mr) ibv_dereg_mr(ent->leaf_mr);
      g_symm_mrs.erase(it);
      return VCOMM_SUCCESS;
    }
  }
  return VCOMM_NOT_MANAGED;
}

vcommResult_t vcommSymmMrSuspendRange(void* addr, size_t size) {
  if (!addr || size == 0) return VCOMM_SUCCESS;
  uintptr_t lo = (uintptr_t)addr;
  uintptr_t hi = lo + size;
  std::lock_guard<std::mutex> lk(g_symm_mr_mtx);
  for (auto& ent : g_symm_mrs) {
    uintptr_t elo = (uintptr_t)ent->addr;
    uintptr_t ehi = elo + ent->size;
    if (elo < hi && ehi > lo) {
      vcommResult_t rc = suspendSymmMrLocked(ent.get());
      if (rc != VCOMM_SUCCESS) return rc;
    }
  }
  return VCOMM_SUCCESS;
}

vcommResult_t vcommSymmMrResumeRange(void* addr, size_t size) {
  if (!addr || size == 0) return VCOMM_SUCCESS;
  uintptr_t lo = (uintptr_t)addr;
  uintptr_t hi = lo + size;
  std::lock_guard<std::mutex> lk(g_symm_mr_mtx);
  for (auto& ent : g_symm_mrs) {
    uintptr_t elo = (uintptr_t)ent->addr;
    uintptr_t ehi = elo + ent->size;
    if (elo < hi && ehi > lo) {
      vcommResult_t rc = resumeSymmMrLocked(ent.get());
      if (rc != VCOMM_SUCCESS) return rc;
    }
  }
  return VCOMM_SUCCESS;
}

// =========================================================================
// Process-Wide Overhead & Zero-Leak Audit Query API (§7.5 Table 2)
// Exported via dlsym / ctypes without altering vcomm_pool.h ABI
// =========================================================================
typedef struct vcommProcessAuditInfo {
  uint64_t num_pools;
  uint64_t total_alloc_entries;
  uint64_t total_stateful_packed_entries;
  uint64_t total_mr_slots;
  uint64_t total_umbrella_mrs;
  uint64_t pool_struct_heap_bytes;
  uint64_t alloc_entry_heap_bytes;
  uint64_t mr_slot_heap_bytes;
  uint64_t total_cpu_metadata_bytes;

  uint64_t total_va_reserved_bytes;
  uint64_t total_host_arena_bytes;

  uint64_t num_umr_qps;
  uint64_t num_backing_leaf_mrs;
  uint64_t num_indirect_mkeys;

  int32_t  num_worker_threads;
  int32_t  reserved_pad;
  int32_t  worker_tids[8];
  uint64_t wakeup_sample_count;
  double   last_wakeup_us;
  double   p50_wakeup_us;
  double   p99_wakeup_us;
  double   max_wakeup_us;

  uint64_t last_susp_d2h_memcpy_ops;
  uint64_t last_res_memset_ops;
  uint64_t last_res_h2d_memcpy_ops;
} vcommProcessAuditInfo_t;

vcommResult_t vcommPoolResetWakeupStats(void) {
  g_worker_pool.resetWakeupStats();
  return VCOMM_SUCCESS;
}

vcommResult_t vcommPoolGetProcessAuditInfo(vcommProcessAuditInfo_t* out_info) {
  if (!out_info) return VCOMM_ERR_INVALID;
  vcommProcessAuditInfo_t info = {};

  std::vector<vcommPool*> pools_snapshot;
  {
    std::lock_guard<std::mutex> glk(g_registry_mtx);
    pools_snapshot = g_all_pools;
    info.pool_struct_heap_bytes += g_all_pools.capacity() * sizeof(vcommPool*);
  }

  info.num_pools = (uint64_t)pools_snapshot.size();
  for (vcommPool* p : pools_snapshot) {
    if (!p) continue;
    std::lock_guard<std::mutex> lk(p->mtx);

    // 1. vcommPool object + internal slab/chunk/IPC container heap capacities
    uint64_t p_bytes = sizeof(vcommPool);
    p_bytes += p->superslabs.capacity() * sizeof(PhysicalSuperSlab);
    p_bytes += p->stateful_chunks.capacity() * sizeof(PhysicalSuperSlab);
    p_bytes += p->stateful_free_ranges.capacity() * sizeof(StatefulFreeRange);
    p_bytes += p->ipc_chunks.capacity() * sizeof(IpcBackingChunk);
    p_bytes += p->ipc_allocs.capacity() * sizeof(IpcSubAlloc);
    p_bytes += p->peer_ipc_slabs.capacity() * sizeof(PeerIpcSlab);
    for (const auto& ps : p->peer_ipc_slabs) {
      p_bytes += ps.chunks.capacity() * sizeof(MappedPeerChunk);
      p_bytes += ps.imported_ranges.capacity() * sizeof(PeerImportedRange);
    }
    info.pool_struct_heap_bytes += p_bytes;

    // 2. AllocEntry heap bytes + packed stateful hash-table nodes/buckets
    info.total_alloc_entries += (uint64_t)p->allocs.size();
    info.total_stateful_packed_entries += (uint64_t)p->stateful_allocs.size();
    uint64_t a_bytes = p->allocs.capacity() * sizeof(std::unique_ptr<AllocEntry>);
    a_bytes += p->allocs.size() * sizeof(AllocEntry);
    a_bytes += p->stateful_allocs.bucket_count() * sizeof(void*);
    a_bytes += p->stateful_allocs.size() * (sizeof(std::pair<const void*, StatefulAllocMeta>) + 2 * sizeof(void*));
    info.alloc_entry_heap_bytes += a_bytes;

    // 3. RegisteredMrSlot + UmbrellaBackingMr heap bytes
    info.total_mr_slots += (uint64_t)p->mr_slots.size();
    info.total_umbrella_mrs += (uint64_t)p->umbrella_mrs.size();
    uint64_t m_bytes = p->mr_slots.capacity() * sizeof(std::unique_ptr<RegisteredMrSlot>);
    m_bytes += p->mr_slots.size() * sizeof(RegisteredMrSlot);
    m_bytes += p->umbrella_mrs.capacity() * sizeof(UmbrellaBackingMr);
    info.mr_slot_heap_bytes += m_bytes;

    // 4. GPU VA reservations & pinned host backup arenas
    uint64_t va_b = p->va_slab_cap + p->stateful_va_cap + p->ipc_va_cap;
    for (const auto& ps : p->peer_ipc_slabs) va_b += ps.peer_va_cap;
    for (const auto& ent : p->allocs) {
      if (!ent->from_va_slab) va_b += ent->aligned_size;
      info.total_host_arena_bytes += ent->cpu_backup_cap;
    }
    info.total_va_reserved_bytes += va_b;
    info.total_host_arena_bytes += p->stateful_host_cap + p->ipc_host_cap;

    // 5. Backing leaf MRs & Indirect MKeys inside pool
    for (const auto& u : p->umbrella_mrs) {
      if (u.leaf_mr) info.num_backing_leaf_mrs++;
    }
    for (const auto& slot : p->mr_slots) {
      if (slot->dedicated_leaf_mr) info.num_backing_leaf_mrs++;
      if (slot->imkey) info.num_indirect_mkeys++;
    }
  }

  // Include standalone Symmetric MRs (`vcommSymmMrReg`) & per-PD UMR contexts (`NicPdUmrCtx`)
  {
    std::lock_guard<std::mutex> slk(g_symm_mr_mtx);
    info.mr_slot_heap_bytes += g_symm_mrs.capacity() * sizeof(std::unique_ptr<StandaloneSymmMr>);
    info.mr_slot_heap_bytes += g_symm_mrs.size() * sizeof(StandaloneSymmMr);
    for (const auto& sm : g_symm_mrs) {
      if (sm->leaf_mr) info.num_backing_leaf_mrs++;
      if (sm->imkey) info.num_indirect_mkeys++;
    }
  }
  {
    std::lock_guard<std::mutex> nlk(g_nic_pd_mtx);
    info.mr_slot_heap_bytes += g_nic_pd_map.bucket_count() * sizeof(void*);
    info.mr_slot_heap_bytes += g_nic_pd_map.size() * (sizeof(NicPdUmrCtx) + 3 * sizeof(void*));
    for (const auto& kv : g_nic_pd_map) {
      if (kv.second && kv.second->umr_qp != nullptr) info.num_umr_qps++;
    }
  }

  info.total_cpu_metadata_bytes =
      info.pool_struct_heap_bytes + info.alloc_entry_heap_bytes + info.mr_slot_heap_bytes;

  // PersistentWorkerPool thread IDs & wakeup latency distribution
  {
    std::lock_guard<std::mutex> wlk(g_worker_pool.mtx);
    info.num_worker_threads = g_worker_pool.started ? PersistentWorkerPool::kMaxWorkers : 0;
    for (int i = 0; i < 8; i++) info.worker_tids[i] = g_worker_pool.worker_tids[i];
    info.wakeup_sample_count = g_worker_pool.wakeup_samples;
    info.last_wakeup_us = g_worker_pool.last_wakeup_us;
    size_t n_valid = (size_t)std::min<uint64_t>(g_worker_pool.wakeup_samples, PersistentWorkerPool::kWakeupRingCap);
    if (n_valid > 0) {
      std::vector<double> samples(g_worker_pool.wakeup_ring, g_worker_pool.wakeup_ring + n_valid);
      std::sort(samples.begin(), samples.end());
      size_t idx50 = (size_t)((n_valid - 1) * 0.50 + 0.5);
      size_t idx99 = (size_t)((n_valid - 1) * 0.99 + 0.5);
      if (idx50 >= n_valid) idx50 = n_valid - 1;
      if (idx99 >= n_valid) idx99 = n_valid - 1;
      info.p50_wakeup_us = samples[idx50];
      info.p99_wakeup_us = samples[idx99];
      info.max_wakeup_us = samples.back();
    }
  }

  info.last_susp_d2h_memcpy_ops = g_last_susp_d2h_ops.load(std::memory_order_relaxed);
  info.last_res_memset_ops = g_last_res_memset_ops.load(std::memory_order_relaxed);
  info.last_res_h2d_memcpy_ops = g_last_res_h2d_ops.load(std::memory_order_relaxed);

  *out_info = info;
  return VCOMM_SUCCESS;
}

} // extern "C"
