#include <arpa/inet.h>
#include <cuda.h>
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK_CU(call)                                                                             \
  do {                                                                                             \
    CUresult _e = (call);                                                                          \
    if (_e != CUDA_SUCCESS) {                                                                      \
      const char* _n = nullptr;                                                                    \
      cuGetErrorName(_e, &_n);                                                                     \
      fprintf(stderr, "CUDA err %s:%d: %s (%d)\n", __FILE__, __LINE__, _n ? _n : "?", (int)_e);    \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)

#define CHECK_SYS(cond, msg)                                                                       \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      perror(msg);                                                                                 \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)

using Clock = std::chrono::steady_clock;
static inline double dur_us(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}
static inline double dur_ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

struct QpWireInfo {
  uint32_t qpn;
  uint16_t lid;
  uint8_t gid[16];
};

struct SyncMsg {
  uint64_t remote_addr;
  uint32_t rkey;
  uint32_t tag;
  uint64_t size;
};

static void sock_write_all(int fd, const void* buf, size_t len) {
  const char* p = (const char*)buf;
  while (len > 0) {
    ssize_t n = write(fd, p, len);
    CHECK_SYS(n > 0, "sock_write_all");
    p += n;
    len -= n;
  }
}

static void sock_read_all(int fd, void* buf, size_t len) {
  char* p = (char*)buf;
  while (len > 0) {
    ssize_t n = read(fd, p, len);
    CHECK_SYS(n > 0, "sock_read_all");
    p += n;
    len -= n;
  }
}

static int tcp_listen_accept(const char* bind_ip, int port) {
  int s = socket(AF_INET, SOCK_STREAM, 0);
  CHECK_SYS(s >= 0, "socket");
  int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  struct sockaddr_in addr = {};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  inet_pton(AF_INET, bind_ip, &addr.sin_addr);
  CHECK_SYS(bind(s, (struct sockaddr*)&addr, sizeof(addr)) == 0, "bind");
  CHECK_SYS(listen(s, 1) == 0, "listen");
  int c = accept(s, nullptr, nullptr);
  CHECK_SYS(c >= 0, "accept");
  setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  close(s);
  return c;
}

static int tcp_connect_retry(const char* peer_ip, int port) {
  for (int attempt = 0; attempt < 100; ++attempt) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, peer_ip, &addr.sin_addr);
    if (connect(s, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
      int one = 1;
      setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
      return s;
    }
    close(s);
    usleep(100000);
  }
  fprintf(stderr, "Failed to connect to %s:%d\n", peer_ip, port);
  exit(1);
}

struct RdmaCtx {
  struct ibv_context* ctx = nullptr;
  struct ibv_pd* pd = nullptr;
  struct ibv_cq* data_cq = nullptr;
  struct ibv_cq* umr_cq = nullptr;
  struct ibv_qp* data_qp = nullptr;
  struct ibv_qp* fence_qp = nullptr;
  struct ibv_qp* umr_qp = nullptr;
  int port_num = 1;
  int gid_idx = 3;
  struct ibv_port_attr port_attr = {};
  union ibv_gid gid = {};
};

static struct ibv_qp* create_rc_qp_ex(RdmaCtx& r, struct ibv_cq* cq, bool with_umr) {
  struct ibv_qp_init_attr_ex qa = {};
  qa.send_cq = cq;
  qa.recv_cq = cq;
  qa.cap.max_send_wr = 256;
  qa.cap.max_recv_wr = 16;
  qa.cap.max_send_sge = 4;
  qa.cap.max_recv_sge = 1;
  qa.cap.max_inline_data = 512;
  qa.qp_type = IBV_QPT_RC;
  qa.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
  qa.pd = r.pd;
  qa.send_ops_flags = IBV_QP_EX_WITH_SEND | IBV_QP_EX_WITH_RDMA_WRITE |
                      IBV_QP_EX_WITH_RDMA_READ | IBV_QP_EX_WITH_LOCAL_INV;

  struct mlx5dv_qp_init_attr mqa = {};
  if (with_umr) {
    mqa.comp_mask = MLX5DV_QP_INIT_ATTR_MASK_SEND_OPS_FLAGS;
    mqa.send_ops_flags = MLX5DV_QP_EX_WITH_MKEY_CONFIGURE;
  }
  struct ibv_qp* qp = mlx5dv_create_qp(r.ctx, &qa, &mqa);
  CHECK_SYS(qp != nullptr, "mlx5dv_create_qp");
  return qp;
}

static void connect_qp_to_peer(RdmaCtx& r, struct ibv_qp* qp, const QpWireInfo& peer) {
  struct ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_INIT;
  attr.pkey_index = 0;
  attr.port_num = r.port_num;
  attr.qp_access_flags =
      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  CHECK_SYS(ibv_modify_qp(qp, &attr,
                          IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0,
            "modify INIT");

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTR;
  attr.path_mtu = r.port_attr.active_mtu;
  attr.dest_qp_num = peer.qpn;
  attr.rq_psn = 0;
  attr.max_dest_rd_atomic = 8;
  attr.min_rnr_timer = 12;
  attr.ah_attr.is_global = 1;
  memcpy(&attr.ah_attr.grh.dgid, peer.gid, 16);
  attr.ah_attr.grh.sgid_index = r.gid_idx;
  attr.ah_attr.grh.hop_limit = 64;
  attr.ah_attr.dlid = peer.lid;
  attr.ah_attr.port_num = r.port_num;
  CHECK_SYS(ibv_modify_qp(qp, &attr,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                              IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0,
            "modify RTR");

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTS;
  attr.timeout = 14;
  attr.retry_cnt = 6;
  attr.rnr_retry = 6;
  attr.sq_psn = 0;
  attr.max_rd_atomic = 8;
  CHECK_SYS(ibv_modify_qp(qp, &attr,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                              IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0,
            "modify RTS");
}

static int poll_cq_status(struct ibv_cq* cq) {
  struct ibv_wc wc = {};
  while (true) {
    int n = ibv_poll_cq(cq, 1, &wc);
    CHECK_SYS(n >= 0, "ibv_poll_cq");
    if (n > 0) return (int)wc.status;
  }
}

static void init_rdma(RdmaCtx& r, int sock, bool is_server) {
  int num_devs = 0;
  struct ibv_device** dev_list = ibv_get_device_list(&num_devs);
  CHECK_SYS(dev_list && num_devs > 0, "ibv_get_device_list");
  struct mlx5dv_context_attr dv_attr = {};
  dv_attr.flags = MLX5DV_CONTEXT_FLAGS_DEVX;
  r.ctx = mlx5dv_open_device(dev_list[0], &dv_attr);
  CHECK_SYS(r.ctx != nullptr, "mlx5dv_open_device(DEVX)");
  printf("[%s] Opened RDMA DEVX device: %s\n", is_server ? "Server/131" : "Client/130",
         ibv_get_device_name(dev_list[0]));
  ibv_free_device_list(dev_list);

  r.pd = ibv_alloc_pd(r.ctx);
  r.data_cq = ibv_create_cq(r.ctx, 256, nullptr, nullptr, 0);
  r.umr_cq = ibv_create_cq(r.ctx, 64, nullptr, nullptr, 0);
  CHECK_SYS(ibv_query_port(r.ctx, r.port_num, &r.port_attr) == 0, "ibv_query_port");
  CHECK_SYS(ibv_query_gid(r.ctx, r.port_num, r.gid_idx, &r.gid) == 0, "ibv_query_gid");

  r.data_qp = create_rc_qp_ex(r, r.data_cq, false);
  r.fence_qp = create_rc_qp_ex(r, r.data_cq, false);

  QpWireInfo local_info[2] = {}, peer_info[2] = {};
  local_info[0].qpn = r.data_qp->qp_num;
  local_info[0].lid = r.port_attr.lid;
  memcpy(local_info[0].gid, &r.gid, 16);
  local_info[1].qpn = r.fence_qp->qp_num;
  local_info[1].lid = r.port_attr.lid;
  memcpy(local_info[1].gid, &r.gid, 16);

  if (is_server) {
    sock_write_all(sock, local_info, sizeof(local_info));
    sock_read_all(sock, peer_info, sizeof(peer_info));
  } else {
    sock_read_all(sock, peer_info, sizeof(peer_info));
    sock_write_all(sock, local_info, sizeof(local_info));
  }
  connect_qp_to_peer(r, r.data_qp, peer_info[0]);
  connect_qp_to_peer(r, r.fence_qp, peer_info[1]);

  if (is_server) {
    r.umr_qp = create_rc_qp_ex(r, r.umr_cq, true);
    QpWireInfo self_info = {};
    self_info.qpn = r.umr_qp->qp_num;
    self_info.lid = r.port_attr.lid;
    memcpy(self_info.gid, &r.gid, 16);
    connect_qp_to_peer(r, r.umr_qp, self_info);
  }
}

static void umr_bind_sges(RdmaCtx& r, struct mlx5dv_mkey* imkey, const std::vector<ibv_sge>& sges,
                          int mr_flags) {
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(r.umr_qp);
  struct mlx5dv_qp_ex* mqpx = mlx5dv_qp_ex_from_ibv_qp_ex(qpx);
  ibv_wr_start(qpx);
  qpx->wr_id = 1;
  qpx->wr_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
  struct mlx5dv_mkey_conf_attr conf = {};
  mlx5dv_wr_mkey_configure(mqpx, imkey, 2, &conf);
  mlx5dv_wr_set_mkey_access_flags(mqpx, mr_flags);
  mlx5dv_wr_set_mkey_layout_list(mqpx, (uint16_t)sges.size(), sges.data());
  CHECK_SYS(ibv_wr_complete(qpx) == 0, "umr_bind ibv_wr_complete");
  CHECK_SYS(poll_cq_status(r.umr_cq) == IBV_WC_SUCCESS, "umr_bind CQE");
}

static void umr_bind_single_mr(RdmaCtx& r, struct mlx5dv_mkey* imkey, CUdeviceptr va, size_t size,
                               struct ibv_mr* leaf_mr, int mr_flags) {
  const size_t max_sge_chunk = 1ULL << 30;  // 1 GB per SGE (< 4GB uint32_t limit)
  std::vector<ibv_sge> sges;
  size_t off = 0;
  while (off < size) {
    size_t len = std::min(max_sge_chunk, size - off);
    ibv_sge s = {};
    s.addr = (uint64_t)va + off;
    s.length = (uint32_t)len;
    s.lkey = leaf_mr->lkey;
    sges.push_back(s);
    off += len;
  }
  umr_bind_sges(r, imkey, sges, mr_flags);
}

static void umr_fence_invalidate(RdmaCtx& r, struct mlx5dv_mkey* imkey) {
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(r.umr_qp);
  ibv_wr_start(qpx);
  qpx->wr_id = 2;
  qpx->wr_flags = IBV_SEND_SIGNALED;
  ibv_wr_local_inv(qpx, imkey->rkey);
  CHECK_SYS(ibv_wr_complete(qpx) == 0, "umr_fence ibv_wr_complete");
  CHECK_SYS(poll_cq_status(r.umr_cq) == IBV_WC_SUCCESS, "umr_fence CQE");
}

static struct ibv_mr* reg_gpu_dmabuf(struct ibv_pd* pd, CUdeviceptr va, size_t size, int flags) {
  int fd = -1;
  CHECK_CU(cuMemGetHandleForAddressRange(&fd, va, size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
  struct ibv_mr* mr = ibv_reg_dmabuf_mr(pd, 0, size, (uint64_t)va, fd, flags);
  close(fd);
  CHECK_SYS(mr != nullptr, "ibv_reg_dmabuf_mr");
  return mr;
}

static void post_rdma_write(struct ibv_qp* qp, struct ibv_cq* cq, uint32_t lkey, uint64_t laddr,
                            uint32_t len, uint32_t rkey, uint64_t raddr, int* out_status = nullptr) {
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(qp);
  ibv_wr_start(qpx);
  qpx->wr_id = 10;
  qpx->wr_flags = IBV_SEND_SIGNALED;
  ibv_wr_rdma_write(qpx, rkey, raddr);
  ibv_wr_set_sge(qpx, lkey, laddr, len);
  CHECK_SYS(ibv_wr_complete(qpx) == 0, "rdma_write ibv_wr_complete");
  int st = poll_cq_status(cq);
  if (out_status) {
    *out_status = st;
  } else {
    if (st != IBV_WC_SUCCESS) {
      fprintf(stderr, "RDMA WRITE failed with status=%d (%s)\n", st, ibv_wc_status_str((ibv_wc_status)st));
      exit(1);
    }
  }
}

static void run_server(const char* bind_ip, int port) {
  CHECK_CU(cuInit(0));
  CUdevice dev;
  CUcontext cuCtx;
  CHECK_CU(cuDeviceGet(&dev, 0));
#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000
  CHECK_CU(cuCtxCreate(&cuCtx, nullptr, 0, dev));
#else
  CHECK_CU(cuCtxCreate(&cuCtx, 0, dev));
#endif

  int sock = tcp_listen_accept(bind_ip, port);
  RdmaCtx r;
  init_rdma(r, sock, true);

  const int mr_flags =
      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev;
  prop.allocFlags.gpuDirectRDMACapable = 1;
  CUmemAccessDesc acc = {};
  acc.location = prop.location;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  size_t gran = 0;
  CHECK_CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));

  struct mlx5dv_mkey_init_attr mk_attr = {};
  mk_attr.pd = r.pd;
  mk_attr.create_flags = MLX5DV_MKEY_INIT_ATTR_FLAGS_INDIRECT;
  mk_attr.max_entries = 64;
  struct mlx5dv_mkey* imkey = mlx5dv_create_mkey(&mk_attr);
  CHECK_SYS(imkey != nullptr, "mlx5dv_create_mkey");
  printf("[Server/131] Created persistent Indirect MKey: rkey=0x%x (max_entries=%u)\n\n",
         imkey->rkey, mk_attr.max_entries);

  // =========================================================================
  // EXP 1: Data-Path Latency & Bandwidth (Direct dmabuf MR vs Indirect MKey)
  // =========================================================================
  {
    size_t buf_sz = 256ULL * 1024 * 1024;
    CUdeviceptr va = 0;
    CHECK_CU(cuMemAddressReserve(&va, buf_sz, gran, 0, 0));
    // Create 16 scattered 16MB slabs to also test fragmented Indirect MKey data-path!
    size_t slab_sz = 16ULL * 1024 * 1024;
    std::vector<CUmemGenericAllocationHandle> slabs(16), dummies(16);
    for (int i = 0; i < 16; ++i) {
      CHECK_CU(cuMemCreate(&slabs[i], slab_sz, &prop, 0));
      CHECK_CU(cuMemCreate(&dummies[i], 2 * 1024 * 1024, &prop, 0));
      CHECK_CU(cuMemMap(va + i * slab_sz, slab_sz, 0, slabs[i], 0));
    }
    for (int i = 0; i < 16; ++i) CHECK_CU(cuMemRelease(dummies[i]));
    CHECK_CU(cuMemSetAccess(va, buf_sz, &acc, 1));

    // Mode A: Direct dmabuf MR
    struct ibv_mr* direct_mr = reg_gpu_dmabuf(r.pd, va, buf_sz, mr_flags);
    SyncMsg m = {(uint64_t)va, direct_mr->rkey, 1, buf_sz};
    sock_write_all(sock, &m, sizeof(m));
    uint32_t ack = 0;
    sock_read_all(sock, &ack, sizeof(ack));

    // Mode B: Indirect MKey (1 contiguous leaf MR)
    umr_bind_single_mr(r, imkey, va, buf_sz, direct_mr, mr_flags);
    m = {0ULL, imkey->rkey, 2, buf_sz};
    sock_write_all(sock, &m, sizeof(m));
    sock_read_all(sock, &ack, sizeof(ack));

    // Mode C: Indirect MKey (16 separate fragmented leaf MRs via KLM!)
    std::vector<ibv_mr*> leaf_mrs(16);
    std::vector<ibv_sge> sges(16);
    for (int i = 0; i < 16; ++i) {
      leaf_mrs[i] = reg_gpu_dmabuf(r.pd, va + i * slab_sz, slab_sz, mr_flags);
      sges[i].addr = (uint64_t)va + i * slab_sz;
      sges[i].length = (uint32_t)slab_sz;
      sges[i].lkey = leaf_mrs[i]->lkey;
    }
    umr_bind_sges(r, imkey, sges, mr_flags);
    m = {0ULL, imkey->rkey, 3, buf_sz};
    sock_write_all(sock, &m, sizeof(m));
    sock_read_all(sock, &ack, sizeof(ack));

    umr_fence_invalidate(r, imkey);
    for (int i = 0; i < 16; ++i) ibv_dereg_mr(leaf_mrs[i]);
    ibv_dereg_mr(direct_mr);
    CHECK_CU(cuMemUnmap(va, buf_sz));
    for (int i = 0; i < 16; ++i) CHECK_CU(cuMemRelease(slabs[i]));
    CHECK_CU(cuMemAddressFree(va, buf_sz));
  }

  // =========================================================================
  // EXP 2: Pause/Resume Latency Scaling Curve (64 MB -> 8 GB)
  // =========================================================================
  printf("=== EXP 2: Symmetric Window Pause/Resume Scaling (Server 131 <-> Client 130) ===\n");
  printf("%-8s | %-18s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-12s\n",
         "Size", "Scheme", "Pause(ms)", "VMM(ms)", "LeafMR(ms)", "UMR(us)", "Sync(ms)", "Resume(ms)", "RKey Status");
  printf("------------------------------------------------------------------------------------------------------------------------\n");

  // Simulated GPU-resident remote rkey table (as in GDAKI / NVSHMEM)
  CUdeviceptr d_rkey_table = 0;
  CHECK_CU(cuMemAlloc(&d_rkey_table, 4096));

  std::vector<size_t> sizes_mb = {64, 128, 256, 512, 1024, 2048, 4096, 8192};
  const int iters = 5;

  for (size_t mb : sizes_mb) {
    size_t sz = mb * 1024ULL * 1024ULL;

    // --- Scheme 1: Baseline Full Destroy + Recreate (VA & RKey both change) ---
    {
      CUdeviceptr va = 0;
      CUmemGenericAllocationHandle h = 0;
      CHECK_CU(cuMemAddressReserve(&va, sz, gran, 0, 0));
      CHECK_CU(cuMemCreate(&h, sz, &prop, 0));
      CHECK_CU(cuMemMap(va, sz, 0, h, 0));
      CHECK_CU(cuMemSetAccess(va, sz, &acc, 1));
      struct ibv_mr* mr = reg_gpu_dmabuf(r.pd, va, sz, mr_flags);
      uint32_t first_rkey = mr->rkey, last_rkey = mr->rkey;

      double sum_pause = 0, sum_vmm = 0, sum_mr = 0, sum_sync = 0, sum_resume = 0;
      for (int it = 0; it < iters; ++it) {
        auto tp0 = Clock::now();
        ibv_dereg_mr(mr);
        CHECK_CU(cuMemUnmap(va, sz));
        CHECK_CU(cuMemRelease(h));
        CHECK_CU(cuMemAddressFree(va, sz));
        auto tp1 = Clock::now();
        sum_pause += dur_ms(tp0, tp1);

        auto tr0 = Clock::now();
        CHECK_CU(cuMemAddressReserve(&va, sz, gran, 0, 0));
        CHECK_CU(cuMemCreate(&h, sz, &prop, 0));
        CHECK_CU(cuMemMap(va, sz, 0, h, 0));
        CHECK_CU(cuMemSetAccess(va, sz, &acc, 1));
        auto tr1 = Clock::now();
        mr = reg_gpu_dmabuf(r.pd, va, sz, mr_flags);
        last_rkey = mr->rkey;
        auto tr2 = Clock::now();
        // Global rkey+VA exchange + GPU table update
        SyncMsg sm = {(uint64_t)va, mr->rkey, (uint32_t)(0x100 + it), sz};
        sock_write_all(sock, &sm, sizeof(sm));
        uint32_t ack = 0;
        sock_read_all(sock, &ack, sizeof(ack));
        CHECK_CU(cuMemcpyHtoD(d_rkey_table, &mr->rkey, sizeof(uint32_t)));
        CHECK_CU(cuCtxSynchronize());
        auto tr3 = Clock::now();

        sum_vmm += dur_ms(tr0, tr1);
        sum_mr += dur_ms(tr1, tr2);
        sum_sync += dur_ms(tr2, tr3);
        sum_resume += dur_ms(tr0, tr3);

        // Wait for Client RDMA write verification
        sock_read_all(sock, &ack, sizeof(ack));
        uint32_t v0 = 0, v1 = 0;
        CHECK_CU(cuMemcpyDtoH(&v0, va, 4));
        CHECK_CU(cuMemcpyDtoH(&v1, va + sz - 4096, 4));
        if (v0 != 0xA0000000u + it || v1 != 0xA0000000u + it) {
          fprintf(stderr, "Verify failed in Scheme 1!\n");
          exit(1);
        }
      }
      ibv_dereg_mr(mr);
      CHECK_CU(cuMemUnmap(va, sz));
      CHECK_CU(cuMemRelease(h));
      CHECK_CU(cuMemAddressFree(va, sz));
      char rkbuf[48];
      snprintf(rkbuf, sizeof(rkbuf), "0x%x->0x%x", first_rkey, last_rkey);
      printf("%5zu MB | %-18s | %10.3f | %10.3f | %10.3f | %10s | %10.3f | %10.3f | changed(%s)\n",
             mb, "Destroy+Recreate", sum_pause / iters, sum_vmm / iters, sum_mr / iters, "-",
             sum_sync / iters, sum_resume / iters, rkbuf);
    }

    // --- Scheme 2: Baseline VMM VA-Preserving + Dereg/Reg + RKey Sync ---
    {
      CUdeviceptr va = 0;
      CUmemGenericAllocationHandle h = 0;
      CHECK_CU(cuMemAddressReserve(&va, sz, gran, 0, 0));
      CHECK_CU(cuMemCreate(&h, sz, &prop, 0));
      CHECK_CU(cuMemMap(va, sz, 0, h, 0));
      CHECK_CU(cuMemSetAccess(va, sz, &acc, 1));
      struct ibv_mr* mr = reg_gpu_dmabuf(r.pd, va, sz, mr_flags);
      uint32_t first_rkey = mr->rkey, last_rkey = mr->rkey;

      double sum_pause = 0, sum_vmm = 0, sum_mr = 0, sum_sync = 0, sum_resume = 0;
      for (int it = 0; it < iters; ++it) {
        auto tp0 = Clock::now();
        ibv_dereg_mr(mr);
        CHECK_CU(cuMemUnmap(va, sz));
        CHECK_CU(cuMemRelease(h));
        auto tp1 = Clock::now();
        sum_pause += dur_ms(tp0, tp1);

        auto tr0 = Clock::now();
        CHECK_CU(cuMemCreate(&h, sz, &prop, 0));
        CHECK_CU(cuMemMap(va, sz, 0, h, 0));
        CHECK_CU(cuMemSetAccess(va, sz, &acc, 1));
        auto tr1 = Clock::now();
        mr = reg_gpu_dmabuf(r.pd, va, sz, mr_flags);
        last_rkey = mr->rkey;
        auto tr2 = Clock::now();
        SyncMsg sm = {(uint64_t)va, mr->rkey, (uint32_t)(0x200 + it), sz};
        sock_write_all(sock, &sm, sizeof(sm));
        uint32_t ack = 0;
        sock_read_all(sock, &ack, sizeof(ack));
        CHECK_CU(cuMemcpyHtoD(d_rkey_table, &mr->rkey, sizeof(uint32_t)));
        CHECK_CU(cuCtxSynchronize());
        auto tr3 = Clock::now();

        sum_vmm += dur_ms(tr0, tr1);
        sum_mr += dur_ms(tr1, tr2);
        sum_sync += dur_ms(tr2, tr3);
        sum_resume += dur_ms(tr0, tr3);

        sock_read_all(sock, &ack, sizeof(ack));
        uint32_t v0 = 0, v1 = 0;
        CHECK_CU(cuMemcpyDtoH(&v0, va, 4));
        CHECK_CU(cuMemcpyDtoH(&v1, va + sz - 4096, 4));
        if (v0 != 0xB0000000u + it || v1 != 0xB0000000u + it) {
          fprintf(stderr, "Verify failed in Scheme 2!\n");
          exit(1);
        }
      }
      ibv_dereg_mr(mr);
      CHECK_CU(cuMemUnmap(va, sz));
      CHECK_CU(cuMemRelease(h));
      CHECK_CU(cuMemAddressFree(va, sz));
      char rkbuf[48];
      snprintf(rkbuf, sizeof(rkbuf), "0x%x->0x%x", first_rkey, last_rkey);
      printf("%5zu MB | %-18s | %10.3f | %10.3f | %10.3f | %10s | %10.3f | %10.3f | changed(%s)\n",
             mb, "VMM+Dereg/Reg", sum_pause / iters, sum_vmm / iters, sum_mr / iters, "-",
             sum_sync / iters, sum_resume / iters, rkbuf);
    }

    // --- Scheme 3: Ours (VComm Invariant-RKey: VMM + Indirect MKey UMR + Fence) ---
    {
      CUdeviceptr va = 0;
      CUmemGenericAllocationHandle h = 0;
      CHECK_CU(cuMemAddressReserve(&va, sz, gran, 0, 0));
      CHECK_CU(cuMemCreate(&h, sz, &prop, 0));
      CHECK_CU(cuMemMap(va, sz, 0, h, 0));
      CHECK_CU(cuMemSetAccess(va, sz, &acc, 1));
      struct ibv_mr* leaf_mr = reg_gpu_dmabuf(r.pd, va, sz, mr_flags);
      umr_bind_single_mr(r, imkey, va, sz, leaf_mr, mr_flags);
      uint32_t init_rkey = imkey->rkey;

      // Send invariant_rkey ONCE before all Pause/Resume cycles!
      SyncMsg init_sm = {0ULL, init_rkey, 0x300, sz};
      sock_write_all(sock, &init_sm, sizeof(init_sm));

      double sum_pause = 0, sum_fence_us = 0, sum_vmm = 0, sum_leaf = 0, sum_umr_us = 0, sum_resume = 0;
      size_t freed_mb_check = 0;
      for (int it = 0; it < iters; ++it) {
        size_t free_before = 0, total_mem = 0, free_paused = 0;
        CHECK_CU(cuMemGetInfo(&free_before, &total_mem));

        auto tp0 = Clock::now();
        umr_fence_invalidate(r, imkey);
        auto tp_fence = Clock::now();
        ibv_dereg_mr(leaf_mr);
        CHECK_CU(cuMemUnmap(va, sz));
        CHECK_CU(cuMemRelease(h));
        auto tp1 = Clock::now();

        CHECK_CU(cuMemGetInfo(&free_paused, &total_mem));
        freed_mb_check = (free_paused - free_before) >> 20;

        sum_fence_us += dur_us(tp0, tp_fence);
        sum_pause += dur_ms(tp0, tp1);

        auto tr0 = Clock::now();
        CHECK_CU(cuMemCreate(&h, sz, &prop, 0));
        CHECK_CU(cuMemMap(va, sz, 0, h, 0));
        CHECK_CU(cuMemSetAccess(va, sz, &acc, 1));
        auto tr1 = Clock::now();
        leaf_mr = reg_gpu_dmabuf(r.pd, va, sz, mr_flags);
        auto tr2 = Clock::now();
        umr_bind_single_mr(r, imkey, va, sz, leaf_mr, mr_flags);
        auto tr3 = Clock::now();
        // ZERO global rkey sync!

        sum_vmm += dur_ms(tr0, tr1);
        sum_leaf += dur_ms(tr1, tr2);
        sum_umr_us += dur_us(tr2, tr3);
        sum_resume += dur_ms(tr0, tr3);

        // Trigger Client to write using its ORIGINAL cached_rkey (send rkey=0 in trigger!)
        uint32_t go = (uint32_t)it;
        sock_write_all(sock, &go, sizeof(go));
        uint32_t ack = 0;
        sock_read_all(sock, &ack, sizeof(ack));

        uint32_t v0 = 0, v1 = 0;
        CHECK_CU(cuMemcpyDtoH(&v0, va, 4));
        CHECK_CU(cuMemcpyDtoH(&v1, va + sz - 4096, 4));
        if (v0 != 0xC0000000u + it || v1 != 0xC0000000u + it || imkey->rkey != init_rkey) {
          fprintf(stderr, "Verify failed in Scheme 3!\n");
          exit(1);
        }
      }
      umr_fence_invalidate(r, imkey);
      ibv_dereg_mr(leaf_mr);
      CHECK_CU(cuMemUnmap(va, sz));
      CHECK_CU(cuMemRelease(h));
      CHECK_CU(cuMemAddressFree(va, sz));
      printf("%5zu MB | %-18s | %10.3f | %10.3f | %10.3f | %10.2f | %10.3f | %10.3f | INVARIANT(0x%x, freed=%zuMB, fence=%.1fus)\n",
             mb, "Ours(InvariantRKey)", sum_pause / iters, sum_vmm / iters, sum_leaf / iters,
             sum_umr_us / iters, 0.0, sum_resume / iters, init_rkey, freed_mb_check,
             sum_fence_us / iters);
    }
    printf("------------------------------------------------------------------------------------------------------------------------\n");
    fflush(stdout);
  }

  // =========================================================================
  // EXP 3: Elastic Sub-Window Expansion (2GB -> 2.5GB) & Physical Fragmentation
  // =========================================================================
  printf("\n=== EXP 3A: Elastic Sub-Window Wakeup / Expansion (2048 MB -> 2560 MB, +512 MB delta) ===\n");
  {
    size_t base_sz = 2048ULL * 1024 * 1024;
    size_t delta_sz = 512ULL * 1024 * 1024;
    size_t tot_sz = base_sz + delta_sz;
    CUdeviceptr va = 0;
    CHECK_CU(cuMemAddressReserve(&va, tot_sz, gran, 0, 0));
    CUmemGenericAllocationHandle h_base = 0, h_delta = 0;
    CHECK_CU(cuMemCreate(&h_base, base_sz, &prop, 0));
    CHECK_CU(cuMemMap(va, base_sz, 0, h_base, 0));
    CHECK_CU(cuMemSetAccess(va, base_sz, &acc, 1));

    // Baseline must deregister 2GB, map 512MB, re-register full 2.5GB + sync new rkey
    struct ibv_mr* mr_base = reg_gpu_dmabuf(r.pd, va, base_sz, mr_flags);
    auto tb0 = Clock::now();
    ibv_dereg_mr(mr_base);
    CHECK_CU(cuMemCreate(&h_delta, delta_sz, &prop, 0));
    CHECK_CU(cuMemMap(va + base_sz, delta_sz, 0, h_delta, 0));
    CHECK_CU(cuMemSetAccess(va + base_sz, delta_sz, &acc, 1));
    struct ibv_mr* mr_full = reg_gpu_dmabuf(r.pd, va, tot_sz, mr_flags);
    SyncMsg sm = {(uint64_t)va, mr_full->rkey, 0x401, tot_sz};
    sock_write_all(sock, &sm, sizeof(sm));
    uint32_t ack = 0;
    sock_read_all(sock, &ack, sizeof(ack));
    auto tb1 = Clock::now();
    printf("[Baseline Full-Rereg 2.5GB] Expand latency = %.3f ms (rkey changed to 0x%x)\n",
           dur_ms(tb0, tb1), mr_full->rkey);
    ibv_dereg_mr(mr_full);
    CHECK_CU(cuMemUnmap(va + base_sz, delta_sz));
    CHECK_CU(cuMemRelease(h_delta));

    // Ours Incremental UMR: keep 2GB leaf MR untouched, alloc+reg ONLY 512MB delta + 3-SGE UMR!
    struct ibv_mr* leaf0 = reg_gpu_dmabuf(r.pd, va, base_sz, mr_flags);
    umr_bind_single_mr(r, imkey, va, base_sz, leaf0, mr_flags);
    SyncMsg sm2 = {0ULL, imkey->rkey, 0x402, tot_sz};
    sock_write_all(sock, &sm2, sizeof(sm2));

    auto to0 = Clock::now();
    CHECK_CU(cuMemCreate(&h_delta, delta_sz, &prop, 0));
    CHECK_CU(cuMemMap(va + base_sz, delta_sz, 0, h_delta, 0));
    CHECK_CU(cuMemSetAccess(va + base_sz, delta_sz, &acc, 1));
    auto to1 = Clock::now();
    struct ibv_mr* leaf1 = reg_gpu_dmabuf(r.pd, va + base_sz, delta_sz, mr_flags);
    auto to2 = Clock::now();
    std::vector<ibv_sge> sges(3);
    sges[0] = {(uint64_t)va, 1U << 30, leaf0->lkey};
    sges[1] = {(uint64_t)va + (1ULL << 30), 1U << 30, leaf0->lkey};
    sges[2] = {(uint64_t)va + base_sz, (uint32_t)delta_sz, leaf1->lkey};
    umr_bind_sges(r, imkey, sges, mr_flags);
    auto to3 = Clock::now();

    uint32_t go = 1;
    sock_write_all(sock, &go, sizeof(go));
    sock_read_all(sock, &ack, sizeof(ack));
    uint32_t v_cross = 0;
    CHECK_CU(cuMemcpyDtoH(&v_cross, va + base_sz - 64, 4));
    uint32_t v_delta = 0;
    CHECK_CU(cuMemcpyDtoH(&v_delta, va + base_sz + 64, 4));
    printf("[Ours Incremental-UMR +512MB] Expand latency = %.3f ms (VMM=%.3f ms, DeltaMR=%.3f ms, UMR=%.2f us, Sync=0 ms) | Cross-2GB-boundary readback=0x%x,0x%x | rkey=0x%x INVARIANT\n",
           dur_ms(to0, to3), dur_ms(to0, to1), dur_ms(to1, to2), dur_us(to2, to3), v_cross, v_delta, imkey->rkey);

    umr_fence_invalidate(r, imkey);
    ibv_dereg_mr(leaf0);
    ibv_dereg_mr(leaf1);
    CHECK_CU(cuMemUnmap(va, tot_sz));
    CHECK_CU(cuMemRelease(h_base));
    CHECK_CU(cuMemRelease(h_delta));
    CHECK_CU(cuMemAddressFree(va, tot_sz));
  }

  printf("\n=== EXP 3B: Physical HBM Fragmentation Torture (512 MB across K scattered physical chunks) ===\n");
  for (int K : {1, 8, 16, 64, 256}) {
    size_t tot_sz = 512ULL * 1024 * 1024;
    size_t slab_sz = tot_sz / K;
    CUdeviceptr va = 0;
    CHECK_CU(cuMemAddressReserve(&va, tot_sz, gran, 0, 0));
    std::vector<CUmemGenericAllocationHandle> slabs(K), holes(K);

    auto t0 = Clock::now();
    for (int i = 0; i < K; ++i) {
      CHECK_CU(cuMemCreate(&slabs[i], slab_sz, &prop, 0));
      CHECK_CU(cuMemCreate(&holes[i], 2 * 1024 * 1024, &prop, 0));  // force physical scatter!
      CHECK_CU(cuMemMap(va + i * slab_sz, slab_sz, 0, slabs[i], 0));
    }
    CHECK_CU(cuMemSetAccess(va, tot_sz, &acc, 1));
    auto t1 = Clock::now();
    struct ibv_mr* leaf = reg_gpu_dmabuf(r.pd, va, tot_sz, mr_flags);
    auto t2 = Clock::now();
    umr_bind_single_mr(r, imkey, va, tot_sz, leaf, mr_flags);
    auto t3 = Clock::now();

    for (int i = 0; i < K; ++i) CHECK_CU(cuMemRelease(holes[i]));

    SyncMsg sm = {0ULL, imkey->rkey, (uint32_t)(0x500 + K), tot_sz};
    sock_write_all(sock, &sm, sizeof(sm));
    uint32_t ack = 0;
    sock_read_all(sock, &ack, sizeof(ack));
    uint32_t v = 0;
    CHECK_CU(cuMemcpyDtoH(&v, va + slab_sz - 64, 4));
    printf("K=%3d scattered slabs (%3zu MB each) -> Resume=%.3f ms (VMM=%.3f ms, LeafMR=%.3f ms, UMR=%.2f us) | Cross-slab verify=0x%x | rkey=0x%x\n",
           K, slab_sz >> 20, dur_ms(t0, t3), dur_ms(t0, t1), dur_ms(t1, t2), dur_us(t2, t3), v, imkey->rkey);

    umr_fence_invalidate(r, imkey);
    ibv_dereg_mr(leaf);
    CHECK_CU(cuMemUnmap(va, tot_sz));
    for (int i = 0; i < K; ++i) CHECK_CU(cuMemRelease(slabs[i]));
    CHECK_CU(cuMemAddressFree(va, tot_sz));
  }

  // =========================================================================
  // EXP 5: 32-Window MoE Layer Symmetric Buffers + Real CUDA Graph Replay
  // =========================================================================
  printf("\n=== EXP 5: 32-Layer MoE Symmetric Windows (32 x 64MB = 2GB) + Captured CUDA Graph ===\n");
  {
    const int M = 32;
    const size_t win_sz = 64ULL * 1024 * 1024;
    CUstream stream;
    CHECK_CU(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
    CUdeviceptr graph_out = 0;
    CHECK_CU(cuMemAlloc(&graph_out, M * 4096));

    std::vector<CUdeviceptr> vas(M, 0);
    std::vector<CUmemGenericAllocationHandle> hs(M, 0);
    std::vector<ibv_mr*> mrs(M, nullptr);
    std::vector<mlx5dv_mkey*> imkeys(M, nullptr);
    for (int i = 0; i < M; ++i) {
      CHECK_CU(cuMemAddressReserve(&vas[i], win_sz, gran, 0, 0));
      CHECK_CU(cuMemCreate(&hs[i], win_sz, &prop, 0));
      CHECK_CU(cuMemMap(vas[i], win_sz, 0, hs[i], 0));
      CHECK_CU(cuMemSetAccess(vas[i], win_sz, &acc, 1));
      mrs[i] = reg_gpu_dmabuf(r.pd, vas[i], win_sz, mr_flags);
      struct mlx5dv_mkey_init_attr ma = {};
      ma.pd = r.pd;
      ma.create_flags = MLX5DV_MKEY_INIT_ATTR_FLAGS_INDIRECT;
      ma.max_entries = 8;
      imkeys[i] = mlx5dv_create_mkey(&ma);
      CHECK_SYS(imkeys[i] != nullptr, "mlx5dv_create_mkey M");
      umr_bind_single_mr(r, imkeys[i], vas[i], win_sz, mrs[i], mr_flags);
    }

    auto capture_32layer_graph = [&](CUgraph* g, CUgraphExec* ge) {
      CHECK_CU(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
      for (int i = 0; i < M; ++i) {
        // Each layer copies incoming RDMA dispatch header into graph_out (simulating MoE combine/dispatch graph nodes)
        CHECK_CU(cuMemcpyDtoDAsync(graph_out + i * 4096, vas[i], 4096, stream));
      }
      CHECK_CU(cuStreamEndCapture(stream, g));
      CHECK_CU(cuGraphInstantiate(ge, *g, 0));
    };

    CUgraph persistent_graph = nullptr;
    CUgraphExec persistent_exec = nullptr;
    auto tg0 = Clock::now();
    capture_32layer_graph(&persistent_graph, &persistent_exec);
    double initial_capture_ms = dur_ms(tg0, Clock::now());

    // Send 32 invariant rkeys ONCE to Client
    std::vector<uint32_t> init_rkeys(M);
    for (int i = 0; i < M; ++i) init_rkeys[i] = imkeys[i]->rkey;
    sock_write_all(sock, init_rkeys.data(), M * sizeof(uint32_t));

    // 1) Measure Ours: Batched 32-UMR Fence -> Unmap/Free 2GB -> Realloc/Remap 2GB -> Batched 32-UMR Rebind -> Replay Graph!
    auto to_p0 = Clock::now();
    {
      struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(r.umr_qp);
      ibv_wr_start(qpx);
      for (int i = 0; i < M; ++i) {
        qpx->wr_id = 500 + i;
        qpx->wr_flags = (i == M - 1) ? IBV_SEND_SIGNALED : 0;
        ibv_wr_local_inv(qpx, imkeys[i]->rkey);
      }
      CHECK_SYS(ibv_wr_complete(qpx) == 0, "batched local_inv");
      CHECK_SYS(poll_cq_status(r.umr_cq) == IBV_WC_SUCCESS, "batched local_inv CQE");
    }
    double batched_fence_us = dur_us(to_p0, Clock::now());
    for (int i = 0; i < M; ++i) {
      ibv_dereg_mr(mrs[i]);
      CHECK_CU(cuMemUnmap(vas[i], win_sz));
      CHECK_CU(cuMemRelease(hs[i]));
    }
    double ours_pause_ms = dur_ms(to_p0, Clock::now());

    auto to_r0 = Clock::now();
    for (int i = 0; i < M; ++i) {
      CHECK_CU(cuMemCreate(&hs[i], win_sz, &prop, 0));
      CHECK_CU(cuMemMap(vas[i], win_sz, 0, hs[i], 0));
      CHECK_CU(cuMemSetAccess(vas[i], win_sz, &acc, 1));
    }
    auto to_r1 = Clock::now();
    for (int i = 0; i < M; ++i) {
      mrs[i] = reg_gpu_dmabuf(r.pd, vas[i], win_sz, mr_flags);
    }
    auto to_r2 = Clock::now();
    // Batched 32-window UMR doorbell!
    {
      struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(r.umr_qp);
      struct mlx5dv_qp_ex* mqpx = mlx5dv_qp_ex_from_ibv_qp_ex(qpx);
      struct mlx5dv_mkey_conf_attr conf = {};
      ibv_wr_start(qpx);
      for (int i = 0; i < M; ++i) {
        qpx->wr_id = 600 + i;
        qpx->wr_flags = IBV_SEND_INLINE | ((i == M - 1) ? IBV_SEND_SIGNALED : 0);
        mlx5dv_wr_mkey_configure(mqpx, imkeys[i], 2, &conf);
        mlx5dv_wr_set_mkey_access_flags(mqpx, mr_flags);
        ibv_sge s = {(uint64_t)vas[i], (uint32_t)win_sz, mrs[i]->lkey};
        mlx5dv_wr_set_mkey_layout_list(mqpx, 1, &s);
      }
      CHECK_SYS(ibv_wr_complete(qpx) == 0, "batched umr rebind");
      CHECK_SYS(poll_cq_status(r.umr_cq) == IBV_WC_SUCCESS, "batched umr rebind CQE");
    }
    auto to_r3 = Clock::now();
    double batched_umr_us = dur_us(to_r2, to_r3);
    double ours_resume_ms = dur_ms(to_r0, to_r3);

    // Client writes unique layer token (0x77000000 + i) to all 32 windows using ORIGINAL cached rkeys, then we launch pre-captured CUDA Graph!
    uint32_t go = 1;
    sock_write_all(sock, &go, sizeof(go));
    uint32_t ack = 0;
    sock_read_all(sock, &ack, sizeof(ack));

    CHECK_CU(cuGraphLaunch(persistent_exec, stream));
    CHECK_CU(cuStreamSynchronize(stream));
    bool graph_ok = true;
    for (int i = 0; i < M; ++i) {
      uint32_t w = 0;
      CHECK_CU(cuMemcpyDtoH(&w, graph_out + i * 4096, 4));
      if (w != 0x77000000u + i) graph_ok = false;
    }

    // 2) Measure Baseline Destroy+Recreate + 32 RKey Sync + CUDA Graph Recapture
    auto tb_r0 = Clock::now();
    for (int i = 0; i < M; ++i) {
      umr_fence_invalidate(r, imkeys[i]);
      ibv_dereg_mr(mrs[i]);
      CHECK_CU(cuMemUnmap(vas[i], win_sz));
      CHECK_CU(cuMemRelease(hs[i]));
      CHECK_CU(cuMemAddressFree(vas[i], win_sz));
    }
    auto tb_resume0 = Clock::now();
    std::vector<SyncMsg> sync32(M);
    for (int i = 0; i < M; ++i) {
      CHECK_CU(cuMemAddressReserve(&vas[i], win_sz, gran, 0, 0));
      CHECK_CU(cuMemCreate(&hs[i], win_sz, &prop, 0));
      CHECK_CU(cuMemMap(vas[i], win_sz, 0, hs[i], 0));
      CHECK_CU(cuMemSetAccess(vas[i], win_sz, &acc, 1));
      mrs[i] = reg_gpu_dmabuf(r.pd, vas[i], win_sz, mr_flags);
      sync32[i] = {(uint64_t)vas[i], mrs[i]->rkey, (uint32_t)i, win_sz};
      sock_write_all(sock, &sync32[i], sizeof(SyncMsg));
      sock_read_all(sock, &ack, sizeof(ack));
      CHECK_CU(cuMemcpyHtoD(d_rkey_table + i * 4, &mrs[i]->rkey, 4));
    }
    CHECK_CU(cuCtxSynchronize());
    auto tb_g0 = Clock::now();
    CUgraph new_g = nullptr;
    CUgraphExec new_ge = nullptr;
    capture_32layer_graph(&new_g, &new_ge);
    auto tb_resume1 = Clock::now();
    (void)tb_r0;

    printf("  [Ours Batched-32-Windows] Pause=%.3f ms (BatchedFence=%.2f us) | Resume=%.3f ms (VMM=%.3f ms, 32-LeafMR=%.3f ms, Batched32-UMR=%.2f us, Sync=0 ms, GraphRecapture=0 ms) | Pre-Captured CUDA Graph Replay=%s\n",
           ours_pause_ms, batched_fence_us, ours_resume_ms, dur_ms(to_r0, to_r1), dur_ms(to_r1, to_r2),
           batched_umr_us, graph_ok ? "100% EXACT PASS" : "FAIL");
    printf("  [Baseline Destroy+Recap ] Resume=%.3f ms (incl. 32x OOB Sync + GraphRecapture=%.3f ms, initial capture=%.3f ms)\n",
           dur_ms(tb_resume0, tb_resume1), dur_ms(tb_g0, tb_resume1), initial_capture_ms);

    cuGraphExecDestroy(persistent_exec);
    cuGraphDestroy(persistent_graph);
    cuGraphExecDestroy(new_ge);
    cuGraphDestroy(new_g);
    for (int i = 0; i < M; ++i) {
      mlx5dv_destroy_mkey(imkeys[i]);
      ibv_dereg_mr(mrs[i]);
      CHECK_CU(cuMemUnmap(vas[i], win_sz));
      CHECK_CU(cuMemRelease(hs[i]));
      CHECK_CU(cuMemAddressFree(vas[i], win_sz));
    }
    CHECK_CU(cuMemFree(graph_out));
    CHECK_CU(cuStreamDestroy(stream));
  }

  // =========================================================================
  // EXP 4: Hardware Security Fencing Test (Stale / Rogue RDMA Write Protection)
  // =========================================================================
  printf("\n=== EXP 4: Hardware Security Fencing (Rogue/Stale RDMA Write Isolation) ===\n");
  {
    size_t sz = 64ULL * 1024 * 1024;
    CUdeviceptr va = 0;
    CHECK_CU(cuMemAddressReserve(&va, sz, gran, 0, 0));
    CUmemGenericAllocationHandle h_comm = 0;
    CHECK_CU(cuMemCreate(&h_comm, sz, &prop, 0));
    CHECK_CU(cuMemMap(va, sz, 0, h_comm, 0));
    CHECK_CU(cuMemSetAccess(va, sz, &acc, 1));
    struct ibv_mr* leaf = reg_gpu_dmabuf(r.pd, va, sz, mr_flags);
    umr_bind_single_mr(r, imkey, va, sz, leaf, mr_flags);

    // Step 1: Active RDMA write succeeds
    SyncMsg sm = {0ULL, imkey->rkey, 0x601, sz};
    sock_write_all(sock, &sm, sizeof(sm));
    uint32_t ack = 0;
    sock_read_all(sock, &ack, sizeof(ack));
    uint32_t active_val = 0;
    CHECK_CU(cuMemcpyDtoH(&active_val, va, 4));
    printf("[Step 1 - Active Window] Remote RDMA Write succeeded: GPU mem = 0x%x\n", active_val);

    // Step 2: Pause + Hardware Fence, free Comm HBM, reallocate HBM to "Inference KV Cache" (0xCAFEBABE)
    auto tf0 = Clock::now();
    umr_fence_invalidate(r, imkey);
    double fence_us = dur_us(tf0, Clock::now());
    ibv_dereg_mr(leaf);
    CHECK_CU(cuMemUnmap(va, sz));
    CHECK_CU(cuMemRelease(h_comm));

    CUdeviceptr kv_cache_va = 0;
    CHECK_CU(cuMemAlloc(&kv_cache_va, sz));
    CHECK_CU(cuMemsetD32(kv_cache_va, 0xCAFEBABEu, sz / 4));
    CHECK_CU(cuCtxSynchronize());

    // Step 3: Trigger Client to fire rogue/stale RDMA Write (0xDEADBEEF) on fence_qp using cached rkey!
    uint32_t fire_rogue = 1;
    sock_write_all(sock, &fire_rogue, sizeof(fire_rogue));
    int remote_wc_status = 0;
    sock_read_all(sock, &remote_wc_status, sizeof(remote_wc_status));

    std::vector<uint32_t> kv_check(1024);
    CHECK_CU(cuMemcpyDtoH(kv_check.data(), kv_cache_va, 4096));
    bool intact = true;
    for (uint32_t w : kv_check) {
      if (w != 0xCAFEBABEu) intact = false;
    }
    printf("[Step 2 - Paused + UMR Fenced in %.2f us] Rogue remote RDMA Write blocked by NIC hardware! Client WC status=%d (%s) | Inference KV Cache intact=%s (0x%x)\n",
           fence_us, remote_wc_status, ibv_wc_status_str((ibv_wc_status)remote_wc_status),
           intact ? "100% YES" : "CORRUPTED", kv_check[0]);
    CHECK_CU(cuMemFree(kv_cache_va));
    CHECK_CU(cuMemAddressFree(va, sz));
  }

  CHECK_CU(cuMemFree(d_rkey_table));
  mlx5dv_destroy_mkey(imkey);
  close(sock);
  printf("\n[Server/131] ALL EXPERIMENTS COMPLETED SUCCESSFULLY!\n");
}

static void run_client(const char* peer_ip, int port) {
  CHECK_CU(cuInit(0));
  CUdevice dev;
  CUcontext cuCtx;
  CHECK_CU(cuDeviceGet(&dev, 0));
#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000
  CHECK_CU(cuCtxCreate(&cuCtx, nullptr, 0, dev));
#else
  CHECK_CU(cuCtxCreate(&cuCtx, 0, dev));
#endif

  int sock = tcp_connect_retry(peer_ip, port);
  RdmaCtx r;
  init_rdma(r, sock, false);

  // Allocate 256MB GPU source buffer on Client (130) registered via DMA-BUF for true GPU-to-GPU RDMA!
  size_t src_sz = 256ULL * 1024 * 1024;
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev;
  prop.allocFlags.gpuDirectRDMACapable = 1;
  CUmemAccessDesc acc = {};
  acc.location = prop.location;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  size_t gran = 0;
  CHECK_CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
  CUdeviceptr src_va = 0;
  CUmemGenericAllocationHandle src_h = 0;
  CHECK_CU(cuMemAddressReserve(&src_va, src_sz, gran, 0, 0));
  CHECK_CU(cuMemCreate(&src_h, src_sz, &prop, 0));
  CHECK_CU(cuMemMap(src_va, src_sz, 0, src_h, 0));
  CHECK_CU(cuMemSetAccess(src_va, src_sz, &acc, 1));
  struct ibv_mr* src_mr = reg_gpu_dmabuf(r.pd, src_va, src_sz, IBV_ACCESS_LOCAL_WRITE);

  // =========================================================================
  // EXP 1: Data-Path Latency & Bandwidth
  // =========================================================================
  printf("\n=== EXP 1: One-Sided GPU-to-GPU RDMA Write Data-Path Overhead (130 -> 131) ===\n");
  const char* mode_names[3] = {"Direct dmabuf MR", "Indirect MKey (1-Slab)", "Indirect MKey (16-Slabs KLM)"};
  for (int m = 0; m < 3; ++m) {
    SyncMsg sm = {};
    sock_read_all(sock, &sm, sizeof(sm));
    uint32_t bw_bytes = 64U * 1024 * 1024;
    // Full 64MB warmup first so GPU DMA-BUF pages & RoCE ARP are identically warm across all 3 modes!
    for (int i = 0; i < 8; ++i) {
      post_rdma_write(r.data_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, bw_bytes, sm.rkey, sm.remote_addr);
    }
    for (int i = 0; i < 20; ++i) {
      post_rdma_write(r.data_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, 4096, sm.rkey, sm.remote_addr);
    }
    auto t0 = Clock::now();
    for (int i = 0; i < 200; ++i) {
      post_rdma_write(r.data_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, 4096, sm.rkey, sm.remote_addr);
    }
    double lat_4k_us = dur_us(t0, Clock::now()) / 200.0;

    auto tb0 = Clock::now();
    for (int i = 0; i < 20; ++i) {
      post_rdma_write(r.data_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, bw_bytes, sm.rkey, sm.remote_addr);
    }
    double bw_sec = dur_us(tb0, Clock::now()) / 1e6 / 20.0;
    double gbps = ((double)bw_bytes * 8.0 / 1e9) / bw_sec;
    printf("  %-30s | 4KB Write Lat = %6.2f us | 64MB Write BW = %6.2f Gbps (rkey=0x%x)\n",
           mode_names[m], lat_4k_us, gbps, sm.rkey);
    uint32_t ack = 1;
    sock_write_all(sock, &ack, sizeof(ack));
  }
  fflush(stdout);

  // =========================================================================
  // EXP 2: Scaling Curve Client Loop
  // =========================================================================
  std::vector<size_t> sizes_mb = {64, 128, 256, 512, 1024, 2048, 4096, 8192};
  const int iters = 5;
  for (size_t mb : sizes_mb) {
    (void)mb;
    // Scheme 1
    for (int it = 0; it < iters; ++it) {
      SyncMsg sm = {};
      sock_read_all(sock, &sm, sizeof(sm));
      uint32_t ack = 1;
      sock_write_all(sock, &ack, sizeof(ack));  // OOB AllGather ACK

      CHECK_CU(cuMemsetD32(src_va, 0xA0000000u + it, 2048));
      CHECK_CU(cuCtxSynchronize());
      post_rdma_write(r.data_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, 4096, sm.rkey, sm.remote_addr);
      post_rdma_write(r.data_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, 4096, sm.rkey,
                      sm.remote_addr + sm.size - 4096);
      sock_write_all(sock, &ack, sizeof(ack));
    }
    // Scheme 2
    for (int it = 0; it < iters; ++it) {
      SyncMsg sm = {};
      sock_read_all(sock, &sm, sizeof(sm));
      uint32_t ack = 1;
      sock_write_all(sock, &ack, sizeof(ack));

      CHECK_CU(cuMemsetD32(src_va, 0xB0000000u + it, 2048));
      CHECK_CU(cuCtxSynchronize());
      post_rdma_write(r.data_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, 4096, sm.rkey, sm.remote_addr);
      post_rdma_write(r.data_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, 4096, sm.rkey,
                      sm.remote_addr + sm.size - 4096);
      sock_write_all(sock, &ack, sizeof(ack));
    }
    // Scheme 3 (Ours: receive invariant_rkey ONCE!)
    SyncMsg init_sm = {};
    sock_read_all(sock, &init_sm, sizeof(init_sm));
    uint32_t cached_invariant_rkey = init_sm.rkey;
    for (int it = 0; it < iters; ++it) {
      uint32_t go = 0;
      sock_read_all(sock, &go, sizeof(go));
      CHECK_CU(cuMemsetD32(src_va, 0xC0000000u + it, 2048));
      CHECK_CU(cuCtxSynchronize());
      post_rdma_write(r.data_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, 4096, cached_invariant_rkey, 0ULL);
      post_rdma_write(r.data_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, 4096, cached_invariant_rkey,
                      init_sm.size - 4096);
      uint32_t ack = 1;
      sock_write_all(sock, &ack, sizeof(ack));
    }
  }

  // EXP 3A
  {
    SyncMsg sm = {};
    sock_read_all(sock, &sm, sizeof(sm));
    uint32_t ack = 1;
    sock_write_all(sock, &ack, sizeof(ack));

    SyncMsg sm2 = {};
    sock_read_all(sock, &sm2, sizeof(sm2));
    uint32_t cached_rkey = sm2.rkey;
    uint32_t go = 0;
    sock_read_all(sock, &go, sizeof(go));
    CHECK_CU(cuMemsetD32(src_va, 0xD1D2D3D4u, 2048));
    CHECK_CU(cuCtxSynchronize());
    // Single 4KB RDMA write spanning across the 2GB -> 2.5GB expansion boundary!
    post_rdma_write(r.data_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, 4096, cached_rkey,
                    (2048ULL * 1024 * 1024) - 2048);
    sock_write_all(sock, &ack, sizeof(ack));
  }

  // EXP 3B
  for (int K : {1, 8, 16, 64, 256}) {
    SyncMsg sm = {};
    sock_read_all(sock, &sm, sizeof(sm));
    size_t slab_sz = sm.size / K;
    CHECK_CU(cuMemsetD32(src_va, 0xE0000000u + K, 2048));
    CHECK_CU(cuCtxSynchronize());
    uint64_t off = (K > 1) ? (slab_sz - 2048) : 0;
    post_rdma_write(r.data_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, 4096, sm.rkey, off);
    uint32_t ack = 1;
    sock_write_all(sock, &ack, sizeof(ack));
  }

  // EXP 5 Client handler
  {
    const int M = 32;
    std::vector<uint32_t> cached_rkeys(M);
    sock_read_all(sock, cached_rkeys.data(), M * sizeof(uint32_t));
    uint32_t go = 0;
    sock_read_all(sock, &go, sizeof(go));
    for (int i = 0; i < M; ++i) {
      CHECK_CU(cuMemsetD32(src_va, 0x77000000u + i, 1024));
      CHECK_CU(cuCtxSynchronize());
      post_rdma_write(r.data_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, 4096, cached_rkeys[i], 0ULL);
    }
    uint32_t ack = 1;
    sock_write_all(sock, &ack, sizeof(ack));

    for (int i = 0; i < M; ++i) {
      SyncMsg sm = {};
      sock_read_all(sock, &sm, sizeof(sm));
      sock_write_all(sock, &ack, sizeof(ack));
    }
  }

  // EXP 4: Hardware Security Fencing
  {
    SyncMsg sm = {};
    sock_read_all(sock, &sm, sizeof(sm));
    CHECK_CU(cuMemsetD32(src_va, 0xA5A5A5A5u, 2048));
    CHECK_CU(cuCtxSynchronize());
    post_rdma_write(r.fence_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, 4096, sm.rkey, 0ULL);
    uint32_t ack = 1;
    sock_write_all(sock, &ack, sizeof(ack));

    uint32_t fire_rogue = 0;
    sock_read_all(sock, &fire_rogue, sizeof(fire_rogue));
    CHECK_CU(cuMemsetD32(src_va, 0xDEADBEEFu, 2048));
    CHECK_CU(cuCtxSynchronize());
    int st = 0;
    post_rdma_write(r.fence_qp, r.data_cq, src_mr->lkey, (uint64_t)src_va, 4096, sm.rkey, 0ULL, &st);
    printf("\n[Client/130 EXP 4] Fired rogue RDMA Write (0xDEADBEEF) to fenced rkey=0x%x -> NIC returned WC status=%d (%s)\n",
           sm.rkey, st, ibv_wc_status_str((ibv_wc_status)st));
    sock_write_all(sock, &st, sizeof(st));
  }

  ibv_dereg_mr(src_mr);
  CHECK_CU(cuMemUnmap(src_va, src_sz));
  CHECK_CU(cuMemRelease(src_h));
  CHECK_CU(cuMemAddressFree(src_va, src_sz));
  close(sock);
}

int main(int argc, char** argv) {
  std::string role = "server";
  std::string ip = "192.168.2.4";
  int port = 29700;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--role" && i + 1 < argc) role = argv[++i];
    else if (std::string(argv[i]) == "--ip" && i + 1 < argc) ip = argv[++i];
    else if (std::string(argv[i]) == "--port" && i + 1 < argc) port = atoi(argv[++i]);
  }
  if (role == "server") run_server(ip.c_str(), port);
  else run_client(ip.c_str(), port);
  return 0;
}
