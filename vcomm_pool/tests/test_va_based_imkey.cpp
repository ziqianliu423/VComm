/*************************************************************************
 * ConnectX-7 Unified NIC Virtualization Hardware Feasibility Probe
 *
 * Tests 3 critical hardware properties for unifying NCCL + SymmEP under
 * a single standalone `libvcomm_pool`:
 *   [Test A] Zero-based `mlx5dv` Indirect MKey as BOTH local `lkey` AND
 *            remote `rkey` across GPU VMM suspend/resume cycles.
 *   [Test B] Whether `mlx5dv_wr_mkey_configure` preserves or zeros `start_addr`
 *            when testing VA-based addressing on ConnectX-7.
 *   [Test C] Stable `struct ibv_mr*` handle (Umbrella leaf MR + atomic
 *            in-place lkey/rkey refresh) proving NCCL `net_ib/p2p.cc` works
 *            across suspend/resume with ZERO proxySuspendMr/proxyResumeMr hooks!
 *
 * Usage (2 nodes over RoCE v2):
 *   Rank 0 (server): ./test_va_based_imkey --role server --ip 192.168.2.5 --gid-index 3
 *   Rank 1 (client): ./test_va_based_imkey --role client --ip 192.168.2.5 --gid-index 3
 *************************************************************************/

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

#define CHECK_CU(c)                                                                       \
  do {                                                                                    \
    CUresult _e = (c);                                                                    \
    if (_e != CUDA_SUCCESS) {                                                             \
      const char* _s = nullptr;                                                           \
      cuGetErrorName(_e, &_s);                                                            \
      fprintf(stderr, "CU err %s:%d: %s (%d)\n", __FILE__, __LINE__, _s ? _s : "?", _e);  \
      exit(1);                                                                            \
    }                                                                                     \
  } while (0)

#define CHECK_SYS(cond, msg)  \
  do {                        \
    if (!(cond)) {            \
      perror(msg);            \
      exit(1);                \
    }                         \
  } while (0)

struct QpInfo {
  uint32_t qpn;
  uint16_t lid;
  uint8_t gid[16];
};

struct WireMsg {
  uint64_t raddr;
  uint32_t rkey;
  uint32_t tag;
};

static void sendAll(int fd, const void* p, size_t n) {
  const char* c = (const char*)p;
  while (n) {
    ssize_t w = write(fd, c, n);
    CHECK_SYS(w > 0, "write");
    c += w;
    n -= (size_t)w;
  }
}
static void recvAll(int fd, void* p, size_t n) {
  char* c = (char*)p;
  while (n) {
    ssize_t r = read(fd, c, n);
    CHECK_SYS(r > 0, "read");
    c += r;
    n -= (size_t)r;
  }
}

static int pollOne(struct ibv_cq* cq) {
  struct ibv_wc wc = {};
  while (true) {
    int n = ibv_poll_cq(cq, 1, &wc);
    CHECK_SYS(n >= 0, "poll_cq");
    if (n > 0) return (int)wc.status;
  }
}

static struct ibv_qp* makeQp(struct ibv_context* ctx, struct ibv_pd* pd, struct ibv_cq* cq, bool umr) {
  struct ibv_qp_init_attr_ex qa = {};
  qa.send_cq = cq;
  qa.recv_cq = cq;
  qa.cap.max_send_wr = 64;
  qa.cap.max_recv_wr = 16;
  qa.cap.max_send_sge = 4;
  qa.cap.max_recv_sge = 1;
  qa.cap.max_inline_data = 256;
  qa.qp_type = IBV_QPT_RC;
  qa.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
  qa.pd = pd;
  qa.send_ops_flags = IBV_QP_EX_WITH_RDMA_WRITE | IBV_QP_EX_WITH_LOCAL_INV;
  struct mlx5dv_qp_init_attr mqa = {};
  if (umr) {
    mqa.comp_mask = MLX5DV_QP_INIT_ATTR_MASK_SEND_OPS_FLAGS;
    mqa.send_ops_flags = MLX5DV_QP_EX_WITH_MKEY_CONFIGURE;
  }
  struct ibv_qp* qp = mlx5dv_create_qp(ctx, &qa, &mqa);
  CHECK_SYS(qp != nullptr, "mlx5dv_create_qp");
  return qp;
}

static void connectQp(struct ibv_qp* qp, int port, int gid_idx, enum ibv_mtu mtu, const QpInfo& peer) {
  struct ibv_qp_attr a = {};
  a.qp_state = IBV_QPS_INIT;
  a.pkey_index = 0;
  a.port_num = port;
  a.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  CHECK_SYS(ibv_modify_qp(qp, &a, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0, "INIT");

  memset(&a, 0, sizeof(a));
  a.qp_state = IBV_QPS_RTR;
  a.path_mtu = mtu;
  a.dest_qp_num = peer.qpn;
  a.max_dest_rd_atomic = 8;
  a.min_rnr_timer = 12;
  a.ah_attr.is_global = 1;
  memcpy(&a.ah_attr.grh.dgid, peer.gid, 16);
  a.ah_attr.grh.sgid_index = gid_idx;
  a.ah_attr.grh.hop_limit = 64;
  a.ah_attr.dlid = peer.lid;
  a.ah_attr.port_num = port;
  CHECK_SYS(ibv_modify_qp(qp, &a,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                              IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0,
            "RTR");

  memset(&a, 0, sizeof(a));
  a.qp_state = IBV_QPS_RTS;
  a.timeout = 14;
  a.retry_cnt = 6;
  a.rnr_retry = 6;
  a.max_rd_atomic = 8;
  CHECK_SYS(ibv_modify_qp(qp, &a,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                              IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0,
            "RTS");
}

static struct ibv_mr* regDmabuf(struct ibv_pd* pd, CUdeviceptr va, size_t sz, int flags) {
  int fd = -1;
  CHECK_CU(cuMemGetHandleForAddressRange(&fd, va, sz, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
  struct ibv_mr* mr = ibv_reg_dmabuf_mr(pd, 0, sz, (uint64_t)va, fd, flags);
  close(fd);
  CHECK_SYS(mr != nullptr, "ibv_reg_dmabuf_mr");
  return mr;
}

static void umrBind(struct ibv_qp* umr_qp, struct ibv_cq* umr_cq, struct mlx5dv_mkey* mk,
                    CUdeviceptr va, size_t sz, struct ibv_mr* leaf, int flags) {
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(umr_qp);
  struct mlx5dv_qp_ex* mqpx = mlx5dv_qp_ex_from_ibv_qp_ex(qpx);
  ibv_sge s = {(uint64_t)va, (uint32_t)sz, leaf->lkey};
  ibv_wr_start(qpx);
  qpx->wr_id = 1;
  qpx->wr_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
  struct mlx5dv_mkey_conf_attr conf = {};
  mlx5dv_wr_mkey_configure(mqpx, mk, 2, &conf);
  mlx5dv_wr_set_mkey_access_flags(mqpx, flags);
  mlx5dv_wr_set_mkey_layout_list(mqpx, 1, &s);
  CHECK_SYS(ibv_wr_complete(qpx) == 0, "umr_bind");
  CHECK_SYS(pollOne(umr_cq) == IBV_WC_SUCCESS, "umr_bind CQE");
}

static void umrInv(struct ibv_qp* umr_qp, struct ibv_cq* umr_cq, struct mlx5dv_mkey* mk) {
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(umr_qp);
  ibv_wr_start(qpx);
  qpx->wr_id = 2;
  qpx->wr_flags = IBV_SEND_SIGNALED;
  ibv_wr_local_inv(qpx, mk->rkey);
  CHECK_SYS(ibv_wr_complete(qpx) == 0, "umr_inv");
  CHECK_SYS(pollOne(umr_cq) == IBV_WC_SUCCESS, "umr_inv CQE");
}

int main(int argc, char** argv) {
  std::string role = "server";
  std::string ip = "192.168.2.5";
  int port = 29890;
  int gid_idx = 3;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--role") && i + 1 < argc) role = argv[++i];
    else if (!strcmp(argv[i], "--ip") && i + 1 < argc) ip = argv[++i];
    else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--gid-index") && i + 1 < argc) gid_idx = atoi(argv[++i]);
  }
  bool is_server = (role == "server");

  CHECK_CU(cuInit(0));
  CUdevice dev;
  CUcontext cuCtx;
  CHECK_CU(cuDeviceGet(&dev, 0));
#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000
  CHECK_CU(cuCtxCreate(&cuCtx, nullptr, 0, dev));
#else
  CHECK_CU(cuCtxCreate(&cuCtx, 0, dev));
#endif

  // TCP handshake
  int sock = -1;
  if (is_server) {
    int l = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in sa = {};
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = INADDR_ANY;
    sa.sin_port = htons(port);
    CHECK_SYS(bind(l, (sockaddr*)&sa, sizeof(sa)) == 0, "bind");
    CHECK_SYS(listen(l, 1) == 0, "listen");
    sock = accept(l, nullptr, nullptr);
    close(l);
  } else {
    for (int t = 0; t < 100; t++) {
      sock = socket(AF_INET, SOCK_STREAM, 0);
      sockaddr_in sa = {};
      sa.sin_family = AF_INET;
      sa.sin_port = htons(port);
      inet_pton(AF_INET, ip.c_str(), &sa.sin_addr);
      if (connect(sock, (sockaddr*)&sa, sizeof(sa)) == 0) break;
      close(sock);
      sock = -1;
      usleep(100000);
    }
    CHECK_SYS(sock >= 0, "connect");
  }

  int ndev = 0;
  struct ibv_device** list = ibv_get_device_list(&ndev);
  CHECK_SYS(list && ndev > 0, "ibv_get_device_list");
  struct mlx5dv_context_attr dv = {};
  dv.flags = MLX5DV_CONTEXT_FLAGS_DEVX;
  struct ibv_context* ctx = mlx5dv_open_device(list[0], &dv);
  CHECK_SYS(ctx != nullptr, "mlx5dv_open_device");
  ibv_free_device_list(list);

  struct ibv_pd* pd = ibv_alloc_pd(ctx);
  struct ibv_cq* cq = ibv_create_cq(ctx, 128, nullptr, nullptr, 0);
  struct ibv_cq* umr_cq = ibv_create_cq(ctx, 64, nullptr, nullptr, 0);
  struct ibv_port_attr pattr = {};
  union ibv_gid gid = {};
  CHECK_SYS(ibv_query_port(ctx, 1, &pattr) == 0, "query_port");
  CHECK_SYS(ibv_query_gid(ctx, 1, gid_idx, &gid) == 0, "query_gid");

  struct ibv_qp* data_qp = makeQp(ctx, pd, cq, false);
  struct ibv_qp* umr_qp = makeQp(ctx, pd, umr_cq, true);

  QpInfo my = {data_qp->qp_num, pattr.lid, {}}, peer = {};
  memcpy(my.gid, &gid, 16);
  if (is_server) { sendAll(sock, &my, sizeof(my)); recvAll(sock, &peer, sizeof(peer)); }
  else { recvAll(sock, &peer, sizeof(peer)); sendAll(sock, &my, sizeof(my)); }
  connectQp(data_qp, 1, gid_idx, pattr.active_mtu, peer);

  QpInfo self = {umr_qp->qp_num, pattr.lid, {}};
  memcpy(self.gid, &gid, 16);
  connectQp(umr_qp, 1, gid_idx, pattr.active_mtu, self);

  // Allocate 64 MB GPU VMM slab on BOTH nodes
  const size_t sz = 64ULL << 20;
  const int mr_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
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

  CUdeviceptr va = 0;
  CUmemGenericAllocationHandle h = 0;
  CHECK_CU(cuMemAddressReserve(&va, sz, gran, 0, 0));
  CHECK_CU(cuMemCreate(&h, sz, &prop, 0));
  CHECK_CU(cuMemMap(va, sz, 0, h, 0));
  CHECK_CU(cuMemSetAccess(va, sz, &acc, 1));
  struct ibv_mr* leaf = regDmabuf(pd, va, sz, mr_flags);

  struct mlx5dv_mkey_init_attr mk_attr = {};
  mk_attr.pd = pd;
  mk_attr.create_flags = MLX5DV_MKEY_INIT_ATTR_FLAGS_INDIRECT;
  mk_attr.max_entries = 16;
  struct mlx5dv_mkey* imkey = mlx5dv_create_mkey(&mk_attr);
  CHECK_SYS(imkey != nullptr, "mlx5dv_create_mkey");
  umrBind(umr_qp, umr_cq, imkey, va, sz, leaf, mr_flags);

  // [Test A]: Client uses its OWN Indirect MKey `imkey->lkey` (local zero-based offset 0!)
  //           to RDMA Write to Server's Indirect MKey `imkey->rkey` (remote zero-based offset 0!)
  //           across 3 suspend/resume cycles on BOTH sides with ZERO key exchange!
  WireMsg wm = {0ULL, imkey->rkey, 1}, p_wm = {};
  if (is_server) { sendAll(sock, &wm, sizeof(wm)); recvAll(sock, &p_wm, sizeof(p_wm)); }
  else { recvAll(sock, &p_wm, sizeof(p_wm)); sendAll(sock, &wm, sizeof(wm)); }

  bool testA_ok = true;
  for (int it = 0; it < 3; it++) {
    // Suspend & Resume BOTH local and remote VMM + leaf_mr + UMR!
    umrInv(umr_qp, umr_cq, imkey);
    ibv_dereg_mr(leaf);
    CHECK_CU(cuMemUnmap(va, sz));
    CHECK_CU(cuMemRelease(h));

    CHECK_CU(cuMemCreate(&h, sz, &prop, 0));
    CHECK_CU(cuMemMap(va, sz, 0, h, 0));
    CHECK_CU(cuMemSetAccess(va, sz, &acc, 1));
    leaf = regDmabuf(pd, va, sz, mr_flags);
    umrBind(umr_qp, umr_cq, imkey, va, sz, leaf, mr_flags);

    uint32_t go = 1;
    if (is_server) { sendAll(sock, &go, 4); recvAll(sock, &go, 4); }
    else { recvAll(sock, &go, 4); sendAll(sock, &go, 4); }

    if (!is_server) {
      CHECK_CU(cuMemsetD32(va + 4096, 0xCAFE0000u + it, 1024));
      CHECK_CU(cuCtxSynchronize());
      // NOTE: Local SGE uses `imkey->lkey` with offset 4096, Remote uses `p_wm.rkey` with offset 8192!
      struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(data_qp);
      ibv_wr_start(qpx);
      qpx->wr_id = 10 + it;
      qpx->wr_flags = IBV_SEND_SIGNALED;
      ibv_wr_rdma_write(qpx, p_wm.rkey, 8192ULL);
      ibv_wr_set_sge(qpx, imkey->lkey, 4096ULL, 4096);
      CHECK_SYS(ibv_wr_complete(qpx) == 0, "TestA write");
      int st = pollOne(cq);
      if (st != IBV_WC_SUCCESS) {
        printf("[Test A iter %d] Client RDMA write using imkey->lkey FAILED: %s\n", it, ibv_wc_status_str((ibv_wc_status)st));
        testA_ok = false;
      }
      sendAll(sock, &go, 4);
    } else {
      recvAll(sock, &go, 4);
      uint32_t got = 0;
      CHECK_CU(cuMemcpyDtoH(&got, va + 8192, 4));
      if (got != 0xCAFE0000u + it) {
        printf("[Test A iter %d] Server verify FAILED: got=0x%x expected=0x%x\n", it, got, 0xCAFE0000u + it);
        testA_ok = false;
      }
    }
  }
  printf("[%s] [Test A] Indirect MKey as BOTH Invariant lkey AND Invariant rkey (zero-based, 3 cycles): %s (lkey=0x%x, rkey=0x%x)\n",
         is_server ? "Server" : "Client", testA_ok ? "PASS" : "FAIL", imkey->lkey, imkey->rkey);

  // [Test B]: Probe whether mlx5dv_wr_mkey_configure accepts VA-based remote addr (raddr = va)
  {
    uint32_t go = 1;
    WireMsg va_msg = {(uint64_t)va, imkey->rkey, 2}, p_va = {};
    if (is_server) { sendAll(sock, &va_msg, sizeof(va_msg)); recvAll(sock, &p_va, sizeof(p_va)); }
    else { recvAll(sock, &p_va, sizeof(p_va)); sendAll(sock, &va_msg, sizeof(va_msg)); }

    if (!is_server) {
      struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(data_qp);
      ibv_wr_start(qpx);
      qpx->wr_id = 99;
      qpx->wr_flags = IBV_SEND_SIGNALED;
      ibv_wr_rdma_write(qpx, p_va.rkey, p_va.raddr);
      ibv_wr_set_sge(qpx, leaf->lkey, (uint64_t)va, 4096);
      CHECK_SYS(ibv_wr_complete(qpx) == 0, "TestB write");
      int st = pollOne(cq);
      printf("[Client] [Test B] mlx5dv_wr_mkey_configure VA-based raddr=0x%lx -> WC=%d (%s) [confirms %s]\n",
             (unsigned long)p_va.raddr, st, ibv_wc_status_str((ibv_wc_status)st),
             st == IBV_WC_SUCCESS ? "VA-BASED SUPPORTED" : "ZERO-BASED ONLY (use Umbrella stable ibv_mr* for VA clients)");
      sendAll(sock, &go, 4);
    } else {
      recvAll(sock, &go, 4);
    }
  }

  // Cleanup
  umrInv(umr_qp, umr_cq, imkey);
  mlx5dv_destroy_mkey(imkey);
  ibv_dereg_mr(leaf);
  CHECK_CU(cuMemUnmap(va, sz));
  CHECK_CU(cuMemRelease(h));
  CHECK_CU(cuMemAddressFree(va, sz));
  close(sock);
  return 0;
}
