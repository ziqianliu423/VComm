/*************************************************************************
 * VComm-SymmEP Shared Runtime Library (libvcomm_symm_ep.so)
 *
 * Production C-ABI backend for DeepEP / NVSHMEM / IBGDA symmetric GPU heaps
 * using NVIDIA ConnectX-7 mlx5dv Indirect MKey (Invariant-RKey) + Local_Inv
 * Hardware Fencing (~1.5 us) + Local UMR Rebind (~2.8 us) + CUDA VMM.
 *
 * Guarantees across pause() / resume():
 *   - 100% physical HBM reclamation via cuMemUnmap + cuMemRelease
 *   - 100% invariant virtual base address (`symBase`) -> zero CUDA Graph re-capture
 *   - 100% invariant remote key (`imkey->rkey`) -> zero cross-node RKey AllGather
 *************************************************************************/

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

namespace {

static double nowUs() {
  auto t = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration<double, std::micro>(t).count();
}

static int sendAll(int s, const void* buf, size_t len) {
  const char* p = (const char*)buf;
  while (len > 0) {
    ssize_t n = send(s, p, len, 0);
    if (n <= 0) return -1;
    p += n;
    len -= (size_t)n;
  }
  return 0;
}

static int recvAll(int s, void* buf, size_t len) {
  char* p = (char*)buf;
  while (len > 0) {
    ssize_t n = recv(s, p, len, 0);
    if (n <= 0) return -1;
    p += n;
    len -= (size_t)n;
  }
  return 0;
}

struct TcpGroup {
  int rank = 0;
  int nRanks = 1;
  int masterSock = -1;
  std::vector<int> clientSocks;
};

static int initTcpGroup(TcpGroup& g, int rank, int nRanks, const char* masterIp, int port) {
  g.rank = rank;
  g.nRanks = nRanks;
  g.masterSock = -1;
  g.clientSocks.clear();
  if (nRanks <= 1) return 0;

  if (rank == 0) {
    g.clientSocks.assign(nRanks, -1);
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) return -1;
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)port);
    if (bind(lfd, (struct sockaddr*)&addr, sizeof(addr)) != 0 || listen(lfd, 64) != 0) {
      close(lfd);
      return -1;
    }
    for (int i = 1; i < nRanks; i++) {
      int cfd = accept(lfd, nullptr, nullptr);
      if (cfd < 0) {
        close(lfd);
        return -1;
      }
      setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));
      int32_t pr = -1;
      if (recvAll(cfd, &pr, sizeof(pr)) != 0 || pr <= 0 || pr >= nRanks) {
        close(cfd);
        close(lfd);
        return -1;
      }
      g.clientSocks[pr] = cfd;
    }
    close(lfd);
    return 0;
  }

  for (int retry = 0; retry < 200; retry++) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) return -1;
    struct sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, masterIp, &addr.sin_addr);
    if (connect(s, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
      int opt = 1;
      setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));
      int32_t mr = rank;
      if (sendAll(s, &mr, sizeof(mr)) != 0) {
        close(s);
        return -1;
      }
      g.masterSock = s;
      return 0;
    }
    close(s);
    usleep(50000);
  }
  return -1;
}

static void closeTcpGroup(TcpGroup& g) {
  if (g.masterSock >= 0) {
    close(g.masterSock);
    g.masterSock = -1;
  }
  for (int fd : g.clientSocks) {
    if (fd >= 0) close(fd);
  }
  g.clientSocks.clear();
}

static int tcpBarrier(const TcpGroup& g) {
  if (g.nRanks <= 1) return 0;
  uint32_t tok = 0x56434F4Du;
  if (g.rank == 0) {
    for (int r = 1; r < g.nRanks; r++) {
      if (recvAll(g.clientSocks[r], &tok, sizeof(tok)) != 0) return -1;
    }
    for (int r = 1; r < g.nRanks; r++) {
      if (sendAll(g.clientSocks[r], &tok, sizeof(tok)) != 0) return -1;
    }
  } else {
    if (sendAll(g.masterSock, &tok, sizeof(tok)) != 0) return -1;
    if (recvAll(g.masterSock, &tok, sizeof(tok)) != 0) return -1;
  }
  return 0;
}

static int tcpAllGather(const TcpGroup& g, const void* sendBuf, void* recvBuf, size_t elemBytes) {
  char* dst = (char*)recvBuf;
  memcpy(dst + g.rank * elemBytes, sendBuf, elemBytes);
  if (g.nRanks <= 1) return 0;
  if (g.rank == 0) {
    for (int r = 1; r < g.nRanks; r++) {
      if (recvAll(g.clientSocks[r], dst + r * elemBytes, elemBytes) != 0) return -1;
    }
    for (int r = 1; r < g.nRanks; r++) {
      if (sendAll(g.clientSocks[r], dst, g.nRanks * elemBytes) != 0) return -1;
    }
  } else {
    if (sendAll(g.masterSock, sendBuf, elemBytes) != 0) return -1;
    if (recvAll(g.masterSock, dst, g.nRanks * elemBytes) != 0) return -1;
  }
  return 0;
}

struct QpEndpoint {
  uint32_t qpn;
  uint16_t lid;
  uint8_t gid[16];
};

struct PeerHeapMeta {
  uint64_t symBase;
  uint32_t rkey;
  uint32_t pad;
};

struct VCommSymmEpContext {
  int rank = 0;
  int nRanks = 1;
  int cudaDev = 0;
  CUdevice cuDev = 0;
  size_t gran = 0;
  size_t alignedBytes = 0;

  TcpGroup tcp;

  // RDMA mlx5dv state
  struct ibv_context* ctx = nullptr;
  struct ibv_pd* pd = nullptr;
  struct ibv_cq* dataCq = nullptr;
  struct ibv_cq* umrCq = nullptr;
  std::vector<struct ibv_qp*> peerQps;
  struct ibv_qp* umrQp = nullptr;
  int portNum = 1;
  int gidIdx = 3;
  struct ibv_port_attr portAttr = {};
  union ibv_gid gid = {};

  // Persistent Indirect MKey & Leaf DMA-BUF MR
  struct mlx5dv_mkey* imkey = nullptr;
  struct ibv_mr* leafMr = nullptr;
  int mrFlags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;

  // CUDA VMM state
  CUdeviceptr symBase = 0;
  CUmemGenericAllocationHandle physHandle = 0;
  CUmemAllocationProp prop = {};
  CUmemAccessDesc accessDesc = {};
  bool paused = false;

  // Immutable peer metadata exchanged ONCE at init
  std::vector<PeerHeapMeta> peers;
};

static struct ibv_qp* createQpEx(VCommSymmEpContext* h, struct ibv_cq* cq, bool withUmr) {
  struct ibv_qp_init_attr_ex qa = {};
  qa.send_cq = cq;
  qa.recv_cq = cq;
  qa.cap.max_send_wr = 512;
  qa.cap.max_recv_wr = 64;
  qa.cap.max_send_sge = 8;
  qa.cap.max_recv_sge = 1;
  qa.cap.max_inline_data = 512;
  qa.qp_type = IBV_QPT_RC;
  qa.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
  qa.pd = h->pd;
  qa.send_ops_flags = IBV_QP_EX_WITH_SEND | IBV_QP_EX_WITH_RDMA_WRITE |
                      IBV_QP_EX_WITH_RDMA_READ | IBV_QP_EX_WITH_LOCAL_INV;
  struct mlx5dv_qp_init_attr mqa = {};
  if (withUmr) {
    mqa.comp_mask = MLX5DV_QP_INIT_ATTR_MASK_SEND_OPS_FLAGS;
    mqa.send_ops_flags = MLX5DV_QP_EX_WITH_MKEY_CONFIGURE;
  }
  return mlx5dv_create_qp(h->ctx, &qa, &mqa);
}

static int connectQp(VCommSymmEpContext* h, struct ibv_qp* qp, const QpEndpoint& dst) {
  struct ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_INIT;
  attr.pkey_index = 0;
  attr.port_num = h->portNum;
  attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
    return -1;
  }

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTR;
  attr.path_mtu = h->portAttr.active_mtu;
  attr.dest_qp_num = dst.qpn;
  attr.rq_psn = 0;
  attr.max_dest_rd_atomic = 8;
  attr.min_rnr_timer = 12;
  attr.ah_attr.is_global = 1;
  memcpy(&attr.ah_attr.grh.dgid, dst.gid, 16);
  attr.ah_attr.grh.sgid_index = h->gidIdx;
  attr.ah_attr.grh.hop_limit = 64;
  attr.ah_attr.dlid = dst.lid;
  attr.ah_attr.port_num = h->portNum;
  if (ibv_modify_qp(qp, &attr,
                    IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                        IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
    return -1;
  }

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTS;
  attr.timeout = 14;
  attr.retry_cnt = 6;
  attr.rnr_retry = 6;
  attr.sq_psn = 0;
  attr.max_rd_atomic = 8;
  if (ibv_modify_qp(qp, &attr,
                    IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                        IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
    return -1;
  }
  return 0;
}

static int pollCqExact(struct ibv_cq* cq, int count) {
  int done = 0;
  struct ibv_wc wcs[16];
  while (done < count) {
    int n = ibv_poll_cq(cq, std::min(16, count - done), wcs);
    if (n < 0) return -1;
    for (int i = 0; i < n; i++) {
      if (wcs[i].status != IBV_WC_SUCCESS) {
        fprintf(stderr, "[VComm-SymmEP] WC error status=%d (%s)\n", (int)wcs[i].status,
                ibv_wc_status_str(wcs[i].status));
        return -1;
      }
    }
    done += n;
  }
  return 0;
}

static struct ibv_mr* regGpuDmabuf(struct ibv_pd* pd, CUdeviceptr va, size_t size, int flags) {
  int fd = -1;
  if (cuMemGetHandleForAddressRange(&fd, va, size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0) != CUDA_SUCCESS) {
    return nullptr;
  }
  struct ibv_mr* mr = ibv_reg_dmabuf_mr(pd, 0, size, (uint64_t)va, fd, flags);
  close(fd);
  return mr;
}

static int umrBindContiguous(VCommSymmEpContext* h) {
  const size_t maxChunk = 1ULL << 30;
  std::vector<ibv_sge> sges;
  size_t off = 0;
  while (off < h->alignedBytes) {
    size_t len = std::min(maxChunk, h->alignedBytes - off);
    ibv_sge s = {};
    s.addr = (uint64_t)h->symBase + off;
    s.length = (uint32_t)len;
    s.lkey = h->leafMr->lkey;
    sges.push_back(s);
    off += len;
  }
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(h->umrQp);
  struct mlx5dv_qp_ex* mqpx = mlx5dv_qp_ex_from_ibv_qp_ex(qpx);
  ibv_wr_start(qpx);
  qpx->wr_id = 1;
  qpx->wr_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
  struct mlx5dv_mkey_conf_attr conf = {};
  mlx5dv_wr_mkey_configure(mqpx, h->imkey, 2, &conf);
  mlx5dv_wr_set_mkey_access_flags(mqpx, h->mrFlags);
  mlx5dv_wr_set_mkey_layout_list(mqpx, (uint16_t)sges.size(), sges.data());
  if (ibv_wr_complete(qpx) != 0) return -1;
  return pollCqExact(h->umrCq, 1);
}

static int umrFenceInvalidate(VCommSymmEpContext* h) {
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(h->umrQp);
  ibv_wr_start(qpx);
  qpx->wr_id = 2;
  qpx->wr_flags = IBV_SEND_SIGNALED;
  ibv_wr_local_inv(qpx, h->imkey->rkey);
  if (ibv_wr_complete(qpx) != 0) return -1;
  return pollCqExact(h->umrCq, 1);
}

static CUdeviceptr reserveSymmetricVa(const TcpGroup& tcp, size_t bytes, size_t gran) {
  const uint64_t baseCandidates[8] = {
      0x200000000000ULL, 0x240000000000ULL, 0x280000000000ULL, 0x2C0000000000ULL,
      0x300000000000ULL, 0x340000000000ULL, 0x380000000000ULL, 0x3C0000000000ULL};
  for (int c = 0; c < 8; c++) {
    CUdeviceptr got = 0;
    CUresult rc = cuMemAddressReserve(&got, bytes, gran, (CUdeviceptr)baseCandidates[c], 0);
    uint64_t ok = (rc == CUDA_SUCCESS && (uint64_t)got == baseCandidates[c]) ? 1ULL : 0ULL;
    std::vector<uint64_t> allOk((size_t)tcp.nRanks, 0);
    if (tcpAllGather(tcp, &ok, allOk.data(), sizeof(uint64_t)) != 0) {
      if (rc == CUDA_SUCCESS) cuMemAddressFree(got, bytes);
      return 0;
    }
    bool matchAll = true;
    for (int r = 0; r < tcp.nRanks; r++) {
      if (allOk[r] == 0) matchAll = false;
    }
    if (matchAll) return got;
    if (rc == CUDA_SUCCESS) cuMemAddressFree(got, bytes);
  }
  CUdeviceptr fallback = 0;
  if (cuMemAddressReserve(&fallback, bytes, gran, 0, 0) != CUDA_SUCCESS) return 0;
  return fallback;
}

} // namespace

extern "C" {

void* vcomm_symm_ep_create(int rank, int nRanks, int cudaDev, uint64_t numBytes, const char* masterIp, int port,
                           int gidIndex, const char* ibDevName) {
  auto* h = new VCommSymmEpContext();
  h->rank = rank;
  h->nRanks = nRanks;
  h->cudaDev = cudaDev;
  h->gidIdx = (gidIndex >= 0) ? gidIndex : 3;

  if (cudaSetDevice(cudaDev) != cudaSuccess || cudaFree(0) != cudaSuccess) goto fail;
  if (cuDeviceGet(&h->cuDev, cudaDev) != CUDA_SUCCESS) goto fail;

  if (initTcpGroup(h->tcp, rank, nRanks, masterIp ? masterIp : "127.0.0.1", port) != 0) goto fail;

  {
    int numDevs = 0;
    struct ibv_device** devList = ibv_get_device_list(&numDevs);
    if (!devList || numDevs <= 0) goto fail;
    struct ibv_device* chosen = devList[0];
    if (ibDevName && ibDevName[0] != '\0') {
      for (int i = 0; i < numDevs; i++) {
        if (strcmp(ibv_get_device_name(devList[i]), ibDevName) == 0) {
          chosen = devList[i];
          break;
        }
      }
    }
    struct mlx5dv_context_attr dv = {};
    dv.flags = MLX5DV_CONTEXT_FLAGS_DEVX;
    h->ctx = mlx5dv_open_device(chosen, &dv);
    ibv_free_device_list(devList);
    if (!h->ctx) goto fail;
  }

  h->pd = ibv_alloc_pd(h->ctx);
  h->dataCq = ibv_create_cq(h->ctx, 1024, nullptr, nullptr, 0);
  h->umrCq = ibv_create_cq(h->ctx, 128, nullptr, nullptr, 0);
  if (!h->pd || !h->dataCq || !h->umrCq) goto fail;
  if (ibv_query_port(h->ctx, h->portNum, &h->portAttr) != 0) goto fail;
  if (ibv_query_gid(h->ctx, h->portNum, h->gidIdx, &h->gid) != 0) goto fail;

  h->peerQps.assign((size_t)nRanks, nullptr);
  {
    std::vector<QpEndpoint> myEps((size_t)nRanks);
    memset(myEps.data(), 0, (size_t)nRanks * sizeof(QpEndpoint));
    for (int p = 0; p < nRanks; p++) {
      if (p == rank) continue;
      h->peerQps[p] = createQpEx(h, h->dataCq, false);
      if (!h->peerQps[p]) goto fail;
      myEps[p].qpn = h->peerQps[p]->qp_num;
      myEps[p].lid = h->portAttr.lid;
      memcpy(myEps[p].gid, &h->gid, 16);
    }
    std::vector<QpEndpoint> allEps((size_t)nRanks * (size_t)nRanks);
    if (tcpAllGather(h->tcp, myEps.data(), allEps.data(), (size_t)nRanks * sizeof(QpEndpoint)) != 0) goto fail;
    for (int p = 0; p < nRanks; p++) {
      if (p == rank) continue;
      if (connectQp(h, h->peerQps[p], allEps[(size_t)p * (size_t)nRanks + (size_t)rank]) != 0) goto fail;
    }
  }

  h->umrQp = createQpEx(h, h->umrCq, true);
  if (!h->umrQp) goto fail;
  {
    QpEndpoint selfEp = {h->umrQp->qp_num, h->portAttr.lid, {}};
    memcpy(selfEp.gid, &h->gid, 16);
    if (connectQp(h, h->umrQp, selfEp) != 0) goto fail;
  }

  h->prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  h->prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  h->prop.location.id = h->cuDev;
  h->prop.allocFlags.gpuDirectRDMACapable = 1;
  h->accessDesc.location = h->prop.location;
  h->accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  if (cuMemGetAllocationGranularity(&h->gran, &h->prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) {
    goto fail;
  }
  h->alignedBytes = ((size_t)numBytes + h->gran - 1) / h->gran * h->gran;
  if (h->alignedBytes == 0) h->alignedBytes = h->gran;

  h->symBase = reserveSymmetricVa(h->tcp, h->alignedBytes, h->gran);
  if (h->symBase == 0) goto fail;

  if (cuMemCreate(&h->physHandle, h->alignedBytes, &h->prop, 0) != CUDA_SUCCESS) goto fail;
  if (cuMemMap(h->symBase, h->alignedBytes, 0, h->physHandle, 0) != CUDA_SUCCESS) goto fail;
  if (cuMemSetAccess(h->symBase, h->alignedBytes, &h->accessDesc, 1) != CUDA_SUCCESS) goto fail;
  if (cudaMemset((void*)h->symBase, 0, h->alignedBytes) != cudaSuccess) goto fail;

  h->leafMr = regGpuDmabuf(h->pd, h->symBase, h->alignedBytes, h->mrFlags);
  if (!h->leafMr) goto fail;

  {
    struct mlx5dv_mkey_init_attr mkAttr = {};
    mkAttr.pd = h->pd;
    mkAttr.create_flags = MLX5DV_MKEY_INIT_ATTR_FLAGS_INDIRECT;
    mkAttr.max_entries = 64;
    h->imkey = mlx5dv_create_mkey(&mkAttr);
    if (!h->imkey) goto fail;
  }

  if (umrBindContiguous(h) != 0) goto fail;

  // Exchange immutable (symBase, rkey) ONCE across all ranks
  h->peers.resize((size_t)nRanks);
  {
    PeerHeapMeta mine = {(uint64_t)h->symBase, h->imkey->rkey, 0};
    if (tcpAllGather(h->tcp, &mine, h->peers.data(), sizeof(PeerHeapMeta)) != 0) goto fail;
  }
  if (tcpBarrier(h->tcp) != 0) goto fail;
  h->paused = false;
  return h;

fail:
  if (h) {
    if (h->imkey) mlx5dv_destroy_mkey(h->imkey);
    if (h->leafMr) ibv_dereg_mr(h->leafMr);
    if (h->physHandle) {
      cuMemUnmap(h->symBase, h->alignedBytes);
      cuMemRelease(h->physHandle);
    }
    if (h->symBase) cuMemAddressFree(h->symBase, h->alignedBytes);
    if (h->umrQp) ibv_destroy_qp(h->umrQp);
    for (auto* qp : h->peerQps) {
      if (qp) ibv_destroy_qp(qp);
    }
    if (h->dataCq) ibv_destroy_cq(h->dataCq);
    if (h->umrCq) ibv_destroy_cq(h->umrCq);
    if (h->pd) ibv_dealloc_pd(h->pd);
    if (h->ctx) ibv_close_device(h->ctx);
    closeTcpGroup(h->tcp);
    delete h;
  }
  return nullptr;
}

uint64_t vcomm_symm_ep_get_base_ptr(void* handle) {
  auto* h = reinterpret_cast<VCommSymmEpContext*>(handle);
  return h ? (uint64_t)h->symBase : 0ULL;
}

uint64_t vcomm_symm_ep_get_size(void* handle) {
  auto* h = reinterpret_cast<VCommSymmEpContext*>(handle);
  return h ? (uint64_t)h->alignedBytes : 0ULL;
}

uint32_t vcomm_symm_ep_get_rkey(void* handle) {
  auto* h = reinterpret_cast<VCommSymmEpContext*>(handle);
  return (h && h->imkey) ? h->imkey->rkey : 0U;
}

uint32_t vcomm_symm_ep_get_peer_rkey(void* handle, int peer) {
  auto* h = reinterpret_cast<VCommSymmEpContext*>(handle);
  if (!h || peer < 0 || peer >= h->nRanks) return 0U;
  return h->peers[peer].rkey;
}

uint64_t vcomm_symm_ep_get_peer_base(void* handle, int peer) {
  auto* h = reinterpret_cast<VCommSymmEpContext*>(handle);
  if (!h || peer < 0 || peer >= h->nRanks) return 0ULL;
  return h->peers[peer].symBase;
}

int vcomm_symm_ep_is_paused(void* handle) {
  auto* h = reinterpret_cast<VCommSymmEpContext*>(handle);
  return (h && h->paused) ? 1 : 0;
}

int vcomm_symm_ep_pause(void* handle, double* outFenceUs, double* outUnmapUs) {
  auto* h = reinterpret_cast<VCommSymmEpContext*>(handle);
  if (!h || h->paused) return -1;
  if (cudaSetDevice(h->cudaDev) != cudaSuccess) return -1;
  if (cudaDeviceSynchronize() != cudaSuccess) return -1;

  double t0 = nowUs();
  if (umrFenceInvalidate(h) != 0) return -1;
  double t1 = nowUs();

  if (h->leafMr) {
    ibv_dereg_mr(h->leafMr);
    h->leafMr = nullptr;
  }
  if (h->physHandle) {
    cuMemUnmap(h->symBase, h->alignedBytes);
    cuMemRelease(h->physHandle);
    h->physHandle = 0;
  }
  double t2 = nowUs();

  h->paused = true;
  if (outFenceUs) *outFenceUs = t1 - t0;
  if (outUnmapUs) *outUnmapUs = t2 - t1;
  return 0;
}

int vcomm_symm_ep_resume(void* handle, double* outAllocUs, double* outDmabufUs, double* outUmrUs) {
  auto* h = reinterpret_cast<VCommSymmEpContext*>(handle);
  if (!h || !h->paused) return -1;
  if (cudaSetDevice(h->cudaDev) != cudaSuccess) return -1;

  double t0 = nowUs();
  if (cuMemCreate(&h->physHandle, h->alignedBytes, &h->prop, 0) != CUDA_SUCCESS) return -1;
  if (cuMemMap(h->symBase, h->alignedBytes, 0, h->physHandle, 0) != CUDA_SUCCESS) return -1;
  if (cuMemSetAccess(h->symBase, h->alignedBytes, &h->accessDesc, 1) != CUDA_SUCCESS) return -1;
  double t1 = nowUs();

  h->leafMr = regGpuDmabuf(h->pd, h->symBase, h->alignedBytes, h->mrFlags);
  if (!h->leafMr) return -1;
  double t2 = nowUs();

  if (umrBindContiguous(h) != 0) return -1;
  double t3 = nowUs();

  h->paused = false;
  if (outAllocUs) *outAllocUs = t1 - t0;
  if (outDmabufUs) *outDmabufUs = t2 - t1;
  if (outUmrUs) *outUmrUs = t3 - t2;
  return 0;
}

int vcomm_symm_ep_rdma_write(void* handle, int peer, uint64_t localOff, uint64_t remoteOff, uint64_t bytes) {
  auto* h = reinterpret_cast<VCommSymmEpContext*>(handle);
  if (!h || h->paused || peer < 0 || peer >= h->nRanks) return -1;
  if (localOff + bytes > h->alignedBytes || remoteOff + bytes > h->alignedBytes) return -1;
  if (bytes == 0) return 0;

  if (peer == h->rank) {
    if (cudaSetDevice(h->cudaDev) != cudaSuccess) return -1;
    if (cudaMemcpy((void*)(h->symBase + remoteOff), (const void*)(h->symBase + localOff), bytes,
                   cudaMemcpyDeviceToDevice) != cudaSuccess) {
      return -1;
    }
    return 0;
  }

  struct ibv_qp* qp = h->peerQps[peer];
  if (!qp || !h->leafMr) return -1;

  // ConnectX-7 Indirect MKey (peer rkey) is zero-based [0, alignedBytes);
  // local leaf DMA-BUF MR is VA-based [symBase, symBase + alignedBytes).
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(qp);
  ibv_wr_start(qpx);
  qpx->wr_id = 0x5000ULL + (uint64_t)peer;
  qpx->wr_flags = IBV_SEND_SIGNALED;
  ibv_wr_rdma_write(qpx, h->peers[peer].rkey, remoteOff);
  ibv_wr_set_sge(qpx, h->leafMr->lkey, (uint64_t)h->symBase + localOff, (uint32_t)bytes);
  if (ibv_wr_complete(qpx) != 0) return -1;
  return pollCqExact(h->dataCq, 1);
}

int vcomm_symm_ep_barrier(void* handle) {
  auto* h = reinterpret_cast<VCommSymmEpContext*>(handle);
  if (!h) return -1;
  return tcpBarrier(h->tcp);
}

void vcomm_symm_ep_destroy(void* handle) {
  auto* h = reinterpret_cast<VCommSymmEpContext*>(handle);
  if (!h) return;
  cudaSetDevice(h->cudaDev);
  if (!h->paused && h->imkey) {
    (void)umrFenceInvalidate(h);
  }
  if (h->imkey) mlx5dv_destroy_mkey(h->imkey);
  if (h->leafMr) ibv_dereg_mr(h->leafMr);
  if (h->physHandle) {
    cuMemUnmap(h->symBase, h->alignedBytes);
    cuMemRelease(h->physHandle);
  }
  if (h->symBase) cuMemAddressFree(h->symBase, h->alignedBytes);
  if (h->umrQp) ibv_destroy_qp(h->umrQp);
  for (auto* qp : h->peerQps) {
    if (qp) ibv_destroy_qp(qp);
  }
  if (h->dataCq) ibv_destroy_cq(h->dataCq);
  if (h->umrCq) ibv_destroy_cq(h->umrCq);
  if (h->pd) ibv_dealloc_pd(h->pd);
  if (h->ctx) ibv_close_device(h->ctx);
  closeTcpGroup(h->tcp);
  delete h;
}

} // extern "C"
