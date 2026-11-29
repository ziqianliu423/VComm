# VComm Motivation 实验 M2 详细方案文档（4×8 NVIDIA H20 / 32 GPUs）

> **文档定位**：本文档为论文 **§2.2 底层解剖（M2：现有通信栈的 2 MiB VMM 膨胀、千级对象碎片化与单机 8 卡驱动锁争用）** 的完整可执行实验方案。  
> **与 M1 的清晰分工**：  
> - **M1（§2.1，Fig. 1）** 已在 4×8 H20 上通过 `No-Offload` / `AMem` / `Full-Teardown` 三方案对比，完整展示了双向显存泄露（`AMem` 泄露 85%–90% 跨机 RDMA 与 100% DeepEP 对称堆）以及 `Full-Teardown` 的重建/CUDA Graph 重捕捉瓶颈，并在 §2.1 正文中同步阐明了 `ib_umem_dmabuf` 锁页与 `ibv_rereg_mr (EINVAL)` / `RKey` 漂移两大内核/NIC 障碍（无需再单设 M2a / M2b 独立实验）。  
> - **M2（§2.2，Fig. 2）** 进一步下探至**现有原生通信栈的内存分配结构与运行时行为**——**100% 纯测现有原生系统（`Upstream NCCL 2.32.7`、`Ant AMem`、原生 32 卡 PyTorch / Megatron-LM / DeepEP），0 行我方代码，零剧透**——揭示即使绕开锁页问题，现有“逐对象 VMM + 逐对象 MR”范式也深陷 2 MiB 写放大、千级碎片化与单机 8 卡驱动锁争用的泥潭。

---

## 一、M2 三个递进式子实验总览

| 子实验 | 核心问题 | 被测原生对象（0 行我方代码） | 核心指标与预期发现 |
| :--- | :--- | :--- | :--- |
| **M2-1** | 2 MiB VMM 对齐对原生通信卸载造成多大空间膨胀与 PCIe 写放大？ | 原生 `Upstream NCCL 2.32.7` + `Ant AMem`（32 卡 4D/5D 正交组 + $K=1,2,4,8$ 扫描） | 控制面有效载荷仅 **~400–800 KB**，被 VMM 2 MiB 膨胀为 **~800 MB–1.2+ GiB（~1,800×–2,200× 写放大）**；原生 `NCCL 2.32.7` 仅卸 ~13% 本地块即耗 **>700 ms**（等效带宽仅 **~1 GiB/s**） |
| **M2-2** | 真实 32 卡训推双栈的底层通信对象究竟有多碎、语义占比如何？ | 原生 32 卡 `Megatron-LM + DeepEP` (Train) 与 `vLLM/SGLang` (Rollout) | 单卡切碎为 **~1,000+ VMM 块**、**~1,280+ NIC MR**、**上百个机内 8 卡 NVLink P2P IPC 句柄**；其中 **`<64 KB` 控制小块占对象数 30%–45% 但有效数据 <0.05%**，而 **90%+ 显存实质为静止即弃的无状态 `Scratch`** |
| **M2-3** | 单机 8 卡并发执行原生逐块卸载时，主机驱动/内核锁争用有多严重？ | 跨 2 台 H20 精确控制变量配对，单台内并发拉起 **$P \in \{1, 2, 4, 8\}$** 卡原生 `NCCL 2.32.7` / `AMem` | 单卡负载严格一致下，并发卡数从 `1 → 8` 导致原生逐块卸载延迟膨胀 **2×–4×+**（Straggler 最慢卡更惨），实锤 NVIDIA RM 锁与 Linux `mmap_lock` 排队恶化 |

---

## 二、统一测试底座与零侵入只读探针准备

### 2.1 4×8 H20 环境检查清单
在 4 台 H20 服务器上跑数前必须确认以下配置完全一致：
1. `ulimit -l` 输出 `unlimited`；
2. `nvidia-smi topo -m` 与 `ibdev2netdev` 核对 GPU–NIC 亲和绑定，并通过 `numactl` / `taskset` 将每个 GPU 进程绑定至其本地 NUMA 节点的专属 CPU 核（**尤其对 M2-3 至关重要，确保不会因 CPU 核竞争污染驱动锁测量！**）；
3. 统一原生环境变量：`NCCL_CUMEM_ENABLE=1`、`NCCL_NET_GDR_LEVEL=SYS`（RoCE 集群同时核对 `NCCL_IB_GID_INDEX` 与 `NCCL_SOCKET_IFNAME`）；
4. 被测原生二进制：
   - 未修改官方 **`Upstream NCCL v2.32.7`**（`libnccl.so.2.32.7`）；
   - 未修改蚂蚁开源 **`Ant ASystem AMem`**（`NCCL v2.27.5-1 + libamem_nccl.so`，`AMEM_ENABLE=1`）；
   - 原生 32 卡 `PyTorch + Megatron-LM + DeepEP + vLLM/SGLang`。

### 2.2 轻量只读采集探针设计（`libm2_audit_probe.so`，~80 行 C++）
为做到 **0 修改任何被测库源码、100% 精确统计原生底层分配与系统调用**，编写一个极薄 `LD_PRELOAD` 只读审计库，仅做计数与直方图记录（不改变任何分配/注册行为，测延迟时关闭探针以防引入统计扰动）：

| 拦截符号 | 采集内容 | 服务子实验 |
| :--- | :--- | :---: |
| `cuMemCreate` / `cuMemMap` / `cuMemUnmap` / `cuMemRelease` | 每次物理分配的 `aligned_size`、总调用次数、单次调用耗时（`clock_gettime`） | M2-1 / M2-2 / M2-3 |
| `cuMemExportToShareableHandle` / `cuMemImportFromShareableHandle` | 机内 8 卡 NVLink P2P IPC 导出/导入总次数及句柄类型（`POSIX_FD` vs Hopper `FABRIC`） | M2-2 |
| `ibv_reg_dmabuf_mr` / `ibv_reg_mr` / `ibv_dereg_mr` | NIC 侧 MR 注册总次数、尺寸分布、休眠前后存活数（辅以 `rdma res show mr` 交叉校验） | M2-2 |
| `cudaHostAlloc` / `cudaMemcpy` / `cudaMemcpyAsync` | 原生休眠/唤醒阶段真实发生的 `D2H / H2D` PCIe 拷贝总字节数与调用次数 | M2-1 / M2-3 |
| 原生 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ALLOC` 日志解析 | 精确提取 NCCL 每次内部请求的**原始未对齐字节数 `requested_bytes`**（Live Payload）与内存语义标签（`Offload / Scratch / Persist`） | M2-1 / M2-2 |

> **关键严谨性原则**：**对象计数/字节审计**（挂 `libm2_audit_probe.so` 或 `NCCL_DEBUG=INFO`）与**端到端延迟测量**（关闭所有探针与 `DEBUG` 日志）必须**分两趟独立跑**，杜绝探针或日志打印拖慢时间测量！

---

## 三、M2-1 详细方案：2 MiB VMM 写放大与原生卸载低效实测

### 3.1 实验设置
- **拓扑与组数**：
  1. **主配置（4×8 = 32 卡真实 4D/5D 正交并行）**：每卡初始化 `TP=4, PP=2, DP=4, EP=8, CP=2, World=32` + Rollout 通信组（共 6–8 个独立 `ncclComm_t`），对每组跑 `AllReduce + P2P Send/Recv + AlltoAll` 完成通道懒分配；
  2. **梯度扫描（32 卡上扫通信组数 $K \in \{1, 2, 4, 8\}$）**：验证 2 MiB 控制面膨胀量、PCIe 拷贝量及原生卸载耗时随并行组数 $K$ 的线性恶化规律。
- **对比原生系统**：`Upstream NCCL 2.32.7` 与 `Ant ASystem AMem`。

### 3.2 采集步骤
1. **审计趟（开 `NCCL_DEBUG_SUBSYS=ALLOC` + `libm2_audit_probe.so`）**：
   - 解析原生 `NCCL` 为每块控制面结构体（`ncclDevComm`、`rankToLocalRank`、`channel` 表、`deviceCountersBlock`、`workFifo` 等）请求的真实字节数 `requested_bytes`，累加得单卡总 **`ctrl_live_payload_kb`**；
   - 累加对应 2 MiB 对齐后的实际物理占用得 **`ctrl_vmm_allocated_mb`**，计算空间放大倍数 `bloat_factor = ctrl_vmm_allocated / ctrl_live_payload`；
   - 执行 1 轮原生 `ncclCommSuspend + Resume`（`NCCL 2.32.7`）与 `ncclPause + Resume`（`AMem`），由探针统计实际发生的 **`pcie_d2h_mb`** 与 **`pcie_h2d_mb`**，验证其严格等于 2 MiB 对齐膨胀体积而非真实有效载荷！
2. **计时趟（纯裸跑，关日志关探针）**：
   - 连续跑 10 轮稳态 `Suspend + Resume`（剔除第 1 轮冷启动，取后 9 轮中位数）；
   - 记录 `reclaimed_mb`（由 `cudaMemGetInfo` 校验）、`suspend_ms`、`resume_ms`、`total_ms`，并计算**等效卸载带宽** $\text{Eff\_BW} = \frac{\text{reclaimed\_mb} / 1024}{\text{total\_ms} / 1000}\text{ (GiB/s)}$，直接对比 H20 平台 PCIe Gen4/Gen5 理论单向带宽（~32–64 GiB/s）。

### 3.3 数据表结构（`m2_1_padding_bloat.csv`）
```csv
system,nranks,ncomms,ctrl_block_cnt,ctrl_live_kb,ctrl_vmm_mb,bloat_factor,pcie_copy_mb_oneway,reclaimed_mb,total_comm_dyn_mb,reclaim_pct,suspend_ms,resume_ms,total_ms,eff_bw_gibs
```

---

## 四、M2-2 详细方案：32 卡原生通信栈对象碎片化与语义构成画像

### 4.1 实验设置
- **工作负载**：在 4×8 = 32 卡 H20 上启动真实主力模型 W1（`Qwen3-235B-A22B`）的原生 **Train 栈（Megatron-LM `TP=4, PP=2, EP=8, DP=4` + DeepEP Normal）** 与 **Rollout 栈（vLLM/SGLang `DP-Attn + EP=32` 或 `TP=8` + DeepEP Low-Latency + WeightSync）**，各跑 1 步完成全部通道懒分配与 MR 注册。
- **观测目标**：单张 H20（取 Rank 0 及 32 卡均值/最大值）在原生状态下持有的全部底层通信对象账单。

### 4.2 四项精细统计项
1. **CUDA VMM 分配块尺寸分布直方图（5 个尺寸桶）**：
   - 将单卡所有通信 VMM 分配按原始请求大小 `requested_bytes` 落入 5 个桶：
     - `B1: < 4 KB`（极小控制面标量/指针表）
     - `B2: 4 KB – 64 KB`（`ncclDevComm`、Ring/Tree 拓扑表等控制面碎片主力）
     - `B3: 64 KB – 2 MB`（中等控制/FIFO 块）
     - `B4: 2 MB – 16 MB`（按 `组 × 通道 × 协议(LL/LL128/SIMPLE)` 切分的单通道传输缓冲）
     - `B5: > 16 MB`（跨通道共享缓冲 `SHARED_DEVMEM` 与 DeepEP 4–8 GiB 对称堆）
   - 对每个桶同时记录：**对象块数及占比（`count`, `count_pct`）**、**原始有效字节占比（`live_bytes_pct`）**、**实际 VMM 占用占比（`vmm_bytes_pct`）**。
2. **NIC MR 注册碎片统计**：
   - 由探针与 `rdma res show mr` 共同核对单卡活跃的 `ibv_reg_dmabuf_mr / ibv_reg_mr` 总数（拆分：`NCCL 每通道/协议 MR` vs `DeepEP 对称堆 MR`），暴露单卡挂着 **`~1,280+` 个离散网卡 MR** 的惊人碎片度。
3. **机内 8 卡 NVLink P2P IPC 句柄统计**：
   - 统计单张 H20 在 8 卡节点上与其余 7 张 peer GPU 之间导出/导入的 `cuMemExport/Import` 句柄总数与总字节数（注明句柄类型：`POSIX_FILE_DESCRIPTOR` 或 Hopper `FABRIC`）。
4. **通信显存三类语义构成（Semantic Breakdown）**：
   - 将单卡全部动态通信显存严格划分为三类（三者之和 = 100%）：
     - **`Stateful Live Payload`**：控制面真实有效状态字节（预期 **`< 0.05%`**）；
     - **`Stateful 2 MiB Padding Bloat`**：因 2 MiB VMM 对齐被白白填充的空白显存（预期 **`~6%–12%`**）；
     - **`Ephemeral Scratch`**：跨机/机内传输通道缓冲 + 单边 DeepEP 对称收发堆，在静止点无需保存任何字节（预期 **`~88%–94%`**）。

### 4.3 数据表结构（`m2_2_fragmentation_hist.csv` & `m2_2_semantic_profile.csv`）
```csv
# m2_2_fragmentation_hist.csv
stack,size_bucket,vmm_alloc_cnt,cnt_pct,live_mb,vmm_mb,vmm_bytes_pct

# m2_2_semantic_profile.csv
stack,total_vmm_blocks,total_nic_mrs,total_p2p_ipc_handles,stateful_live_kb,stateful_padding_mb,scratch_mb,scratch_pct
```

---

## 五、M2-3 详细方案：单机 `1 → 2 → 4 → 8` GPU 并发原生卸载驱动锁恶化实测

### 5.1 为什么这个实验极其有说服力？
如果只在 1 卡/节点上测原生 `NCCL 2.32.7` / `AMem`，会严重低估真实 8 卡服务器上的卸载代价。当单台 8 卡 H20 服务器上 8 个训练进程同时调用原生休眠/唤醒时，**上千次离散的 `cuMemUnmap/Release`、`cuMemCreate/Map` 与 `cudaHostAlloc` 会并发撞击同一宿主机上的 Linux `mmap_lock` 与 NVIDIA 内核驱动 RM 锁**，导致延迟剧烈放大！

### 5.2 严格控制变量的实验协议（避免审稿人质疑拓扑变化）
- **核心防雷设计（2 节点配对固定负载法）**：
  - 使用 **Node 0（主测机，8 卡 H20）** 和 **Node 1（配对机，8 卡 H20）**；
  - 对并发度 **$P \in \{1, 2, 4, 8\}$**：分别启动 Node 0 的 GPU `0..P-1` 与 Node 1 的 GPU `0..P-1` 做 **1-to-1 配对**，每对 `(Node0:GPU_i, Node1:GPU_i)` 独立建立 **$K = 8$ 个原生跨机 2-rank NCCL 通信组**（全部跑满预热，确保每张 GPU 拥有**100% 相同的动态缓冲数量、100% 相同的 2 MiB 控制块数量、100% 相同的本地卸载字节数**！）；
  - **关键点**：随着 $P$ 从 `1 → 2 → 4 → 8` 变化，单卡自身的工作量**丝毫未变**，且每进程绑定专属 NUMA 本地 CPU 核与独立就近 NIC——唯一变量就是 **同一台物理机上并发陷入驱动/内核的 GPU 进程数 $P$**！
- **被测原生系统**：分别跑原生 **`Upstream NCCL 2.32.7`** 与 **`Ant ASystem AMem`**（纯测它们原生已支持的局部块卸载，0 行我方代码）。
- **同步与计时方法**：
  1. 在每轮 `Suspend` 和每轮 `Resume` 之前，Node 0 上参与测试的 $P$ 个进程先通过本地轻量共享内存/MPI Barrier 对齐起跑线（模拟真实训推一体中 8 卡同步切换的瞬间风暴）；
  2. 每个进程独立记录自身 `t_susp_ms`、`t_res_ms`、`t_total_ms`，跑 **10 轮稳态**（跳过第 1 轮冷启动）；
  3. 汇总统计：**单卡中位耗时（Median）**、**同机最慢卡耗时（Max Straggler — 决定真实集群进入下一阶段的木桶短板！）**，以及相对 $P=1$ 的 **并发锁争用膨胀系数 $\text{Slowdown}(P) = T_{\max}(P) / T_{\max}(1)$**；
  4. **内核态根因佐证（加分项）**：对 $P=1$ 和 $P=8$ 额外跑 1 趟 `perf stat -e cycles,syscalls:sys_enter_ioctl` 或 `/usr/bin/time -v`（记录 `sys time` 内核态占比与 `nvidia.ko` `ioctl` 排队时间增长），直接实锤延迟膨胀源于内核/驱动锁争用而非 GPU 算力或 PCIe 带宽饱和！

### 5.3 数据表结构（`m2_3_intranode_contention.csv`）
```csv
system,concurrent_gpus_per_node,comms_per_gpu,reclaimed_mb_per_gpu,med_suspend_ms,med_resume_ms,med_total_ms,max_straggler_total_ms,slowdown_vs_1gpu,cpu_sys_pct
```

---

## 六、Fig. 2 可视化布局与论文 §2.2 写作模板

### 6.1 Fig. 2 推荐版式（3-Panel 横排通栏图，一气呵成）
- **Fig. 2(a) — 原生 32 卡对象碎片直方图与语义构成（M2-2）**：
  - 柱状图展示 5 个尺寸桶（`<4KB` 到 `>16MB`）的 VMM 对象数量占比，用高亮框标出 **`<64KB` 控制小块占对象数 ~40%、有效数据仅 `<0.05%`，而 `90%+` 显存为无状态 `Scratch`**；图角标注单卡总账单：`~1,000+ VMM blocks | ~1,280+ NIC MRs | 100+ P2P IPC handles`。
- **Fig. 2(b) — 2 MiB VMM 写放大与原生卸载低效（M2-1）**：
  - 左半对比对数/双柱条：**`Live Control Payload (~0.4 MB)` vs `VMM Allocated & PCIe Copied (~800 MB, ~1,800×)`**；右半标出原生 `NCCL 2.32.7`（`>700 ms, ~1 GiB/s`）与 `AMem`（`~90 ms, ~8.6 GiB/s`）仅卸 13% 局部块的极低等效带宽。
- **Fig. 2(c) — 单机 `1 → 2 → 4 → 8` GPU 并发原生卸载延迟膨胀曲线（M2-3）**：
  - X 轴为同机并发卡数 `1, 2, 4, 8`，Y 轴为单卡总切换延迟（ms，同时画 Median 实线与 Max Straggler 虚线），清晰展示原生 `NCCL 2.32.7` 与 `AMem` 随同机卡数拉满出现的 **2×–4×+ 驱动锁争用恶化**。

### 6.2 可直接落入论文 §2.2 的核心 Observation 总结
> **Observation 2（原生通信栈的 2 MiB 膨胀、千级碎片化与多卡驱动锁墙）**：对 32 卡 H20 原生通信栈的底层剖析暴露了三个被忽视的结构性低效：（1）**~1,800× 写放大**——数百个控制面结构体真实有效载荷仅数百 KB，却因 CUDA VMM 2 MiB 对齐膨胀至 ~800 MB–1.2+ GiB，导致原生 `NCCL 2.32.7` 仅卸载 13% 局部缓冲就需 >700 ms（等效带宽仅 ~1 GiB/s）；（2）**千级碎片化与语义倒挂**——单卡通信显存被切碎为上千个离散 VMM 块、上千个 NIC MR 与上百个机内 IPC 句柄，而其中 90%+ 实质为静止后无需拷贝的无状态 `Scratch`；（3）**同机 8 卡驱动锁争用**——在单卡负载严格不变的前提下，将单台 H20 并发卸载卡数从 1 拉满至 8，原生逐块系统调用撞击 `mmap_lock` 与 NVIDIA 驱动锁导致单卡耗时膨胀 2×–4×+。这证明未来即便解开跨机 `dma-buf` 与 `RKey` 死锁，也绝不能沿用逐对象卸载范式，必须在底层内存池中从分配期重构连续布局并坍缩内核调用。

---

## 七、4×8 H20 执行清单（预计 2–3 小时全套跑完）

1. **Step 1（30 min）**：在 4×8 H20 上编译 `libm2_audit_probe.so`、`Upstream NCCL 2.32.7` 与 `Ant AMem`，核对 `ulimit -l`、`nvidia-smi topo -m` 和 NUMA CPU 绑核表。
2. **Step 2（45 min — 跑 M2-1）**：在 4×8 H20 跑 1 趟带探针/日志的审计趟导出 `ctrl_live_kb / ctrl_vmm_mb / pcie_copy_mb`，再跑 1 趟纯裸跑计时趟（含 $K=1,2,4,8$），生成 `m2_1_padding_bloat.csv`。
3. **Step 3（45 min — 跑 M2-2）**：挂 `libm2_audit_probe.so` 拉起真实 32 卡 `Qwen3-235B-A22B` 的原生 Train（Megatron+DeepEP）与 Rollout（vLLM/SGLang）各 1 步，配合 `rdma res show mr` 导出 `m2_2_fragmentation_hist.csv` 与 `m2_2_semantic_profile.csv`。
4. **Step 4（45 min — 跑 M2-3）**：在 Node 0 ↔ Node 1 上按控制变量配对协议，分别以 `P = 1, 2, 4, 8` 并发跑原生 `NCCL 2.32.7` 与 `Ant AMem` 各 10 轮，记录 Median / Max Straggler 与 `perf` 内核态统计，生成 `m2_3_intranode_contention.csv`。
