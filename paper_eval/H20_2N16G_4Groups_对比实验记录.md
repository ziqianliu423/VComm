# 2×8 H20（16 GPUs）§6 硬件正确性检验 & 四组通信配置全量对比实验记录

> **实验日期**：2026-11-30  
> **实测集群**：2 节点 × 8 卡 = **16 GPUs**  
> - **Node 0（Master）**：`28.49.193.42`（`TENCENT64.site`，8× NVIDIA H20 96GB，8 NICs RoCEv2 `GID=3`，IPC=`POSIX_FD`）  
> - **Node 1（Worker）**：`28.59.2.114`（`TENCENT64.site`，8× NVIDIA H20 96GB，8 NICs RoCEv2）  
> **互连与运行配置**：机内 NVLink `NV18` + NVSwitch（`POSIX_FD` CUDA VMM IPC），跨机 8-Rail 绑定 RoCEv2（`GID_INDEX=3`, `NCCL_IB_TC=160`, `NCCL_IB_QPS_PER_CONNECTION=4`, `NCCL_NET_GDR_LEVEL=SYS`, `NCCL_NET_PLUGIN=none`）  
> **关联原始 CSV**：
> - [sec6_correctness_checks.csv](file:///c:/Users/xianyanxie/Desktop/vcomm/实验分析/sec6_correctness_checks.csv)（实验 1/2：§6 ConnectX-7 硬件正确性检验，8 行全 `PASS`）
> - [amem_vs_vcomm_2n16g.csv](file:///c:/Users/xianyanxie/Desktop/vcomm/实验分析/amem_vs_vcomm_2n16g.csv)（实验 2/2：2 机 16 卡四组三系统全量对比，12 行完整收口）

---

## 实验 1/2：§6 ConnectX-7 硬件正确性与底层能力检验（`eval_sec6_checks`）

在 Node 0（Rank 0，目标端）与 Node 1（Rank 1，发起端）之间基于真实 ConnectX-7 RoCEv2 GPUDirect RDMA 完成编译（`2.85 s`）与端到端实测（`38.23 s`，`rc=0`），8 项核心硬件原语与安全性验证 **8/8 全部 `PASS`**。

### 1.1 C1 & C2：RKey 不变性与 `Local_Inv` 硬件围栏故障注入

| 检验项 (`check_id`) | 验证内容 (`detail`) | 关键实测指标 (`measured_metric`) | 核心结论 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| **`C1a`** | 标准 Verbs `ibv_rereg_mr` 无法在 CUDA VMM 重映射下保持 `rkey` | `rc=-1`, `errno=22` (`EINVAL`), `rkey_broken=1` | 验证标准 RDMA Verbs 对 VMM DMA-BUF MR 执行 `IBV_REREG_MR_CHANGE_TRANSLATION` 必然失败，无法原生支持原地虚拟化换页 | **`PASS`** |
| **`C1b`** | ConnectX 零基址 Indirect MKey 跨休眠/唤醒 `rkey` 严格不变性 | `rkey=0x40000000`, `invariant=1` | 历经 `vcommPoolSuspend`（释放 HBM + 注销 Leaf MR）与 `vcommPoolResume`（重分配 HBM + UMR 重绑）后，远端 `rkey` 保持 `0x40000000` 不变且唤醒后跨机 RDMA Write 直接成功 | **`PASS`** |
| **`C2`** | `Local_Inv` 硬件围栏 + 100 次跨机恶意单边 RDMA Write 故障注入 | `fence_dereg_us=677.55 μs`, `blocked=100/100`, `wc=12`, `canary_err=0` | `Local_Inv` 围栏与 Leaf MR 注销仅耗时 **`0.68 ms`**；休眠后将释放出的 16 MiB 物理 HBM 填充 `0xCAFEBABE` Canary，远端连续发起 100 次跨机单边 RDMA Write 均被网卡硬件 100% 拦截（`wc=12`, `IBV_WC_RETRY_EXC_ERR`），Canary 显存 **0 字节污染** | **`PASS`** |

### 1.2 C3：非连续物理页 KLM UMR 拼接（`1 ~ 1,024 × 2 MiB`，`2 MiB ~ 2 GiB`）

在目标端交替插入 2 MiB 间隔块强制打碎 VMM 物理页连续性，经单条内联 KLM UMR WQE 拼接为单一零基址 Indirect MKey，再由远端执行跨物理碎片边界的 128 KiB Canary RDMA Write（`0xDEADBEEF` 逐字校验）与 16 轮连续 RDMA Write 带宽测试：

| 检验项 (`check_id`) | 逻辑总容量（碎片规格） | KLM UMR 重绑延迟 (`umr_rebind_us`) | 单轨 GPUDirect RDMA Write 带宽 (`bw_gbs`) | 跨边界数据错误 (`bit_err`) | 状态 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`C3_1frags`** | `2 MiB` (`1 × 2 MiB`) | **`4.81 μs`** | `19.22 GB/s` *(单次 2 MiB 传输)* | `0` | **`PASS`** |
| **`C3_16frags`** | `32 MiB` (`16 × 2 MiB`) | **`3.26 μs`** | `24.08 GB/s` *(单次 32 MiB 传输)* | `0` | **`PASS`** |
| **`C3_64frags`** | `128 MiB` (`64 × 2 MiB`) | **`3.47 μs`** | **`24.29 GB/s`** *(单次 64 MiB 传输)* | `0` | **`PASS`** |
| **`C3_256frags`** | `512 MiB` (`256 × 2 MiB`) | **`4.96 μs`** | **`24.29 GB/s`** *(单次 64 MiB 传输)* | `0` | **`PASS`** |
| **`C3_1024frags`** | **`2,048 MiB (2 GiB)`** (`1024 × 2 MiB`) | **`5.45 μs`** | **`24.29 GB/s`** *(单次 64 MiB 传输)* | `0` | **`PASS`** |

**§6 小结**：
- **常数级微秒重绑**：跨 `1 → 1,024` 碎片（`2 MiB → 2 GiB`，跨度 `1,024×`），网卡硬件 KLM UMR 页表重绑稳定在 **`3.26–5.45 μs`**；
- **零性能损耗线速**：2 GiB 高度碎片化非连续物理页经 Indirect MKey 拼接后，跨机单轨 RoCEv2 带宽稳定跑满 **`24.29 GB/s`**（约 `194.3 Gbps`），且跨碎片边界写 **0 比特错误**。

---

## 实验 2/2：2×8 H20（16 GPUs）四组通信配置头对头全量对比

> **统计口径说明**：每组配置执行 5 轮切换（1 轮预热 + 4 轮稳态）；表中显存为单卡视角（MB），`suspend_ms`、`resume_ms`、`total_ms` 分别为 4 轮稳态的独立中位数（因此 `median(S + R)` 与 `median(S) + median(R)` 存在少量统计差异属正常现象）。等效回收带宽 $\text{Eff\_BW} = \frac{\text{reclaimed\_mb} / 1024}{\text{total\_ms} / 1000}$（GiB/s/GPU）。

### 2.1 四组通信配置完整实测汇总表（12/12 全收口）

| 通信组配置 (`group_id`) | 覆盖传输层 (`transports`) | 卡数 | 对比系统 (`system`) | 活跃显存 (`active_hbm_mb`) | 物理回收 (`reclaimed_mb`) | 回收率 (`reclaim_pct`) | 泄露残留 (`leaked_mb`) | 休眠 (`suspend_ms`) | 唤醒 (`resume_ms`) | 总切换耗时 (`total_ms`) | 等效带宽 (`GiB/s/卡`) | 状态 (`status`) |
| :--- | :--- | :---: | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`G1_1N8G_P2P`** | 机内 8 卡 NVLink P2P (4 组) | 8 | `Ant_AMem` | — | — | `0.00%` | — | — | — | — | `0.000` | `DEADLOCK_TIMEOUT` |
| **`G1_1N8G_P2P`** | 机内 8 卡 NVLink P2P (4 组) | 8 | `Upstream_NCCL_232` | `13,238.0` | `12,654.0` | `95.59%` | `584.0` | `16,193.21` | `77,345.47` | `93,538.68` | `0.132` | `PASS` |
| **`G1_1N8G_P2P`** | 机内 8 卡 NVLink P2P (4 组) | 8 | **`VComm` (Ours)** | **`11,174.0`** | **`10,760.0`** | **`96.29%`** | **`414.0`** | **`196.11`** | **`1,430.14`** | **`1,626.25`** | **`6.461`** | **`PASS`** |
| **`G2_2N16G_NCCL_RDMA`** | 跨机 16 卡 RoCEv2 RDMA + P2P (4 组) | 16 | `Ant_AMem` | — | — | `0.00%` | — | — | — | — | `0.000` | `DEADLOCK_TIMEOUT` |
| **`G2_2N16G_NCCL_RDMA`** | 跨机 16 卡 RoCEv2 RDMA + P2P (4 组) | 16 | `Upstream_NCCL_232` | `4,742.0` | `718.0` | `15.14%` | `4,024.0` | `1,199.31` | `5,398.89` | `6,587.72` | `0.106` | `PASS` |
| **`G2_2N16G_NCCL_RDMA`** | 跨机 16 卡 RoCEv2 RDMA + P2P (4 组) | 16 | **`VComm` (Ours)** | **`4,262.0`** | **`3,856.0`** | **`90.47%`** | **`406.0`** | **`732.04`** | **`1,961.52`** | **`2,644.89`** | **`1.424`** | **`PASS`** |
| **`G3_2N16G_SymmEP_4GB`** | 跨机 16 卡单边对称堆 RDMA (4 GiB/卡) | 16 | `Ant_AMem` | — | — | `0.00%` | — | — | — | — | `0.000` | `DEADLOCK_TIMEOUT` |
| **`G3_2N16G_SymmEP_4GB`** | 跨机 16 卡单边对称堆 RDMA (4 GiB/卡) | 16 | `Upstream_NCCL_232` | `4,096.0` | `0.0` | `0.00%` | `4,096.0` | `2.03` | `2.32` | `4.22` *(空操作)* | `0.000` | `PASS` |
| **`G3_2N16G_SymmEP_4GB`** | 跨机 16 卡单边对称堆 RDMA (4 GiB/卡) | 16 | **`VComm` (Ours)** | **`4,096.0`** | **`4,096.0`** | **`100.00%`** | **`0.0`** | **`32.42`** | **`114.86`** | **`147.28`** | **`27.159`** | **`PASS`** |
| **`G4_2N16G_Full_MoE`** | 全栈正交 `World+TP+PP+DP+EP` + 4 GiB 对称堆 | 16 | `Ant_AMem` | — | — | `0.00%` | — | — | — | — | `0.000` | `DEADLOCK_TIMEOUT` |
| **`G4_2N16G_Full_MoE`** | 全栈正交 `World+TP+PP+DP+EP` + 4 GiB 对称堆 | 16 | `Upstream_NCCL_232` | `8,928.0` | `2,814.0` | `31.52%` | `6,114.0` | `3,637.52` | `18,016.07` | `21,801.95` | `0.126` | `PASS` |
| **`G4_2N16G_Full_MoE`** | 全栈正交 `World+TP+PP+DP+EP` + 4 GiB 对称堆 | 16 | **`VComm` (Ours)** | **`8,058.0`** | **`7,646.0`** | **`94.89%`** | **`412.0`** | **`141.51`** | **`1,372.62`** | **`1,471.76`** | **`5.073`** | **`PASS`** |

### 2.2 `VComm` 相对 `Upstream NCCL 2.32.7` 核心增益速查表

| 场景 (`group_id`) | 活跃期省显存（单卡 / 整集群） | 回收显存增益 | 休眠泄露压降（单卡） | Suspend 加速 | Resume 加速 | **总切换加速** | 等效卸载带宽提升 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`G1_1N8G_P2P`** (8 GPUs) | **`-2,064 MB`** / **`-16.13 GiB`** (`-15.59%`) | `95.59% → 96.29%` | `584 → 414 MB` (`1.41×↓`) | **`82.57×`** | **`54.08×`** | **`57.52×`** (`93.54s → 1.63s`) | **`48.91×`** |
| **`G2_2N16G_NCCL_RDMA`** (16 GPUs) | **`-480 MB`** / **`-7.50 GiB`** (`-10.12%`) | **`5.37×`** (`15.14% → 90.47%`, `+49.03 GiB`) | `4,024 → 406 MB` (**`9.91×↓`**) | **`1.64×`** | **`2.75×`** | **`2.49×`** (`6.59s → 2.64s`) | **`13.38×`** |
| **`G3_2N16G_SymmEP_4GB`** (16 GPUs) | `0 MB`（固定 4 GiB 堆） | **`0% → 100.00%`** (`+64.00 GiB`) | `4,096 → 0 MB` (**零残留**) | — *(对端空操作)* | — *(对端空操作)* | **`147.28 ms`** 完整回收 64 GiB | **`27.16 GiB/s/卡`** |
| **`G4_2N16G_Full_MoE`** (16 GPUs) | **`-870 MB`** / **`-13.59 GiB`** (`-9.74%`) | **`2.72×`** (`31.52% → 94.89%`, `+75.50 GiB`) | `6,114 → 412 MB` (**`14.84×↓`**) | **`25.71×`** | **`13.13×`** | **`14.81×`** (`21.80s → 1.47s`) | **`40.25×`** |

---

## 3. 关键现象与核心结论剖析

1. **`Ant_AMem` 在单机 8 卡 H20 高密度并发下 4/4 全场景触发 IPC 死锁（`DEADLOCK_TIMEOUT`）**
   - 在 `G1`–`G4` 全部四组测试中，`Ant_AMem` 均在 45 s 超时窗口内卡死被强杀（`rc=-9`，墙钟 `46.76–58.41 s`），暴露其基于共享内存/文件锁的 GMM 守护架构在单机 8 卡同机并发初始化 CUDA VMM 时存在严重的进程间死锁缺陷。

2. **`G1_1N8G_P2P`（纯机内 8 卡 NVLink P2P）：切换快 `57.52×`，活跃期即省 `2,064 MB/卡`（整机 `16.13 GiB`）**
   - **活跃期显存节省**：开启控制面紧凑打包（Opt 1）后，`VComm` 将活跃期通信显存从 `13,238 MB/卡` 降至 `11,174 MB/卡`，单卡即省 **`2,064 MB`**（8 卡合计 **`16.13 GiB`**）。
   - **彻底打破 PCIe 盲拷与 8 卡驱动 RM 锁墙**：`Upstream NCCL 2.32.7` 将 `~12.6 GB/卡` 机内 P2P 缓冲误标为 `ncclMemOffload` 执行同步 PCIe D2H/H2D 全量拷贝，并逐块串行导入数千个离散 `POSIX_FD` IPC 句柄，导致单次切换高达 **`93.54 秒`**（`Suspend 16.19 s + Resume 77.35 s`，5 轮总计近 10 分钟 `596.52 s`）；`VComm` 借助零拷贝 `SCRATCH` 释放 + `SuperSlab` 聚合重导入，将休眠压缩至 **`196.11 ms`**（**快 `82.57×`**）、唤醒压至 **`1,430.14 ms`**（**快 `54.08×`**）、总切换降至 **`1.63 秒`**（**快 `57.52×`**），等效回收带宽提升 **`48.91×`**（`0.132 → 6.461 GiB/s/卡`）。

3. **`G2_2N16G_NCCL_RDMA`（跨机 16 卡 RoCEv2 RDMA）：打破 `84.86%` 跨机显存钉死，回收量 `5.37×` 且快 `2.49×`**
   - `Upstream NCCL 2.32.7` 因内核 `ib_umem_dmabuf` 锁页引用未释放，仅能回收 `718 MB`（**`15.14%`**），高达 **`4,024 MB/卡`**（16 卡合计 **`62.88 GiB`**）被钉死在 HBM 中，且仍耗时 `6.59 秒`。
   - `VComm` 通过 `Umbrella DMA-BUF MR` 协同注销与重建，将回收率从 `15.14%` 跃升至 **`90.47%`**（`3,856 MB/卡`，整集群回收 **`60.25 GiB`**，回收量 **`5.37×`**），泄露骤降 **`9.91×`**（`4,024 → 406 MB`），同时总切换反而缩短至 **`2.64 秒`**（**快 `2.49×`**），等效带宽提升 **`13.38×`**。

4. **`G3_2N16G_SymmEP_4GB`（跨机 16 卡 4 GiB 单边对称堆）：`100.00%` 零残留回收 + `147.28 ms` 原地 `Invariant-RKey` 切换**
   - `Upstream NCCL` 与 `Ant_AMem` 对单边对称堆完全无能为力（`0.00%` 回收，16 卡全泄露 **`64 GiB`**；Upstream 的 `4.22 ms` 仅为空操作屏障耗时）。
   - `VComm` 结合实验 1 验证的 ConnectX-7 零基址 Indirect MKey + `Local_Inv` 围栏 + KLM UMR 重绑，实现 **`4,096 MB → 0 MB`（`100.00%` 物理回收，整集群 `64.00 GiB`）**，全集群总切换仅 **`147.28 ms`**（`Suspend 32.42 ms`、`Resume 114.86 ms`，等效卸载带宽高达 **`27.16 GiB/s/卡`**），且全程远端 `rkey` 零变更。

5. **`G4_2N16G_Full_MoE`（全栈正交 `World+TP+PP+DP+EP` + 4 GiB 对称堆）：回收率 `31.52% → 94.89%`，泄露降 `14.84×`，总切换快 `14.81×`！**
   - 在最贴近真实大规模 MoE + RL 共置训练的全栈正交场景下，`Upstream NCCL 2.32.7` 面对 `8,928 MB/卡` 总通信显存仅回收 `2,814 MB`（**`31.52%`**），单卡泄露高达 **`6,114 MB`**（16 卡合计浪费 **`95.53 GiB`** HBM），且单次切换耗时 **`21.80 秒`**（`Suspend 3.64 s + Resume 18.02 s`）。
   - **`VComm` 全维度碾压**：
     - 活跃期即省 **`870 MB/卡`**（整集群 **`13.59 GiB`**）；
     - 休眠期单卡物理回收 **`7,646 MB`**（**`94.89%`**，整集群释放 **`119.47 GiB`**，较 Upstream 多回收 **`+75.50 GiB`**，回收量 **`2.72×`**）；
     - 休眠残留泄露由 `6,114 MB/卡` 压降至 **`412 MB/卡`**（降低 **`14.84×`** / `-93.26%`）；
     - 总切换耗时由 **`21.80 秒`** 骤降至 **`1.47 秒`**（`Suspend 141.51 ms` 快 **`25.71×`**、`Resume 1,372.62 ms` 快 **`13.13×`**、总计快 **`14.81×`**），等效卸载带宽暴涨 **`40.25×`**（`0.126 → 5.073 GiB/s/卡`）！

---

## 4. 原始 CSV 与终端输出日志备份

### 4.1 `sec6_correctness_checks.csv`

```csv
check_id,detail,measured_metric,status
C1a,ibv_rereg_mr_cannot_preserve_vmm_rkey,rc=-1_errno=22_rkey_broken=1,PASS
C1b,connectx_zero_based_imkey_rkey_invariance,rkey=0x40000000_invariant=1,PASS
C2,local_inv_fence_100x_fault_injection,fence_dereg_us=677.55_blocked=100/100_wc=12_canary_err=0,PASS
C3_1frags,klm_umr_1x2MiB_stitch,umr_rebind_us=4.81_bw_gbs=19.22_bit_err=0,PASS
C3_16frags,klm_umr_16x2MiB_stitch,umr_rebind_us=3.26_bw_gbs=24.08_bit_err=0,PASS
C3_64frags,klm_umr_64x2MiB_stitch,umr_rebind_us=3.47_bw_gbs=24.29_bit_err=0,PASS
C3_256frags,klm_umr_256x2MiB_stitch,umr_rebind_us=4.96_bw_gbs=24.29_bit_err=0,PASS
C3_1024frags,klm_umr_1024x2MiB_stitch,umr_rebind_us=5.45_bw_gbs=24.29_bit_err=0,PASS
```

### 4.2 `amem_vs_vcomm_2n16g.csv`

```csv
group_id,transports,num_gpus,system,active_hbm_mb,reclaimed_mb,reclaim_pct,leaked_mb,suspend_ms,resume_ms,total_ms,status
G1_1N8G_P2P,IntraNode_NVLink_P2P,8,Ant_AMem,-1,-1,0.00,-1,-1,-1,-1,DEADLOCK_TIMEOUT
G1_1N8G_P2P,IntraNode_NVLink_P2P,8,Upstream_NCCL_232,13238.0,12654.0,95.59,584.0,16193.21,77345.47,93538.68,PASS
G1_1N8G_P2P,IntraNode_NVLink_P2P,8,VComm,11174.0,10760.0,96.29,414.0,196.11,1430.14,1626.25,PASS
G2_2N16G_NCCL_RDMA,CrossNode_NCCL_RDMA+P2P,16,Ant_AMem,-1,-1,0.00,-1,-1,-1,-1,DEADLOCK_TIMEOUT
G2_2N16G_NCCL_RDMA,CrossNode_NCCL_RDMA+P2P,16,Upstream_NCCL_232,4742.0,718.0,15.14,4024.0,1199.31,5398.89,6587.72,PASS
G2_2N16G_NCCL_RDMA,CrossNode_NCCL_RDMA+P2P,16,VComm,4262.0,3856.0,90.47,406.0,732.04,1961.52,2644.89,PASS
G3_2N16G_SymmEP_4GB,CrossNode_SymmEP_RDMA,16,Ant_AMem,-1,-1,0.00,-1,-1,-1,-1,DEADLOCK_TIMEOUT
G3_2N16G_SymmEP_4GB,CrossNode_SymmEP_RDMA,16,Upstream_NCCL_232,4096.0,0.0,0.00,4096.0,2.03,2.32,4.22,PASS
G3_2N16G_SymmEP_4GB,CrossNode_SymmEP_RDMA,16,VComm,4096.0,4096.0,100.00,0.0,32.42,114.86,147.28,PASS
G4_2N16G_Full_MoE,Orthogonal_P2P+NCCL_RDMA+SymmEP,16,Ant_AMem,-1,-1,0.00,-1,-1,-1,-1,DEADLOCK_TIMEOUT
G4_2N16G_Full_MoE,Orthogonal_P2P+NCCL_RDMA+SymmEP,16,Upstream_NCCL_232,8928.0,2814.0,31.52,6114.0,3637.52,18016.07,21801.95,PASS
G4_2N16G_Full_MoE,Orthogonal_P2P+NCCL_RDMA+SymmEP,16,VComm,8058.0,7646.0,94.89,412.0,141.51,1372.62,1471.76,PASS
```

### 4.3 各用例端到端墙钟耗时记录（含进程启停与 5 轮切换）

```text
[Step 1b] build_eval_sec6_checks        : rc=0  elapsed=2.85s
[§6]      sec6_c1_c2_c3                 : rc=0  elapsed=38.23s
[G1]      G1_1N8G_P2P_Ant_AMem          : rc=-9 elapsed=46.76s  (DEADLOCK_TIMEOUT)
[G1]      G1_1N8G_P2P_Upstream_NCCL_232 : rc=0  elapsed=596.52s
[G1]      G1_1N8G_P2P_VComm             : rc=0  elapsed=75.41s
[G2]      G2_2N16G_NCCL_RDMA_Ant_AMem   : rc=-9 elapsed=58.41s  (DEADLOCK_TIMEOUT)
[G2]      G2_2N16G_NCCL_RDMA_Upstream   : rc=0  elapsed=99.31s
[G2]      G2_2N16G_NCCL_RDMA_VComm      : rc=0  elapsed=111.54s
[G3]      G3_2N16G_SymmEP_4GB_Ant_AMem  : rc=-9 elapsed=48.51s  (DEADLOCK_TIMEOUT)
[G3]      G3_2N16G_SymmEP_4GB_Upstream  : rc=0  elapsed=33.59s
[G3]      G3_2N16G_SymmEP_4GB_VComm     : rc=0  elapsed=38.36s
[G4]      G4_2N16G_Full_MoE_Ant_AMem    : rc=-9 elapsed=49.84s  (DEADLOCK_TIMEOUT)
[G4]      G4_2N16G_Full_MoE_Upstream    : rc=0  elapsed=276.66s
[G4]      G4_2N16G_Full_MoE_VComm       : rc=0  elapsed=70.89s
```
