# VComm 实验与画图全量交接文档（Handoff Context for New Machine）

> **更新时间**：2026-12-02  
> **仓库地址**：`https://github.com/ziqianliu423/VComm.git`（`main` 分支）  
> **用途**：更换本地电脑后，直接将本文档交给新会话的 Agent 或自己查阅，即可无缝接续 **4×8 H20（32 卡）服务器实验** 与 **全部 16 卡 / 32 卡论文图表绘制**。

---

## 一、远端 32 卡服务器集群实时环境（保持不变）

- **硬件规格**：4 节点 × 8 卡 = **32× NVIDIA H20（96 GB HBM3）**
  - 机内互联：NVLink `NV18` 全互联 + CUDA VMM `POSIX_FD` IPC
  - 跨机互联：8-Rail 200GbE Mellanox ConnectX-7 RoCEv2 GPUDirect RDMA（`mlx5_bond_1` ~ `mlx5_bond_8`，`GID_INDEX=3`，`NCCL_IB_TC=160`）
- **4 台容器节点 IP 与角色**：
  - **Node 0（Master / Ray Head）**：`29.191.137.55`（默认 `RAY_HEAD_PORT=6389`）
  - **Node 1（Worker）**：`29.181.208.29`
  - **Node 2（Worker）**：`29.181.210.158`
  - **Node 3（Worker）**：`29.191.138.209`
- **服务器关键目录**：
  - 代码仓库路径：`/root/workspace/VComm`
  - 实验结果汇总目录：`/root/workspace/vcomm_eval_out/results/`
  - 详细运行日志与分项 JSON 目录：`/root/workspace/vcomm_eval_out/logs/`
  - VComm 编译安装前缀：`/opt/vcomm`（含 `libnccl.so.2.32.7`、`libvcomm_pool.so`、`libvcomm_pg_hook.so`、`libvcomm_hostname_shim.so`）
  - 纯净原生对照基线：`/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7`

### 服务器环境五大铁律（改脚本/跑实验必看）
1. **容器间无 SSH**：禁止写 `ssh`/`scp`/`pdsh` 脚本。多机调度统一通过 `scripts/h20_32gpu/run_32gpu_all.sh`（基于常驻 Ray 集群分发 `torchrun` 与 Ray Actor）或 `scripts/h20_32gpu/zero_ssh_coordinator.py` 完成。
2. **容器主机名相同（均为 `TENCENT64`）**：跨机 `DeepEP V1`（NVSHMEM IBGDA）通过 `gethostname()` 判断同机/跨机 PE。必须 `LD_PRELOAD=/opt/vcomm/lib/libvcomm_hostname_shim.so` 并按节点设置唯一 `VCOMM_HOSTNAME_OVERRIDE`（如 `TENCENT64-node0..3`），否则必报 `exchange_heap_memory_handle: Fatal IPC Failure`。
3. **8 轨网卡亲和与 PXN 设置**：
   - `NVSHMEM_ENABLE_NIC_PE_MAPPING=0`（**严禁设为 `1`**，否则 DeepEP V1 单进程单 PE 会把 8 张卡全部绑到第 0 张网卡跨 NUMA 通信）。
   - `NCCL_PXN_DISABLE=1`（在 32 卡多正交子组 `all_to_all_single` 下关闭跨进程 PXN 代理，避免 TKE 容器 `somaxconn=128` 并发握手丢包与代理死锁）。
4. **D-state 进程免疫与 Ray 守护保护**：严禁裸跑 `ps aux`、`pgrep -f`、`pkill -f` 或 `ray stop --force`（一旦宿主机存在历史 D-state 进程，读 `/proc/<pid>/cmdline` 会永久卡死在内核 `mmap_lock`）。清理统一用 `bash scripts/h20_32gpu/clean_gpu.sh`（Ray 在线时传 `--keep-ray` 或 `VCOMM_KEEP_RAY=1`，已豁免持有 `/dev/nvidiactl` 的 `raylet`/`dashboard_agent`）。
5. **不测 `Ant_AMem`**：`Ant_AMem` 在 8 卡/节点 H20 上必死锁，已统一移除，所有基线对比均采用同版本纯净 **`Upstream_NCCL_232`（NVIDIA NCCL 2.32.7 `CommShrink`/`CommGrow`）vs `VComm`**。此外 Bash 脚本中切勿使用内置变量名 `GROUPS`（`root` 下恒为 `0`），过滤分组统一用 `VCOMM_GROUPS`。

---

## 二、32 卡一键实验脚本与常用命令

核心总控脚本：[`scripts/h20_32gpu/run_32gpu_all.sh`](scripts/h20_32gpu/run_32gpu_all.sh)

### 1. 如果 32 卡 Ray 集群仍在线（只需在 Node 0 `29.191.137.55` 操作，3 台从节点不用动）
```bash
cd /root/workspace/VComm

# 单独跑任意子项（自动复用现有 32 卡 Ray 集群）：
REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master ablation
REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master dataplane
REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master rl
REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master e2e
REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master kscale

# 若刚在新电脑改了代码并 git push origin main，一条命令让全部 4 台节点自动 git pull + 增量重编 + 开跑：
git fetch origin main && git reset --hard origin/main
SYNC_GIT=1 REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master all

# 随时导出已完成的 4groups / ablation 分项 JSON 到最终 CSV：
bash scripts/h20_32gpu/run_32gpu_all.sh export
```

### 2. 如果需要重新拉起 4 节点 Ray 集群
```bash
# [Node 0 主节点 29.191.137.55]:
cd /root/workspace/VComm && git fetch origin main && git reset --hard origin/main
bash scripts/h20_32gpu/run_32gpu_all.sh master all

# [Node 1 / 2 / 3 三台从节点] 粘贴执行一次即可常驻：
cd /root/workspace/VComm && git fetch origin main && git reset --hard origin/main && RAY_HEAD_PORT=6389 bash scripts/h20_32gpu/run_32gpu_all.sh worker 29.191.137.55
```
> 若修改了 `vcomm_nccl` 底层源码需强制全量干净重编：`bash scripts/h20_32gpu/run_32gpu_all.sh setup --force-rebuild`。

---

## 三、各项实验进度与核心实测数据总览

所有已整理的原始 CSV/JSON、分析报告、画图脚本与生成的 PDF/PNG 矢量图均已归档在仓库 [`paper_eval/`](paper_eval/) 目录下！

### 3.1 【已完成 & 已出图】32 卡（`4×8` H20）四类通信显存回收与切换性能（`4groups`）
- **数据文件**：[`paper_eval/mem_types_amem_vs_vcomm_4n32g.csv`](paper_eval/mem_types_amem_vs_vcomm_4n32g.csv) | [`paper_eval/mem_types_amem_vs_vcomm_4n32g.json`](paper_eval/mem_types_amem_vs_vcomm_4n32g.json)
- **详细分析**：[`paper_eval/H20_4N32G_32卡四组显存与切换实验分析.md`](paper_eval/H20_4N32G_32卡四组显存与切换实验分析.md)
- **画图脚本**：[`paper_eval/plot_32gpu_4groups.py`](paper_eval/plot_32gpu_4groups.py)
- **成品图表**：[`paper_eval/figures/fig_upstream_vs_vcomm_4n32g.pdf`](paper_eval/figures/fig_upstream_vs_vcomm_4n32g.pdf) | [`paper_eval/figures/fig_upstream_vs_vcomm_4n32g.png`](paper_eval/figures/fig_upstream_vs_vcomm_4n32g.png)

| 场景 (`group_id`) | 系统 | 活跃显存 (MB/卡) | 分配期立省 Opt 1 (MB/卡) | 休眠卸载 (MB/卡 / 32卡 GiB) | **切推理总腾出显存 (MB/卡 / 32卡 GiB)** | **总释放率** | **休眠残留 (MB/卡)** | Suspend (ms) | Resume (ms) | **总切换耗时 (ms)** | 等效带宽 (GiB/s/卡) | 状态 |
| :--- | :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`G1_4N32G_P2P`** | `Upstream_NCCL_232` | `2,305.4` | `0.0` | `2,022.1` / `63.19 GiB` | `2,022.1` / `63.19 GiB` | `87.71%` | `283.2` | `2,586.08` | `8,839.36` | `11,659.28` | `0.169` | `PASS` |
| **`G1_4N32G_P2P`** | **`VComm`** | **`2,060.5`** | **`+244.9`** | `1,717.6` / `53.67 GiB` | **`1,962.5` / `61.33 GiB`** | **`85.12%`** | `343.0` | **`60.26`** | **`452.95`** | **`534.03` (`21.8×↓`)** | **`3.141` (`18.6×`)** | **`PASS`** |
| **`G2_4N32G_RDMA_Buffer`** | `Upstream_NCCL_232` | `2,780.3` | `0.0` | `288.0` / `9.00 GiB` | `288.0` / `9.00 GiB` | `10.36%` | `2,492.3` | `439.04` | `352.99` | `802.16` | `0.351` | `PASS` |
| **`G2_4N32G_RDMA_Buffer`** | **`VComm`** | **`2,480.3`** | **`+300.0`** | **`2,114.7` / `66.08 GiB`** | **`2,414.7` / `75.46 GiB`** | **`86.85%`** | **`365.6`** | **`32.69`** | **`102.81`** | **`154.55` (`5.2×↓`)** | **`13.362` (`38.1×`)** | **`PASS`** |
| **`G3_4N32G_DeepEP`** | `Upstream_NCCL_232` | `4,204.2` | `0.0` | `0.0` *(不支持)* | `0.0` / `0.00 GiB` | `0.00%` | `4,204.2` | — | — | — | `0.000` | `NO-OP` |
| **`G3_4N32G_DeepEP`** | **`VComm`** | **`3,890.2`** | **`+314.0`** | **`3,627.8` / `113.37 GiB`** | **`3,941.8` / `123.18 GiB`** | **`93.76%`** | **`262.5`** | **`379.48`** | **`1,595.84`** | **`2,063.17`** | **`1.717`** | **`PASS`** |
| **`G4_4N32G_All_Mix`** | `Upstream_NCCL_232` | — | — | `0.0` / `0.00 GiB` | `0.0` / `0.00 GiB` | `0.00%` | *全量滞留* | *(>90s 死锁)* | — | *(死锁超时)* | `0.000` | `DEADLOCK_TIMEOUT` |
| **`G4_4N32G_All_Mix`** | **`VComm`** | **`6,580.3`** | — | **`6,464.3` / `202.01 GiB`** | **`6,464.3` / `202.01 GiB`** | **`98.24%`** | **`116.0`** | **`284.61`** | **`1,702.42`** | **`1,987.03`** | **`3.177`** | **`PASS`** |

### 3.2 【已完成 & 已出图】16 卡（`2×8` H20）全套基准数据与图表
- **总览报告**：[`paper_eval/H20_2N16G_16卡实验数据与图表总览.md`](paper_eval/H20_2N16G_16卡实验数据与图表总览.md)
- **画图总脚本**：[`paper_eval/plot_16gpu_all.py`](paper_eval/plot_16gpu_all.py)
- **数据与成品图表**：
  1. 16 卡四组对比：[`paper_eval/amem_vs_vcomm_2n16g.csv`](paper_eval/amem_vs_vcomm_2n16g.csv) → [`paper_eval/figures/fig_upstream_vs_vcomm_2n16g.pdf`](paper_eval/figures/fig_upstream_vs_vcomm_2n16g.pdf)
  2. 16 卡数据面零损耗（AllReduce `1–512 MB` + DeepEP V1 `512–4096 tok` + 切换拆解）：[`paper_eval/bench_nccl_deepep_vcomm_16gpu_all_trials.json`](paper_eval/bench_nccl_deepep_vcomm_16gpu_all_trials.json) → [`paper_eval/figures/fig_dataplane_full_16gpu.pdf`](paper_eval/figures/fig_dataplane_full_16gpu.pdf) & [`paper_eval/figures/fig_dataplane_parity_16gpu.pdf`](paper_eval/figures/fig_dataplane_parity_16gpu.pdf)
  3. ConnectX-7 零基址 Indirect MKey + `1~1024 × 2 MiB` 非连续碎片 KLM UMR 拼接（`3.26~5.45 µs`，`24.29 GB/s` 满线速）：[`paper_eval/sec6_correctness_checks.csv`](paper_eval/sec6_correctness_checks.csv) → [`paper_eval/figures/fig_sec6_klm_umr_16gpu.pdf`](paper_eval/figures/fig_sec6_klm_umr_16gpu.pdf)
  4. 16/32 卡联合数据面与早期 $K$-scaling 脚本：[`paper_eval/plot_dataplane_parity_32gpu.py`](paper_eval/plot_dataplane_parity_32gpu.py)、[`paper_eval/plot_dataplane_parity_combined.py`](paper_eval/plot_dataplane_parity_combined.py)、[`paper_eval/plot_resume_breakdown.py`](paper_eval/plot_resume_breakdown.py)

### 3.3 服务器上已生成 / 待收集绘图的其余 32 卡结果（位于 Node 0 `/root/workspace/vcomm_eval_out/results/`）
换新电脑后，从 Node 0 `cat` 或拉回以下文件放入 `paper_eval/` 即可继续画其余 32 卡图：
1. **`ablation`（32 卡 10 正交 PG + DeepEP V1 三组消融：`vcomm-base` → `vcomm-opt123` → `vcomm-fast`）**：
   - 服务器路径：`/root/workspace/vcomm_eval_out/results/vcomm_ablation_4n32g.csv`
   - 若尚未跑完或需重跑：`REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master ablation`
2. **`dataplane`（32 卡 Native vs VComm AllReduce `1–512 MB` + DeepEP `512–4096 tok` + 双栈切换）**：
   - 服务器路径：`/root/workspace/vcomm_eval_out/results/bench_nccl_deepep_vcomm_32gpu.csv` 及 `bench_nccl_deepep_vcomm_32gpu_all_trials.json`（服务器上已有文件；如需用最新编译重跑：`REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master dataplane`）
3. **`rl` & `e2e`（32 卡 `THUDM/slime` + `Qwen3.5-122B-A10B` 真实 32K Long-CoT GRPO 与四方案端到端对比）**：
   - 服务器路径：`/root/workspace/vcomm_eval_out/results/h20_slime_qwen3_5_122b_a10b_4x8.csv` 与 `h20_e2e_compare_qwen3_5_122b_a10b_4x8.jsonl`
   - 重跑命令（含最新 `3486057` E2E 显存核算修复）：`REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master rl,e2e`
4. **`kscale`（可选，32 卡 Resume 5 阶段微秒级拆解 + $K=1,2,4,8$ 扩展性）**：
   - 运行命令：`REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master kscale`
   - 服务器路径：`/root/workspace/vcomm_eval_out/results/vcomm_resume_breakdown_k1.csv` 与 `vcomm_resume_breakdown_kscale.csv`

---

## 四、论文画图视觉规范（后续画图必须严格保持一致）

参考标准模板：[`paper_eval/plot_32gpu_4groups.py`](paper_eval/plot_32gpu_4groups.py) 与 [`paper_eval/plot_16gpu_all.py`](paper_eval/plot_16gpu_all.py)

1. **画布比例与裁边**：
   - 三联图统一使用扁平紧凑比例 `figsize=(12.9, 3.16)`，`dpi=300`，`pdf.fonttype = 42`（TrueType 嵌入矢量字）。
   - 保存时必须加 `bbox_inches="tight", pad_inches=0.02`，上下左右严禁留多余白边。
2. **字号与图例位置**：
   - 放大可读字号：`font.size=11.4`、`axes.titlesize=12.6`、`axes.labelsize=11.6`、`xtick/ytick=10.5~10.6`、`legend.fontsize=10.5`。
   - 顶部共享横排图例贴近子图标题上方（`bbox_to_anchor=(0.512, 0.980)`，`ncol=4`）。
3. **配色方案（OSDI/USENIX 统一色板）**：
   - `Upstream NCCL 2.32.7`：`#4C78A8`（深边 `#24476E`、浅段 `#9ECAE1`）
   - `VComm (Ours)` 主色：`#1E8449`（深段 `#145A32`、Opt 1 立省浅绿 `#82E0AA`、Resume 段 `#7DCEA0`）
   - 泄露 / 锁死 / 死锁残留：`#F5B7B1` 配 `#B03A2E` 边框 + `"///"` 斜线填充
4. **子图表达约定**：
   - **显存子图 Panel (a)**：采用**统一原生通信显存口径**（`Baseline Comm HBM = Sleep Offloaded + Opt 1 Saved Upfront + Pinned/Leaked`），直观消除“VComm 分配期就已经少占显存导致纯卸载绝对值看似变小”的误解。
   - **延迟子图 Panel (b)**：**不使用 log 对数坐标**；采用真实线性坐标，仅在极端慢基线（如 `11.7s`）处做双段断轴（`//`），且每根柱子拆分为 **下段实心 `Suspend` + 上段斜纹 `Resume`** 两段堆叠，柱顶仅标时间与加速比，不标总显存。
   - **吞吐/带宽子图 Panel (c)**：对不支持卸载（如 `G3 Upstream`）或死锁（`G4 Upstream`）的基线标 `0.00` 或红色 `X Deadlock`，绝不用空 barrier 噪声除以几毫秒算出虚假带宽。

---

## 五、在新电脑上本地重画所有图表的命令

```bash
git clone https://github.com/ziqianliu423/VComm.git
cd VComm

# 重绘 32 卡四组对比图 -> paper_eval/figures/fig_upstream_vs_vcomm_4n32g.{pdf,png}
python3 paper_eval/plot_32gpu_4groups.py

# 重绘 16 卡全套三张大图 -> paper_eval/figures/fig_{upstream_vs_vcomm_2n16g,dataplane_full_16gpu,sec6_klm_umr_16gpu}.{pdf,png}
python3 paper_eval/plot_16gpu_all.py
```
