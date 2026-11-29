# VComm 4×8 H20（32 GPUs）全套实验总纲与自动化执行手册（AI Runbook）

> **用途说明**：本文档既是论文 **Motivation（§2）+ Implementation Check（§6）+ Evaluation（§7）** 的完整定稿方案，也是一份**面向 H20 服务器端 AI Agent 的零歧义执行手册（Runbook）**。在 4 台 8 卡 H20 服务器上 `git clone` 本仓库后，服务器端 AI 可严格按照本文档的 **Step 0（环境自检）→ Step 1（编译部署）→ 8 组实验矩阵（每组含精确 Setting、命令模板、CSV Schema、验收断言）** 依次自动跑完并生成所有论文图表数据。
>
> **代码基线对齐**：已对齐最新 `main` 分支（`d3697f3`）：**纯 C++ 独立统一内存池 `libvcomm_pool.so`（0 自定义 CUDA Kernel）+ NCCL 薄适配层（`+181/-13 LOC`）+ Whole-Pool Packed `STATEFUL` Chunk Slab（Opt 1）+ `SuperSlab` VMM（Opt 2）+ `Umbrella DMA-BUF MR`（Opt 3）+ 统一批处理与 CPU–GPU 异步流重叠调度（Opt 4）**。

---

## 0. 服务器端 AI 执行总契约（Execution Rules for Server AI）

1. **严禁伪造或插值实测数据**：所有标记为 `MEASURED` 的 CSV 行必须来自 4×8 H20 真机实测；只有 Sub-Eval 4c 的 `64–1,024 GPUs` 外推段允许使用文中给出的拟合公式标注 `PROJECTED`。
2. **输出目录规范**：
   - 所有原始日志统一写入 `logs/h20_32gpu/<exp_id>/`；
   - 所有结构化结果统一写入 `results/h20_32gpu/<exp_id>.csv`；
   - 论文最终矢量图（PDF + PNG）输出至 `figures/h20_32gpu/`。
3. **审计与计时严格分离**：凡是挂载只读探针（`libm2_audit_probe.so`）或开启 `NCCL_DEBUG=INFO` 的趟次，**只采计数/字节数，严禁采延迟**；凡是采延迟/吞吐的趟次必须**关闭探针与 DEBUG 日志**。
4. **可重复性与稳态统计**：微基准统一预热 1–2 轮后连续跑 **10 轮稳态**，记录 **Median、P95、P99、Max**；端到端 RL 连续跑 **5 轮**（剔除第 1 轮冷启动，取后 4 轮均值）；收敛实验连续跑 **50–100 步**。
5. **异常处理**：任何实验若出现 OOM、死锁（除非显式测试 `SerialBarrier` 预期死锁）、或数值误差 `max_err > 1e-4`，立即记录日志与现场参数并按对应小节的“96 GB / 141 GB 适配规则”调整配置后重跑，**不得静默跳过**。

---

## Step 0：4×8 H20 集群自检与变量探测（开始前必跑）

服务器端 AI 首先在 4 台节点（记为 `HOST0, HOST1, HOST2, HOST3`）上执行探测，并将结果写入 `results/h20_32gpu/cluster_profile.env` 供后续所有实验脚本引用：

```bash
# 1. GPU 型号、HBM 容量（区分 H20-96GB vs H20-141GB）、驱动与拓扑
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
nvidia-smi topo -m

# 2. RDMA 网卡数量（4x vs 8x CX-7）、传输模式（IB vs RoCE v2）、GID Index、接口名
ibdev2netdev
ibv_devinfo -v | grep -E "hca_id|transport|link_layer|active_width|active_speed|port:"
show_gids 2>/dev/null || true

# 3. 锁页内存限制与内核 dma-buf / IMEX 检查（必须 unlimited）
ulimit -l
lsmod | grep -E "nvidia_peermem|ib_uverbs|mlx5_ib"
ls -la /dev/nvidia-caps-imex-channels 2>/dev/null || echo "NO_IMEX_FABRIC"

# 4. CUDA / 编译器 / 框架路径探测
which nvcc g++ mpirun torchrun python3
nvcc --version
python3 -c "import torch; print(torch.__version__, torch.version.cuda)"
python3 -c "import deep_ep; print('DeepEP OK')" 2>/dev/null || echo "NEED_DEEPEP_PATH"
python3 -c "import verl; print('veRL OK')" 2>/dev/null || python3 -c "import slime; print('slime OK')" 2>/dev/null || true
```

### 写入 `results/h20_32gpu/cluster_profile.env`（示例模板，按实测填写）

```bash
export HOSTS="node0,node1,node2,node3"
export HOST_LIST=(node0 node1 node2 node3)
export MASTER_ADDR="<HOST0_RDMA_OR_MGMT_IP>"
export MASTER_PORT=29500
export GPUS_PER_NODE=8
export WORLD_SIZE=32
export GPU_ARCH="sm_90"                    # H20 = Hopper sm_90
export HBM_GB=96                           # 实测填 96 或 141
export NICS_PER_NODE=8                     # 实测填 4 或 8
export LINK_TYPE="IB"                      # IB 或 RoCEv2
export NCCL_IB_GID_INDEX=0                 # IB 通常为 0；RoCE v2 通常为 3（按 show_gids 实测填）
export NCCL_SOCKET_IFNAME="<eth_or_ib_if>" # 高速管理/控制网卡名
export NCCL_IB_HCA="mlx5_0,mlx5_1,..."     # 按 nvidia-smi topo -m 填全量 CX-7 设备列表
export CUDA_HOME="/usr/local/cuda"
export CXX="g++"
export RL_FRAMEWORK="verl"                 # verl 或 slime（按服务器已装框架填）
export ROLLOUT_ENGINE="sglang"             # sglang 或 vllm（按服务器已装引擎填）
export MODEL_ROOT="/path/to/models"        # 服务器本地模型权重目录
export DATA_ROOT="/path/to/datasets"       # MATH / AIME / DeepScaleR 数据集目录
```

### 硬件差异自动适配规则（AI 必须遵守）
1. **GPU–NIC 亲和绑定**：根据 `nvidia-smi topo -m` 建立 `local_rank (0..7) → 最近 mlx5_X` 与 `local_rank → 本地 NUMA CPU 核段` 的精确映射表；`VCommPool` 单边测试打开对应 `mlx5_X`（而非写死 `dev_list[0]`！）。
2. **H20-96GB vs H20-141GB 适配**：
   - 本文默认参数按 **H20-96GB** 设计（总显存 3,072 GB）；
   - 若实测为 **H20-141GB**（总显存 4,512 GB），只需在 E2E / M1 中将 **W1/W2 的 GRPO Prompt Batch 或输出上限 `max_resp_len` 顺延放大 ~1.5×（例如 `8K → 16K` 或 `128 → 192 prompts`）**，使 Rollout KV 预算与 Train 激活预算处于同样真实的紧缺区间（HBM 峰值利用 ~88%–93%）。
3. **机内 P2P IPC 句柄类型**：若检测到 `/dev/nvidia-caps-imex-channels` 且驱动默认启用 `CU_MEM_HANDLE_TYPE_FABRIC`，在 Sub-Eval 4b 中记录并对比 `POSIX_FD` 与 `FABRIC` 两种模式；否则跑 `POSIX_FD`。

---

## Step 1：软件栈、基线与 32 卡测例构建清单

所有产物统一安装在共享目录（或同步分发至 4 台节点同一路径）`BUNDLE=/tmp/vcomm_h20_bundle`：

| 产物编号 | 组件 | 构建方式与路径 | 说明 |
| :---: | :--- | :--- | :--- |
| **B1** | **`libvcomm_pool.so`**（纯 C++ 核心库） | `make -C vcomm_pool clean all CUDA_HOME=$CUDA_HOME GPU_ARCH=sm_90 CXX=$CXX`<br>产物：`vcomm_pool/build/libvcomm_pool.so` | **0 自定义 CUDA Kernel**，纯 C++17 共享库 |
| **B2** | **`VCommPool-NCCL`**（薄适配层 `+181/-13 LOC`） | 克隆干净官方 `NVIDIA/nccl` `v2.32.7` → 执行 `python3 vcomm_pool/adapters/apply_nccl_thin_adapter.py <clean_nccl_dir> $(pwd)/vcomm_pool` → `make -j src.build CUDA_HOME=$CUDA_HOME NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90"` | 产物拷入 `$BUNDLE/vcomm_nccl/libnccl.so*` |
| **B3** | **`Upstream NCCL v2.32.7`**（官方基线） | 克隆未修改官方 `NVIDIA/nccl` `v2.32.7` 同参数编译 | 产物拷入 `$BUNDLE/upstream_nccl/libnccl.so*` |
| **B4** | **`Ant ASystem AMem`**（工业界基线） | 克隆 `inclusionAI/asystem-amem` + `NVIDIA/nccl v2.27.5-1`，按 [REPRODUCIBILITY.md](file:///Users/liuziqian/Documents/research/COMM_offload/docs/REPRODUCIBILITY.md) 应用 `nccl-2.27.5-1.patch`（非 root 改 `/tmp/gmm_lock`；GCC14 改 `-std=c++17`） | 产物拷入 `$BUNDLE/amem/{libnccl.so.2.27.5,libamem_nccl.so.1}` |
| **B5** | **PyTorch / DeepEP / RL Hooks** | `make -C python/vcomm CUDA_HOME=$CUDA_HOME GPU_ARCH=sm_90`（`libvcomm_pg_hook.so` + `libvcomm_symm_ep.so`）；确保 [rl_lifecycle.py](file:///Users/liuziqian/Documents/research/COMM_offload/python/vcomm/rl_lifecycle.py) 支持 **双向 Scope 隔离**（`train_scope` 与 `rollout_scope` 各自独立 `offload / onload`，不误休眠另一侧进程组！） | 零重编译 `LD_PRELOAD` 接入 PyTorch / veRL / slime |
| **B6** | **只读审计探针 `libm2_audit_probe.so`** | 新建约 80 行 C++ `LD_PRELOAD` 共享库，只读拦截 `cuMemCreate/Map/Unmap/Release`、`cuMemExport/ImportToShareableHandle`、`ibv_reg_dmabuf_mr/reg_mr/dereg_mr`、`cudaHostAlloc/Memcpy/MemcpyAsync` 输出 JSON 统计 | **仅用于 M2 审计趟**，严禁挂进计时趟 |
| **B7** | **32 卡微基准套件** | 基于现有 `benchmarks/` 与 `vcomm_pool/tests/` 扩展为 32 进程（`mpirun / torchrun`）版本，支持按 `local_rank` 绑定就近 NIC 与 NUMA 核 | 覆盖 M2-3、§6 检查、Sub-Eval 1–4 |

### `VCommPool` 精确环境变量控制表（对齐最新 `d3697f3` 源码）

| 环境变量 | 默认值 | 含义 |
| :--- | :---: | :--- |
| `NCCL_CUMEM_ENABLE` | `1` | 开启 CUDA VMM（所有实验必需） |
| `NCCL_NET_GDR_LEVEL` | `SYS` | 开启 GPUDirect RDMA（所有实验必需） |
| `VCOMM_IB_PORT` | `1` | ConnectX-7 端口号 |
| `NCCL_IB_GID_INDEX` | `0` / `3` | IB 用 `0`，RoCE v2 用 `3` |
| `VCOMM_POOL_ENABLE_OFFLOAD` | `1` | Layer-1 卸载机制总开关 |
| `VCOMM_POOL_OPT_CTRL_COMPACT` | `1` | **Opt 1**：Whole-Pool Packed `STATEFUL` Chunk Slab（256B 紧凑打包，任意对象尺寸） |
| `VCOMM_POOL_STATEFUL_RESIDENT_MB` | `0` | **Opt 1 策略旋钮**：`0` = 按 live high-water mark 整池卸载（0 B 休眠残余）；`2` = `<= 2 MiB` 小控制池跳过备份（0 B PCIe、0 KB Host RAM） |
| `VCOMM_POOL_OPT_SUPERSLAB` | `1` | **Opt 2**：连续 VA `SuperSlab` 物理合并（同时覆盖 `SCRATCH` 与 `STATEFUL`） |
| `VCOMM_POOL_OPT_UMBRELLA` | `1` | **Opt 3**：每 SuperSlab 单次 `Umbrella DMA-BUF MR` |
| `VCOMM_POOL_OPT_BATCH` | `1` | **Opt 4**：统一多池批调度 + CPU–GPU 异步流重叠 + RM 锁感知跨卡并发 + `WithWorld` 单屏障 |

---

## Step 2：Motivation 实验详细 Setting（§2 — 100% 纯原生，0 行 VComm 代码）

> **叙事边界铁律**：本节 M1 与 M2 全部运行**纯现有原生系统**，不出现任何 VComm 实现；原 M2a/M2b 不再单设实验，其核心实证数据（`AMem` 泄露量、`"defensive remove"` 计数、`ib_umem_dmabuf` 锁页与 `ibv_rereg_mr EINVAL`）直接随 M1 与 §6 Check 采集并在 §2.1 正文阐明。

---

### Exp-M1：宏观三难困境 —— 三方案双向显存拆解、耗时拆解与吞吐（§2.1，Fig. 1）

#### 1. 精确 Setting
- **集群**：4×8 = **32 卡 H20**。
- **模型（主力 W1）**：**Qwen3-235B-A22B（BF16，~470 GB 权重）**（若服务器未预下 235B，可先用 **Mixtral-8x22B (141B)** 或 **Qwen3-30B-A3B** 跑通同配置并在日志标注）。
- **RL 框架与并行配置**：
  - **Train（Megatron-LM + DeepEP Normal）**：`TP=4, PP=2, EP=8 (跨机), DP=4`，Megatron Distributed Optimizer，BF16 权重 + FP32 梯度/主权重；激活重计算按**“该方案不 OOM 的最轻可用档位”**自动选取（`No Recompute` → `Selective (core_attn+moe_act)` → `Full Block-k` → `Full 100%`）。
  - **Rollout（vLLM / SGLang + DeepEP Low-Latency）**：`DP-Attention + EP=16/32`（若框架暂用纯 TP 则用 `TP=8 × 4 replicas` + `Weight-Sync PG`），开启多 Batch Size Decode CUDA Graph（默认全套 buckets，如 `bs = 1, 2, 4, 8, 16, 24, 32, ..., 256`，共 20–35 张图）。
  - **GRPO 任务参数**：数据集 `MATH / DeepScaleR`，`num_prompts_per_step = 128`（H20-141GB 调至 `192`），`group_size G = 8`（单步共 `1,024` 条轨迹，每副本 `256` 条），`max_prompt_len = 1024`，`max_response_len = 8192`（实际平均长度 ~2.5K–4K，真实长尾分布，目标稳态单步时长 **40–90 s**）。
- **3 个对比方案**：
  1. **`No-Offload`**：仅启用 vLLM/SGLang 权重与 KV `sleep()` 及 Megatron 权重/优化器 offload；Train & Rollout 通信库（NCCL + DeepEP）均不卸载，常驻 HBM。
  2. **`AMem`（Partial Offload）**：`LD_PRELOAD` / 链接 `$BUNDLE/amem`（`AMEM_ENABLE=1`），在 `Train→Rollout` 调用 `ncclPause()`、`Rollout→Train` 调用 `ncclResume()`（双向）；DeepEP 因 AMem 不支持而常驻。同时抓取 1 趟日志统计 `defensive remove` 跳过次数。
  3. **`Full-Teardown`（Destroy-Recreate）**：`Train→Rollout` 时彻底 `dist.destroy_process_group()`（全部训练 PG）+ 销毁 Train DeepEP Buffer + 销毁 Train CUDA Graphs；`Rollout→Train` 时彻底销毁 Rollout PG + Rollout DeepEP Buffer + 释放全部 Rollout Decode CUDA Graphs；切回时全量重新 `init_process_group / new_group` + 重建 DeepEP + Warmup + **重新捕获全部 CUDA Graphs**。
- **采集方法与迭代数**：连续跑 **5 个完整 RL Step**，丢弃 Step 1（冷启动），对 Step 2–5 取均值与标准差；每个阶段边界加 `torch.cuda.synchronize()` + 轻量 CPU Barrier 精确打点。

#### 2. 必须采集的指标与 CSV Schema

- **`results/h20_32gpu/m1_memory_breakdown.csv`**（取 32 卡中 Peak Rank 的稳态峰值，保证两阶段各项相加严格等于单卡 HBM 上限）：
```csv
model,scheme,phase,total_hbm_gib,weights_opt_gib,active_comm_runtime_gib,leaked_nccl_gib,leaked_deepep_gib,avail_kv_or_act_gib,rollout_kv_blocks,rollout_max_bs,rollout_waves,rollout_preemptions,train_recompute_policy,train_recomp_layers_pct
```
- **`results/h20_32gpu/m1_latency_throughput.csv`**（固定同一批 `128 prompts × G=8` 相同随机种子 Prompt 集，拆出 5 大段 + `Full-Teardown` 内部 4 子段）：
```csv
model,scheme,step_id,total_gen_tokens,t_rollout_s,t_train_s,t_weight_sync_s,t_comm_switch_s,t_graph_recapture_s,t_step_total_s,e2e_tok_per_s,norm_throughput,td_destroy_s,td_bootstrap_topo_s,td_qp_deepep_s,td_warmup_s,amem_defensive_remove_cnt
```

#### 3. Fig. 1 绘图规范与验收断言
- **Fig. 1(a)**：Inference & Training 双阶段竖向堆叠 Memory Breakdown（红块突出 `leaked_nccl + leaked_deepep`）。
- **Fig. 1(b)+(c)**：共享 Y 轴的水平 5 段 Latency Breakdown + 同排右侧水平 Throughput 条（直观展现 `Full-Teardown` 计算变短却被 `Comm Re-init + Graph Re-capture` 拉垮）。
- **验收断言**：`AMem` 的跨机通信泄露占比 > 75% 且 `norm_throughput <= 1.00`；`Full-Teardown` 的 `t_rollout_s < No-Offload` 且 `t_train_s < No-Offload`，但 `t_comm_switch_s + t_graph_recapture_s >= 15s`（其中 `t_graph_recapture_s` 占重建开销 >= 50%）。

---

### Exp-M2：原生通信栈 2 MiB 膨胀、千级碎片化与单机 8 卡驱动锁争用（§2.2，Fig. 2）

> 完整细节与原理见 [M2_Motivation_Experiment_Plan_zh.md](file:///Users/liuziqian/Documents/research/COMM_offload/docs/M2_Motivation_Experiment_Plan_zh.md)，此处汇总全部精确 Setting 供服务器端 AI 直接调用。

#### M2-1：2 MiB VMM 写放大与原生卸载低效（Fig. 2b）
- **Setting**：
  - 集群：4×8 = 32 卡 H20；
  - 被测原生系统：`Upstream NCCL 2.32.7`、`Ant AMem`（0 行我方代码）；
  - 扫描矩阵：① 32 卡真实 4D/5D 正交并行（`TP=4, PP=2, DP=4, EP=8, CP=2, World=32` + Rollout 组，共 6–8 组）；② 32 卡固定通信组数梯度 $K \in \{1, 2, 4, 8\}$。
- **两趟分离跑法**：
  - **审计趟**：挂 `libm2_audit_probe.so` + `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=ALLOC`，解析每块控制面原始请求字节累加得 `ctrl_live_kb`、2 MiB 对齐物理占用 `ctrl_vmm_mb`、放大倍数 `bloat_factor`、以及休眠/唤醒实际 PCIe 拷贝量 `pcie_copy_mb_oneway`。
  - **计时趟**：关探针关日志，10 轮稳态（去第 1 轮冷启动，取后 9 轮 Median），记录 `reclaimed_mb`（`cudaMemGetInfo`）、`suspend_ms`、`resume_ms`、`total_ms`、`eff_bw_gibs`。
- **输出 CSV**：`results/h20_32gpu/m2_1_padding_bloat.csv`
```csv
system,nranks,ncomms,ctrl_block_cnt,ctrl_live_kb,ctrl_vmm_mb,bloat_factor,pcie_copy_mb_oneway,reclaimed_mb,total_comm_dyn_mb,reclaim_pct,suspend_ms,resume_ms,total_ms,eff_bw_gibs
```

#### M2-2：32 卡原生通信对象碎片化与语义构成画像（Fig. 2a）
- **Setting**：
  - 在 4×8 = 32 卡 H20 上挂载 `libm2_audit_probe.so`，启动真实主力模型 **W1（Qwen3-235B-A22B）** 的原生 Train（Megatron + DeepEP Normal）与 Rollout（vLLM/SGLang + DeepEP LL）各跑 1 步完成通道懒分配与 MR 注册，辅以 `rdma res show mr` 交叉校验。
  - 按请求大小分 **5 桶**：`< 4 KB`、`4–64 KB`、`64 KB–2 MB`、`2–16 MB`、`> 16 MB`；同时统计 `total_vmm_blocks`、`total_nic_mrs`、`total_p2p_ipc_handles`（标明 `POSIX_FD` 或 `FABRIC`）以及 3 类语义占比（`Stateful Live` / `Stateful 2 MiB Padding` / `Ephemeral Scratch`）。
- **输出 CSV**：`results/h20_32gpu/m2_2_fragmentation_hist.csv` 与 `results/h20_32gpu/m2_2_semantic_profile.csv`
```csv
# m2_2_fragmentation_hist.csv
stack,size_bucket,vmm_alloc_cnt,cnt_pct,live_mb,vmm_mb,vmm_bytes_pct

# m2_2_semantic_profile.csv
stack,total_vmm_blocks,total_nic_mrs,total_p2p_ipc_handles,ipc_handle_type,stateful_live_kb,stateful_padding_mb,scratch_mb,scratch_pct
```

#### M2-3：单机 `1 → 2 → 4 → 8` GPU 并发原生卸载驱动锁恶化（Fig. 2c）
- **Setting（严格控制变量 2 节点 1-to-1 配对协议）**：
  - 使用 `HOST0`（主测机）与 `HOST1`（配对机）；
  - 扫描同节点并发 GPU 数 **$P \in \{1, 2, 4, 8\}$**：每对 `(HOST0:GPU_i, HOST1:GPU_i)`（$i=0\dots P-1$）独立建立 **$K=8$ 个原生 2-rank 跨机 NCCL 通信组**并完成全通道预热；每个进程通过 `numactl/taskset` 绑定专属 NUMA 本地 CPU 核与就近独立 NIC，保证单卡负载 100% 恒定；
  - 被测原生系统：`Upstream NCCL 2.32.7`、`Ant AMem`（关闭审计探针）；
  - 每轮 `Suspend` 和 `Resume` 前用本地共享内存/MPI Barrier 对齐 $P$ 个进程起点，跑 **10 轮稳态**（去第 1 轮），记录单卡 Median、同机最慢卡 Max Straggler 与相对 $P=1$ 的膨胀倍数 `slowdown_vs_1gpu`；对 $P=1$ 与 $P=8$ 额外跑 1 趟 `perf stat` 记录内核态 `cpu_sys_pct` 与 `ioctl` 次数。
- **输出 CSV**：`results/h20_32gpu/m2_3_intranode_contention.csv`
```csv
system,concurrent_gpus_per_node,comms_per_gpu,reclaimed_mb_per_gpu,med_suspend_ms,med_resume_ms,med_total_ms,max_straggler_total_ms,slowdown_vs_1gpu,cpu_sys_pct
```

---

## Step 3：§6 实现正确性与硬件能力快速验证（5 分钟自动校验，不单占 Eval 篇幅）

本组 3 项测试用于支撑 §2.1/§2.3 硬件事实及 §6 正确性陈述（写入 1 份校验 CSV）：

| Check ID | 验证内容 | 执行方式（2–4 台 H20） | 验收断言 |
| :---: | :--- | :--- | :--- |
| **C1** | 标准 Verbs `ibv_rereg_mr(dmabuf)` 失败 & ConnectX-7 Indirect MKey 零基址 vs VA-based 边界 | 运行 [vcomm_invariant_rkey_bench.cpp](file:///Users/liuziqian/Documents/research/COMM_offload/benchmarks/vcomm_invariant_rkey_bench.cpp) 探针段 + [test_va_based_imkey.cpp](file:///Users/liuziqian/Documents/research/COMM_offload/vcomm_pool/tests/test_va_based_imkey.cpp) | `ibv_rereg_mr` 返回 `EINVAL (22)`；Test A（零基址 `lkey+rkey`）`PASS`；Test B（VA-based `raddr`）记录硬件拒绝 |
| **C2** | `1.5 µs Local_Inv` 硬件安全围栏故障注入 | 目标节点 `vcommPoolSuspend` 后将物理页分给 Rollout KV Cache（填满 Canary `0xCAFEBABE`），远端注入 100 次异常单边 `RDMA Write` | 发送端 CQE 100/100 返回 `IBV_WC_REM_ACCESS_ERR (10)`；Canary `0 bit` 污染；`Resume()` 后 QP 自动恢复正常通信 |
| **C3** | 非连续物理碎片 KLM UMR 拼接（`1, 16, 64, 256, 1024` 块 2 MiB 碎片） | 强制用碎片 VMM 块映射 `4 GiB` 对称堆并用多 SGE KLM UMR 绑定到 1 个 `Invariant-RKey`，跨碎块边界单边 RDMA 写 | `1024` 碎片 UMR 重绑 `< 50 µs`，跨边界写 0 bit 误差且带宽跑满线速 |

- **输出 CSV**：`results/h20_32gpu/sec6_correctness_checks.csv`
```csv
check_id,detail,measured_metric,status
```

---

## Step 4：Evaluation 实验详细 Setting（§7 — 4×8 H20，5 图 + 2 表）

---

### Exp-E2E：多模型双向端到端训推一体 RL 评测（§7.2 — Fig. 3 + Fig. 4）

#### 1. 精确模型 × 系统矩阵
- **3 个真实模型（全 32 卡 H20）**：
  - **W1（旗舰 MoE）**：`Qwen3-235B-A22B`（BF16；Train `TP=4, PP=2, EP=8, DP=4` + DeepEP Normal；Rollout `DP-Attn + EP=16/32` + DeepEP LL 或 `TP=8 × 4`；GRPO `128 prompts × G=8`, `max_resp=8192`）
  - **W2（高显存压/长思维链 MoE）**：`Mixtral-8x22B`（BF16；Train `TP=4, PP=2, EP=4, DP=4`, Rollout `TP=4 × 8`）或 `Qwen3-30B-A3B`（BF16；Train `TP=2, EP=16, DP=16`, Rollout `TP=1`, `max_resp=16384`）
  - **W3（Dense 对照）**：`Qwen2.5-72B`（BF16；Train `TP=4, PP=2, CP=2, DP=2`, Rollout `TP=2 × 16`, `max_resp=8192`）
- **每个模型测 6 组系统配置**（严格使用同一批固定种子 Prompt 与相同模型初始化权重）：
  1. `No-Offload`（基准 `1.00×`）
  2. `AMem`（`$BUNDLE/amem`，`AMEM_ENABLE=1`）
  3. `Upstream_NCCL_232`（`$BUNDLE/upstream_nccl`）
  4. `Full_Teardown`（双向销毁重建 + 重捕 Graph）
  5. **`VCommPool_InfOnly`**（消融归因对照：仅 `Train→Rollout` 卸载训练通信，推理通信在 Train 期常驻 → 纯测 Inference Stage Gain）
  6. **`VCommPool_Full`**（双向全栈：`Train Scope ⇄ Rollout Scope` 互相卸载 + `VCOMM_POOL_OPT_CTRL_COMPACT=1` + `RESIDENT_MB=0`）
  - *(外加派生参考值 `Oracle`：`T_oracle = T_rollout(VCommPool_Full) + T_train(VCommPool_Full) + T_weight_sync`，切换耗时为 0)*
- **重计算策略选取规则（严格公平！）**：每个 `(model, scheme)` 均在**不发生 OOM 的前提下选取能跑通的最轻 Megatron 重计算档位**（优先级：`None > Selective(core_attn) > Selective(core_attn+moe_act+ln) > Full-Block(k layers) > Full(100%)`），并在 CSV 中如实记录实际档位与实测 Rollout KV Blocks / Max Batch / Waves / Preemptions。
- **稳态与收敛要求**：
  - 性能测试：每组跑 **5 轮 RL Step**，丢弃第 1 轮，取后 4 轮均值；
  - **收敛性测试（Fig. 4c）**：在 W2（如 `Qwen3-30B-A3B`）上用相同随机种子连续跑满 **50–100 个 GRPO Step**，对比 `VCommPool_Full` vs `No-Offload`。

#### 2. 精确输出 CSV Schema
- **`results/h20_32gpu/e2e_throughput_gain.csv`**（支撑 **Fig. 3a & 3b**）：
```csv
model,scheme,e2e_tok_per_s,e2e_speedup,inf_tok_per_s,inf_speedup,train_samples_per_s,train_speedup,oracle_pct
```
- **`results/h20_32gpu/e2e_memory_breakdown.csv`**（支撑 **Fig. 4a**）：
```csv
model,scheme,phase,total_hbm_gib,weights_opt_gib,active_comm_runtime_gib,leaked_nccl_gib,leaked_deepep_gib,avail_kv_or_act_gib,rollout_kv_blocks,rollout_max_bs,rollout_waves,rollout_preemptions,train_recompute_policy
```
- **`results/h20_32gpu/e2e_latency_breakdown.csv`**（支撑 **Fig. 4b**）：
```csv
model,scheme,t_rollout_s,t_train_s,t_weight_sync_s,t_comm_switch_s,t_graph_recapture_s,t_step_total_s,switch_pct_of_step
```
- **`results/h20_32gpu/e2e_grpo_convergence.csv`**（支撑 **Fig. 4c**）：
```csv
model,scheme,step,reward_mean,policy_loss,kl_div,grad_norm,peak_hbm_rollout_gib,peak_hbm_train_gib
```

---

### Exp-SubEval-1：统一 `VCommPool` 跨栈切换效率（§7.3 — Table 1）

> **定位**：纯粹聚焦**控制面热切换延迟与物理回收率**，零人造基线（不含 `VMM+RKeySync` 与 `Monolithic`）。

#### 1. 三组测试矩阵（全 10 轮稳态取 Median / P99，验证 CUDA Graph `max_err = 0.0`）

- **矩阵 1A — 双边多维正交组（NCCL Thin Adapter `+181/-13 LOC`）**：
  - 拓扑 4 档：
    1. `1N_8GPU_NVLink`：`TP=8, EP=8, World=8`（共 4 组，纯机内 NVLink P2P）
    2. `2N_16GPU_Hybrid`：`TP=8, DP=2, EP=16, World=16`（共 6 组）
    3. `4N_32GPU_Train4D5D`：`TP=4, PP=2, DP=4, EP=8, CP=2, World=32`（共 8 组）
    4. `4N_32GPU_Rollout`：`TP=8 (或 DP-Attn+EP=32) + WeightSync`（含 **24 张不同 BS `1..256` 预捕获 Decode CUDA Graph** 回放验证！）
  - 每档对比 **4 个真实系统**：`Destroy_Recreate`、`Ant_AMem`、`Upstream_NCCL_232`、**`VCommPool`**（默认 `RESIDENT_MB=0`，并可补记一行 `RESIDENT_MB=2`）。
- **矩阵 1B — 单边对称堆（DeepEP on SAME `libvcomm_pool.so`）**：
  - 规模扫描：`EP ∈ {8 (1N), 16 (2N), 32 (4N)}` × `Heap ∈ {1024, 2048, 4096, 8192, 16384}` MB（1–16 GiB）；
  - 对比 **2 个真实系统**：`Destroy_Recreate`（含重建全互联 QP + 全局交换 RKey + 重捕 32 层 MoE / IBGDA Graph）vs **`VCommPool`**（`INVARIANT_MKEY`，验证 `rkey` 按位不变、`sync_ms = 0.000`、UMR `~2–3 µs`、0 重捕）；（注明 `AMem` / `NCCL 2.32` 对单边回收率为 0%）。
- **矩阵 1C — 双栈混合统一批处理（Unified Mixed Batch）**：
  - `4N × 8 = 32 GPUs`：将矩阵 1A 的 8 个正交 NCCL Pool + 矩阵 1B 的 1 个 `8 GiB` DeepEP Pool（总计 ~13–14 GiB/卡）放入**同一次 `vcommPoolSuspendBatch / vcommPoolResumeBatch`** 联合切换，验证一套 `libvcomm_pool.so` 通吃双栈。

#### 2. 输出 CSV Schema：`results/h20_32gpu/subeval1_unified_switching.csv`
```csv
suite,topology,ep_or_ncomms,heap_or_dyn_mb,system,active_hbm_mb,reclaimed_mb,reclaim_pct,residual_mb,suspend_ms,resume_ms,total_ms,p99_total_ms,eff_bw_gibs,rkey_sync_ms,umr_us,graph_pass,graph_total,max_err
```

---

### Exp-SubEval-2：Layer-1 机制 vs. Layer-2 优化（`Opt 1–4`）消融与阶段拆解（§7.4 — Fig. 5）

#### 1. 精确环境变量矩阵（32 卡真实混合双栈：8 正交 NCCL Pools + 1× 8 GiB DeepEP Pool）
所有 6 档配置**物理回收率均保持 ~100%**，严格逐项累加打开 [vcomm_pool.h](file:///Users/liuziqian/Documents/research/COMM_offload/vcomm_pool/include/vcomm_pool.h) 开关（每档跑 10 轮稳态）：

| 配置名 | `OPT_CTRL_COMPACT` | `OPT_SUPERSLAB` | `OPT_UMBRELLA` | `OPT_BATCH` | `STATEFUL_RESIDENT_MB` | 隔离的技术贡献 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Config_0_Base`** | `0` | `0` | `0` | `0` | `0` | 纯 Layer-1 机制（打破死锁实现 ~100% 回收，无加速优化） |
| **`Config_1_Opt1_StatefulPool`** | `1` | `0` | `0` | `0` | `0` | + Opt 1：Whole-Pool Packed `STATEFUL` Slab（消除 ~1,800× 写放大 + 活跃期立省 ~0.8–1.2 GiB HBM） |
| **`Config_2_Opt2_SuperSlab`** | `1` | `1` | `0` | `0` | `0` | + Opt 2：连续 VA `SuperSlab` VMM 合并（`SCRATCH + STATEFUL`） |
| **`Config_3_Opt3_UmbrellaMR`** | `1` | `1` | `1` | `0` | `0` | + Opt 3：单次 `Umbrella DMA-BUF MR`（千级 `leaf_mr` → 每池 1 个） |
| **`Config_4_Opt4_FullBatch_0BRes`** | `1` | `1` | `1` | `1` | `0` | + Opt 4：统一批调度 + CPU–GPU 异步流重叠 + RM 锁感知并发 + `WithWorld` 单屏障（**0 B 休眠残余，默认满配**） |
| **`Config_4b_FullBatch_Skip2MB`** | `1` | `1` | `1` | `1` | `2` | 同 Config 4，开启 `<=2 MiB` 小控制池免备份（**0 B PCIe、0 KB Host RAM**） |

#### 2. 细粒度阶段拆解（Fig. 5b）
对 `Config_4` 采集 `vcommPoolGetStats()` 全字段 + 屏障/P2P IPC 计时器，拆解到微秒级：
- **Suspend 阶段**：`quiesce_us`、`fence_dereg_us`（`Local_Inv + leaf_mr dereg`）、`stateful_d2h_us`、`vmm_unmap_us`、`barrier_susp_us`；
- **Resume 阶段**：`vmm_map_us`、`p2p_ipc_reimport_us`、`gpu_enqueue_us`（`cudaMemsetAsync + 1 contiguous H2D`）、`mr_rebind_umr_us`（与 GPU 清零/恢复并发重叠！）、`gpu_sync_tail_us`、`barrier_res_us`。

#### 3. 输出 CSV Schema
- **`results/h20_32gpu/subeval2_ablation.csv`**：
```csv
config,opt1_compact,opt2_slab,opt3_umbrella,opt4_batch,resident_mb,active_hbm_mb,reclaimed_mb,reclaim_pct,host_backup_kb,leaf_mr_cnt,suspend_ms,resume_ms,total_ms,speedup_vs_base,graph_pass
```
- **`results/h20_32gpu/subeval2_stage_breakdown.csv`**：
```csv
config,phase,stage_name,latency_us,pct_of_phase
```

---

### Exp-SubEval-3：`NCCL` & `DeepEP` 数据面性能对比 + `VCommPool` 管理开销与 500 轮零泄漏审计（§7.5 — Fig. 6 + Table 2）

> **注意**：已砍掉一次性作业启动耗时；本节专注于 **① 挂接 `VCommPool` 唤醒后的真实通信性能对比；② 空间/CPU/GPU/NIC 管理代价与 500 轮长跑零泄漏**。

#### 3A. 双边 `NCCL` 数据面性能对比（Fig. 6a）
- **Setting**：4×8 = **32 卡 H20**，对比 **未修改原生 `Upstream NCCL 2.32.7`** vs **`NCCL + VCommPool`（经过 3 轮完整 Suspend/Resume 唤醒后！）**。
- **算子**：`AllReduce` 与 `AlltoAll`（FP16/BF16 与 FP32）。
- **消息尺寸扫描（10 档，覆盖 `LL / LL128 / SIMPLE`）**：`8 KB, 32 KB, 128 KB, 512 KB, 2 MB, 8 MB, 32 MB, 64 MB, 128 MB, 256 MB`；每档 50 轮 Warmup + 200 轮计时，记录 `latency_us` 与 `busbw_gbs`。
- **验收断言**：全部消息尺寸下相对原生的差异 `abs(busbw_diff_pct) < 1.0%`（大包 `< 0.5%`）。
- **输出 CSV**：`results/h20_32gpu/subeval3_nccl_dataplane.csv`
```csv
collective,msg_bytes,vanilla_lat_us,vcomm_lat_us,lat_diff_pct,vanilla_busbw_gbs,vcomm_busbw_gbs,bw_diff_pct
```

#### 3B. 单边 `DeepEP` 数据面性能对比（Fig. 6b）
- **Setting**：4×8 = **32 卡 H20**（扫 `EP ∈ {8, 16, 32}`），对比 **原生 `DeepEP`（Direct `dma-buf` MR）** vs **`DeepEP + VCommPool`（ConnectX-7 `Indirect MKey` + KLM，经 3 轮 Suspend/Resume 唤醒后！）**。
- **双模式 + 微小包 RTT 实测**：
  1. **DeepEP Normal（训练高吞吐模式）**：`hidden = 7168`（或 `4096`），`top_k = 8`，`num_tokens_per_rank ∈ {1024, 4096, 8192}`，测 Dispatch 与 Combine 的 **RDMA/NVLink 有效带宽（GB/s）与延迟（µs）**；
  2. **DeepEP Low-Latency（推理 IBGDA + CUDA Graph 模式）**：`num_tokens_per_rank ∈ {16, 64, 128}`，测 Dispatch 与 Combine 的 **端到端微秒延迟（µs）**；
  3. **ConnectX-7 `Indirect MKey` 硬件 KLM 查表微小包 RTT**：在 2 节点间测 `64 B, 256 B, 1 KB, 4 KB` 单边 `IBV_WR_RDMA_WRITE` RTT（Direct MR vs Indirect MKey，10,000 次取中位数，量化硬件间接层增量延迟，预期 `< 0.05 µs`）。
- **输出 CSV**：`results/h20_32gpu/subeval3_deepep_dataplane.csv`
```csv
mode,ep_ranks,payload_desc,op,vanilla_lat_us,vcomm_lat_us,lat_overhead_us,vanilla_bw_gbs,vcomm_bw_gbs,bw_diff_pct
```

#### 3C. 虚拟化层管理开销账单 & 500 轮跨层零泄漏审计（Table 2）
- **采集项（32 卡 H20 混合双栈：8 NCCL Pools + 1× 8 GiB DeepEP Pool）**：
  1. **Host 锁页缓存**：读取 `vcommPoolGetStats().host_arena_bytes`（分别测 `RESIDENT_MB=0` [~512 KB] 与 `RESIDENT_MB=2` [0 KB]）；
  2. **CPU 元数据空间**：统计进程内全部 `vcommPool / AllocEntry / RegisteredMrSlot` 堆内存字节数；
  3. **GPU 空间**：VA 预留大小（0 B 物理 HBM）、休眠物理残余（`< 0.05%`）、以及**双向切换（`Train Scope ⇄ Rollout Scope`）瞬间 1 ms 高频采样峰值 HBM（验证 0 MB 峰值叠加）**；
  4. **ConnectX-7 NIC 资源**：`rdma res show mr` 与 `rdma res show qp` 对比原生 vs `VCommPool`（统计 `umr_qp`、`Indirect MKey` 增量，以及活跃期 `leaf_mr` 从 `~1,280 → ~8`、休眠期 `→ 0`）；
  5. **CPU / GPU 调度开销**：稳态训推 60 秒用 `pidstat -t` 测 `PersistentWorkerPool` CPU 占用（应为 `0.0%`）；测切换期线程池唤醒延迟（µs）与 `getrusage` CPU time；确认稳态 CUDA Graph 节点数增量 = `0`、Kernel Launch 增量 = `0`、**自定义 CUDA Kernel = `0`**，切换期 GPU 仅发 `cudaMemsetAsync` + 1 次连续 `cudaMemcpyAsync`；
  6. **500 轮连续切换零泄漏与尾延迟审计**：32 卡连续执行 **500 轮** `SuspendBatch → 分配临时 Rollout 张量并校验 → ResumeBatch → 真实通信 + CUDA Graph 回放`，每 10 轮记录一次 `gpu_sleep_hbm_mb`、`host_arena_kb`、`/proc/self/fd` 数量、`rdma res show mr` 数量，以及全部 500 轮的 `P50 / P95 / P99 / Max` 延迟。
- **输出 CSV**：`results/h20_32gpu/subeval3_overhead_audit.csv` 与 `results/h20_32gpu/subeval3_500cycle_stability.csv`
```csv
# subeval3_overhead_audit.csv
category,metric_name,baseline_value,vcomm_offload0_value,vcomm_skip2mb_value,unit

# subeval3_500cycle_stability.csv
cycle,suspend_ms,resume_ms,total_ms,gpu_sleep_hbm_mb,host_arena_kb,open_fd_cnt,nic_leaf_mr_active_cnt,nic_leaf_mr_sleep_cnt,graph_max_err
```

---

### Exp-SubEval-4：多维度可扩展性（§7.6 — Fig. 7，3-Panel 横排图）

> **定位**：剔除受 KV Cache 制约的 batch-size 扫描，聚焦 **3 条完全正交的真实系统扩展轴**。

#### 4A. Fig. 7(a) — 通信组数 $K$ 扩展与异构正交防死锁
- **Setting**：固定 **4×8 = 32 卡 H20**，扫描每卡隶属的异构正交通信组数量 **$K \in \{1, 2, 4, 8, 12, 16\}$**（涵盖 `World=32`、`TP=4/8`、`PP=2/4`、`DP=4/8`、`EP=8/16`、`CP=2` 及多流重叠/Rollout 组，单卡动态通信显存从 `<1 GiB` 随 $K$ 自然扩至 `12+ GiB`）。
- **对抗性乱序传参**：在 32 个 Rank 上故意以**循环冲突顺序**构造待休眠通信组数组 `comms[0..K-1]`。
- **对比方案**：`Destroy_Recreate`、`Ant_AMem`、`Upstream_NCCL_232`、`VCommPool_SerialBarrier`（设 10 s 超时，**记录预期死锁 `DEADLOCK`**）、`VCommPool_ConcurrentBarrier (worldComm=NULL)`、**`VCommPool_WithWorld`**。
- **输出 CSV**：`results/h20_32gpu/subeval4a_k_scaling.csv`
```csv
ncomms_k,total_dyn_hbm_mb,system,reclaimed_mb,suspend_ms,resume_ms,total_ms,deadlock_status,graph_pass
```

#### 4B. Fig. 7(b) — 单节点多卡并发密度扩展（`1 → 2 → 4 → 8 GPUs/Node`）& 8 卡 NVLink P2P IPC
- **Setting**：
  1. **同机驱动锁争用对照（正面呼应 M2-3！）**：采用与 M2-3 完全相同的 2 节点 1-to-1 配对控制变量协议（$K=8$ 组/卡、NUMA 独立绑核、$P \in \{1, 2, 4, 8\}$ 并发卡/机），将 **`VCommPool`** 与原生 **`Upstream NCCL 2.32.7`**、**`Config_0_Base`** 同图对比；
  2. **真实单机 8 卡 NVLink P2P IPC 并行重导入**：在单台 8 卡 H20 上启动真实 8 进程（每张 GPU 向其余 7 张 peer GPU 互导 `64 / 128 / 256` 个 `4 MB` 缓冲区，共 `256 / 512 / 1,024 MB`），扫描导入线程数 `T ∈ {1, 2, 4, 8}`（若集群支持 Hopper `FABRIC`，同步记录 `POSIX_FD` vs `FABRIC`）。
- **输出 CSV**：`results/h20_32gpu/subeval4b_intranode_density.csv` 与 `results/h20_32gpu/subeval4b_p2p_ipc.csv`
```csv
# subeval4b_intranode_density.csv
system,concurrent_gpus_per_node,comms_per_gpu,reclaimed_mb_per_gpu,med_total_ms,max_straggler_ms,slowdown_vs_1gpu

# subeval4b_p2p_ipc.csv
handle_type,handles_per_gpu,total_mb_per_gpu,threads,reimport_ms,speedup_vs_1t,verify_pass
```

#### 4C. Fig. 7(c) — 跨节点集群规模扩展（`8 → 16 → 32` 实测 + `64 → 1,024` 卡校准投影）
- **实测段（`MEASURED`）**：在 `1N×8 (8 GPUs)`、`2N×8 (16 GPUs)`、`4N×8 (32 GPUs)` 上实测 `VCommPool`（Train+Rollout 完整双向切换，含 8 正交 NCCL 组 + 8 GiB DeepEP 堆 `EP=8/16/32`）与 `Destroy_Recreate` 的完整切换耗时，并分别导出子项：`t_local_vmm_mr_umr_ms`、`t_intranode_ipc_ms`、`t_global_barrier_ms`。
- **校准投影公式（`PROJECTED`，用于 $N \in \{64, 128, 256, 512, 1024\}$ GPUs，每机 8 卡 + Rail-Optimized NIC）**：
  - **`VCommPool`**：
    $$T_{\text{VComm}}(N) = T_{\text{local}}(32) + T_{\text{ipc}}(8\text{ GPU/node}) + \alpha_{\text{bar}} \cdot \log_2(N / 8)$$
    其中 $\alpha_{\text{bar}}$ 由 `8 / 16 / 32` 卡实测的跨节点 `WithWorld` 屏障斜率标定（单边 DeepEP 同步恒为 `0.000 ms`），千卡规模预计稳控在 **`< 100 ms`**。
  - **`Destroy_Recreate`**：按 `8 / 16 / 32` 卡实测分别拟合 `T_graph_recapture`（常数基座 `15–30+ s`）+ `T_init_qp(N)`（按 `a + b·N + c·N·log2(N)` 最小二乘拟合全互联 QP 与多组 Bootstrap 膨胀）。
- **输出 CSV**：`results/h20_32gpu/subeval4c_cluster_scaling.csv`
```csv
gpus,nodes,data_type,system,t_local_ms,t_ipc_ms,t_sync_or_init_ms,t_graph_ms,total_switch_ms
```

---

## Step 5：全论文图表总索引与推荐执行顺序

### 5.1 全文 7 图 + 2 表清单（与 CSV 一一映射）

| 论文位置 | 图 / 表 | 输入 CSV 文件 |
| :--- | :--- | :--- |
| **§2.1 M1** | **Fig. 1**（双阶段显存 + 共享 Y 轴水平耗时 & 同排吞吐） | `m1_memory_breakdown.csv`, `m1_latency_throughput.csv` |
| **§2.2 M2** | **Fig. 2**（碎片直方图 + 2 MiB 写放大 + 单机 1→8 卡锁争用） | `m2_1_padding_bloat.csv`, `m2_2_*.csv`, `m2_3_intranode_contention.csv` |
| **§7.2 E2E** | **Fig. 3**（Hero 多模型总吞吐 Gain + Inf/Train 分阶段 Gain） | `e2e_throughput_gain.csv` |
| **§7.2 E2E** | **Fig. 4**（双阶段显存拆解 + 总耗时拆解 + 100 步 GRPO 收敛） | `e2e_memory_breakdown.csv`, `e2e_latency_breakdown.csv`, `e2e_grpo_convergence.csv` |
| **§7.3 Sub-Eval 1** | **Table 1**（统一 `VCommPool` 跨栈切换效率主表） | `subeval1_unified_switching.csv` |
| **§7.4 Sub-Eval 2** | **Fig. 5**（`Config 0→4b` 阶梯消融 + 微秒级阶段拆解） | `subeval2_ablation.csv`, `subeval2_stage_breakdown.csv` |
| **§7.5 Sub-Eval 3** | **Fig. 6 + Table 2**（32 卡 NCCL/DeepEP 通信对比 + 开销/500 轮零泄漏） | `subeval3_nccl_dataplane.csv`, `subeval3_deepep_dataplane.csv`, `subeval3_overhead_audit.csv`, `subeval3_500cycle_stability.csv` |
| **§7.6 Sub-Eval 4** | **Fig. 7**（3-Panel 可扩展性：$K$ / 单机密度 / 集群外推） | `subeval4a_k_scaling.csv`, `subeval4b_*.csv`, `subeval4c_cluster_scaling.csv` |
| **§6 Impl** | **正文 3 句话正确性检验**（`Local_Inv` / 1024 碎片 / `EINVAL`） | `sec6_correctness_checks.csv` |

### 5.2 服务器端 AI 自动化执行流水线（推荐顺序）

```text
[Phase 0] Step 0 环境探测 -> 生成 cluster_profile.env
    │
[Phase 1] Step 1 编译 B1..B7 (libvcomm_pool.so, VCommPool-NCCL, Upstream NCCL, AMem, libm2_audit_probe.so)
    │
[Phase 2] Step 3 正确性快检 (C1, C2, C3, ~5 min) -> 确认 H20+CX7 全部硬件原语 PASS
    │
[Phase 3] Step 2 Motivation M2 (M2-1, M2-2, M2-3 -> Fig. 2, ~2 h)
    │
[Phase 4] Step 4 微基准四连拍 (Sub-Eval 1 -> Sub-Eval 2 -> Sub-Eval 3 [含500轮] -> Sub-Eval 4, ~4-6 h)
    │
[Phase 5] 真实 RL 框架接入 (veRL/slime + Megatron + DeepEP + vLLM/SGLang 双向 Scope)
          ├─ 先跑 W2 (Qwen3-30B-A3B / Mixtral-8x22B) 全 6 系统 + 50-100 步 GRPO 收敛
          ├─ 再跑主力 W1 (Qwen3-235B-A22B) -> 同时产出 M1 (Fig. 1) 与 E2E (Fig. 3, Fig. 4)
          └─ 最后跑 Dense 对照 W3 (Qwen2.5-72B) 补齐 Fig. 3/4
    │
[Phase 6] 汇总校验全部 CSV 断言 + 批量生成 PDF/SVG 论文图表至 figures/h20_32gpu/
```
