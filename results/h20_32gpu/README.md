# 4×8 H20 (32-GPU) Colocated RL Experimental Results Archive

本目录归档了 **4×8 = 32 张 NVIDIA H20**（单卡可用显存 `95.00 GiB`，ConnectX-7 RoCEv2 多口聚合 `GID=3`，`CUDA 12.9`）集群上的真实双向共置 RL 端到端评测结果与论文图表。

---

## 1. 归档文件清单

- **`h20_moe_scale_summary_4x8.jsonl`**：多 MoE 模型扩展评测合并结果（稳态 Step 2–3 均值及逐 step 原始记录 `raw_steps`）。
- **`h20_e2e_compare_qwen3_5_122b_a10b_4x8.jsonl`**：`Qwen3.5-122B-A10B`（`122.11B / A9.77B`）4 方案端到端原始 JSONL。
- **`h20_e2e_compare_qwen3_235b_a22b_4x8.jsonl`**：`Qwen3-235B-A22B`（`235.09B / A22.14B`）4 方案端到端原始 JSONL。
- **`h20_slime_qwen3_5_122b_a10b_4x8.json`**：`THUDM/slime` + `DeepEP` 显存瀑布流与 `0.70..0.90` 静态池利用率敏感性扫描。
- **`figures/fig_h20_32gpu_qwen35_122b_breakdown.{pdf,png}`**：`Qwen3.5-122B-A10B` 竖向显存拆解 + 横向阶段耗时拆解三联论文图。

---

## 2. 多 MoE 模型端到端核心汇总（单轮训练量 + 单轮时间 + 端到端 Gain）

统一采用 SGLang 共置默认静态池比例 `mem_fraction_static = 0.70`，每方案运行 3 步（Step 1 Warmup，统计 Step 2–3 稳态均值）：

| 模型 (`MODEL_NAME`) | 官方精确结构与非对称并行 (`32×H20`) | 单轮训练量 (`1-Iter Workload`) | `No-Offload` (`s`) | `NCCL 2.32` (`s`) | `Full_Teardown` (`s`) | `VCommPool_Full` (`s`) | **vs `No-Offload`** | **vs `NCCL 2.32`** | **vs `Full_Teardown`** |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen3-30B-A3B`** (`30.5B/A3.3B`) | `48L`, `H=2048`, `32Q/4KV (hd=128, QK-Norm)`, `128E-Top8`, `TP2PP1EP32 <-> Roll TP1` | `1,024` 轨迹 / **`10.30M`** gen tok (`32K` max，新默认值) | `24.60s` | `25.13s` | `30.83s` | **`17.62s`** | **`1.40×`** | **`1.43×`** | **`1.75×`** |
| **`GLM-4.5-Air`** (`106.3B/A12.1B`) | `46L` (L0 Dense `10944` + 45 MoE), `H=4096`, `96Q/8KV`, `128E-Top8+1S`, `TP2PP1EP32 <-> Roll TP4` | `1,024` 轨迹 / **`20.60M`** gen tok (`32K` max) | `55.43s` | `55.40s` | `57.82s` | **`44.21s`** | **`1.25×`** | **`1.25×`** | **`1.31×`** |
| **`Qwen3.5-122B-A10B`** (`122.1B/A9.8B`) | `48L` (`36 DeltaNet + 12 GatedAttn`), `H=3072`, `256E-Top8+1S`, `TP2EP32 <-> Roll TP4` | `1,024` 轨迹 / `20.60M` gen tok (`32K` max, `131K` train tok) | `36.53s` | `37.69s` | `44.28s` | **`27.51s`** | **`1.33×`** | **`1.37×`** | **`1.61×`** |
| **`Qwen3-235B-A22B`** (`235.1B/A22.1B`) | `94L`, `H=4096`, `64Q/4KV (hd=128, QK-Norm)`, `128E-Top8`, `TP4PP2EP32 <-> Roll TP8` | `512` 轨迹 / `5.14M` gen tok (`16K` max, `131K` train tok) | `56.19s` | `56.73s` | `59.46s` | **`43.35s`** | **`1.30×`** | **`1.31×`** | **`1.37×`** |
| **`Qwen3.5-397B-A17B`** (`396.4B/A17.4B`) | `60L` (`45 DeltaNet + 15 GatedAttn`), `H=4096`, `512E-Top10+1S`, `TP16PP2EP32 <-> Roll TP16` | `512` 轨迹 / `~10.3M` gen tok (`32K` max) | *待跑* | *待跑* | *待跑* | *待跑* | — | — | — |
| **`gpt-oss-120b`** (`116.8B/A5.7B`) | `36L` (18 Slide `win=128` + 18 Full), `H=2880`, `64Q/8KV hd=64`, `128E-Top4`, `TP2EP32 <-> Roll TP4` | `1,024` 轨迹 / `~10.3M` gen tok (`32K` max) | *待跑* | *待跑* | *待跑* | *待跑* | — | — | — |

---

## 3. 各模型详细阶段与显存拆解

### 3.0 `Qwen3-30B-A3B`（`30.53B` 总参数 / `3.30B` 激活，`48L`, `Train TP2PP1EP32 <-> Rollout TP1`）

- **数据来源**：用户提供的 2026-12-02 终端汇总输出（统一后 `32K / 128 prompts` 默认值）；**尚未归档原始 JSONL**，因此没有 KV 容量、MaxBS/Waves、Train 激活池与显存泄漏等拆解字段。
- **单轮训练量**：`1,024` 轨迹/轮，生成并打分 **`10.30M` tokens/轮**。

| Scheme | Iter Time (s) | Stage `Roll/Trn/Sw+Gr` (s) | 1-Iter Workload | E2E tok/s | **E2E Gain** |
| :--- | ---: | :--- | :--- | ---: | ---: |
| `No-Offload` | `24.60` | `21.6 / 2.9 / 0.0` | `1024 traj (10.30M)` | `418,571.1` | `1.00×` |
| `Upstream_NCCL_232` | `25.13` | `20.8 / 3.4 / 0.8` | `1024 traj (10.30M)` | `409,806.2` | `0.98×` |
| `Full_Teardown` | `30.83` | `14.4 / 2.5 / 13.7` | `1024 traj (10.30M)` | `334,036.8` | `0.80×` |
| **`VCommPool_Full` (Ours)** | **`17.62`** | **`14.2 / 2.4 / 0.8`** | `1024 traj (10.30M)` | **`584,408.4`** | **`1.40×`** |

- **相对加速**：vs `No-Offload` **`1.40×`**、vs `Upstream_NCCL_232` **`1.43×`**、vs `Full_Teardown` **`1.75×`**。`Full_Teardown` 的 `Sw+Gr=13.7s` 占单轮 `44.4%`，是 30B 档位上 VComm 优势最大的一项（小模型 Rollout 相对便宜，重建开销占比更高）。

### 3.0b `GLM-4.5-Air`（`106.27B` 总参数 / `12.10B` 激活，`46L` L0 Dense + 45 MoE, `Train TP2PP1EP32 <-> Rollout TP4`）

- **数据来源**：用户提供的 2026-12-02 `scale` 运行汇总（新 `32K/128` 默认值）。`Upstream_NCCL_232` 首轮因 PXN 未禁用失败，补 `NCCL_PXN_DISABLE=1` 后重跑成功；原始 JSONL 尚未归档。
- **单轮训练量**：`1,024` 轨迹 / `20.60M` gen tok。四方案 `NoOff / NCCL232 / Teardown / VComm = 55.43 / 55.40 / 57.82 / 44.21 s`，Gain `1.25× / 1.25× / 1.31×`。
- **No-Offload 逐 step 记录（用户贴出的原始日志）**：

| Step | KV `GiB` (MaxBS/Waves) | Act `GiB` (档位) | Roll (s) | Train (s) | Switch (s) | GraphRecap (s) |
| :-- | :-- | :-- | --: | --: | --: | --: |
| 1 | `11.23` (`7` / `19`) | `14.35` (`Selective(core_attn+moe_act)`) | `46.19` | `7.46` | `0.003` | `0.000` |
| 2 | `10.81` (`7` / `19`) | `14.08` (`Selective(core_attn+moe_act)`) | `46.59` | `7.56` | `0.002` | `0.000` |
| 3 | `10.74` (`7` / `19`) | `14.04` (`Selective(core_attn+moe_act)`) | `45.78` | `8.02` | `0.002` | `0.000` |

- **观察**：GLM 的 `Teardown` 只比 NoOff 慢 `2.39s`（`57.82 vs 55.43`），说明其重建惩罚大部分被更长的 Rollout（`~46s`）摊薄；VComm 主要靠释放训练通信泄露扩大 KV 池来缩短 Rollout，Gain `1.25×` 低于 30B 的 `1.40×`。

### 3.1 `Qwen3-235B-A22B`（`235.09B` 总参数 / `22.14B` 激活，`94L`, `Train TP4PP2EP32 <-> Rollout TP8`）
- **单轮训练工作量**：`64 prompts × 8 = 512` 条轨迹/轮，生成并打分 **`5,135,147` (`5.14M`) tokens/轮**（`MaxResp=16384`），GRPO 优化器步训练 **`131,072` tokens/轮**。
- **单卡权重与状态规模**：Rollout 权重 `54.74 GiB/GPU`（`TP=8`，4 个独立推理副本，单卡 `1` 个复制 KV 头 = `47.0 KiB/tok`）；Train 分片权重+FP32 主权重优化器 `41.08 GiB/GPU`（`PP=2` 每级 47 层，`EP=32` 每卡 4 个本地专家）。

| Scheme | 单轮总时间 | `Roll(s)` | `Train(s)` | `WS(s)` | `Switch(s)` | `GraphRecap(s)` | Rollout `Avail KV` (`MaxBS` / `Waves`) | Train `Act. Pool` & 重计算档位 | E2E `tok/s` (`traj/s`) | **E2E Gain** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| **`No-Offload`** | `56.19s` | `49.66s` | `6.14s` | `0.38s` | `0.002s` | `0.000s` | `5.53 GiB` (Leak `4.94G`, `BS=7` / `19w`) | `30.70 GiB` (`65%` attn+moe) | `91,386.5` (`9.11`) | `1.00×` |
| **`Upstream_NCCL_232`** | `56.73s` | `49.28s` | `6.28s` | `0.31s` | `0.851s` | `0.000s` | `5.68 GiB` (Leak `4.90G`, `BS=7` / `19w`) | `30.70 GiB` (`65%` attn+moe) | `90,520.2` (`9.03`) | `0.99×` |
| **`Full_Teardown`** | `59.46s` | `35.74s` | `6.57s` | `0.33s` | `11.089s` | `5.745s` | `9.48 GiB` (`0.00G` Leak, `BS=12` / `11w`) | `34.17 GiB` (`35%` attn only) | `86,360.6` (`8.61`) | `0.95×` |
| **`VCommPool_Full` (Ours)** | **`43.35s`** | **`36.29s`** | **`5.53s`** | `0.35s` | **`1.174s`** | **`0.000s`** | **`10.52 GiB` (`+90.4%`, `BS=14` / `10w`)** | **`33.97 GiB` (`35%` attn only)** | **`118,467.0` (`11.81`)** | **`1.30×`** |

- **关键发现**：
  1. **双向收益同时兑现**：`VCommPool_Full` 在 Rollout 阶段释放 `4.94 GiB` 训练通信泄漏，使可用 KV Cache 从 `5.53 GiB` 翻倍至 **`10.52 GiB`（`+90.4%`）**，单副本并发度从 `7` 翻倍至 **`14`**、波次从 `19` 压降至 **`10`**（Rollout 耗时 `49.66s -> 36.29s`，快 **`1.37×`**）；同时在 Train 阶段释放 `3.58 GiB` 推理通信泄漏，使激活可用显存跨过选择性重计算阈值（`30.70 -> 33.97 GiB`），重计算比例从 `65%` 降至 `35%`，**训练耗时从 `6.14s` 进一步缩短至 `5.53s`（快 `11.1%`）**。
  2. **彻底消除重建与重捕获惩罚**：`Full_Teardown` 虽同样减少了推理波次，但每轮付出 `11.089s` 通信组/RDMA QP/MR 销毁重建（Destroy `2.40s` + Bootstrap/Topo `2.09s` + QP/DeepEP `5.14s`）+ `5.745s` 24 档 Decode CUDA Graph 重捕获 = **`16.834s`（占整轮 `28.31%`）**，导致端到端反而慢至 `59.46s`（`0.95×`）；`VCommPool_Full` 凭借 VA 不变性与 Indirect MKey 免重注册仅需 **`1.174s + 0.000s`**（切换快 **`14.3×`**）。

---

### 3.2 `Qwen3.5-122B-A10B`（`122.11B` 总参数 / `9.77B` 激活，`48L` 3:1 Hybrid DeltaNet, `Train TP2EP32 <-> Rollout TP4`）
- **单轮训练工作量**：`128 prompts × 8 = 1,024` 条轨迹/轮，生成并打分 **`20,595,498` (`20.60M`) tokens/轮**（`MaxResp=32768`），GRPO 优化器步训练 **`131,072` tokens/轮**。

| Scheme | 单轮总时间 | `Roll(s)` | `Train(s)` | `WS(s)` | `Switch(s)` | `GraphRecap(s)` | Rollout `Avail KV` (`MaxBS` / `Waves`) | Train `Act. Pool` & 重计算档位 | E2E `tok/s` (`traj/s`) | **E2E Gain** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| **`No-Offload`** | `36.53s` | `28.98s` | `7.10s` | `0.45s` | `0.002s` | `0.000s` | `3.46 GiB` (Leak `4.89G`, `BS=8` / `16w`) | `15.71 GiB` (`65%` attn+moe) | `563,773.4` (`28.03`) | `1.00×` |
| **`Upstream_NCCL_232`** | `37.69s` | `29.03s` | `7.15s` | `0.49s` | `1.020s` | `0.000s` | `3.59 GiB` (Leak `4.74G`, `BS=8` / `16w`) | `15.71 GiB` (`65%` attn+moe) | `546,515.7` (`27.17`) | `0.97×` |
| **`Full_Teardown`** | `44.28s` | `21.98s` | `6.35s` | `0.51s` | `10.692s` | `4.743s` | `7.39 GiB` (`0.00G` Leak, `BS=17` / `8w`) | `19.09 GiB` (`35%` attn only) | `465,094.0` (`23.12`) | `0.82×` |
| **`VCommPool_Full` (Ours)** | **`27.51s`** | **`18.94s`** | `7.16s` | `0.48s` | **`0.927s`** | **`0.000s`** | **`8.25 GiB` (`+138%`, `BS=19` / `7w`)** | **`18.91 GiB` (`35%` attn only)** | **`748,564.6` (`37.22`)** | **`1.33×`** |

#### 3.2.1 显存归属与 `mem_fraction_static=0.70` 的精确语义（`fig_..._breakdown_ab` 的读图依据）

共置 RL 单卡 `95.00 GiB` 上同时驻留两套**静态**通信池，所谓 "leak" 并非内存泄漏，而是**对侧通信池未释放、白占显存**（`eval_e2e_slime_32gpu.py:1661-1673`）：

- **train 通信池** = `train_nccl (~0.19) + train_ep (DeepEP ~4.7)` ≈ **`4.9 GiB`**；在 rollout 阶段若未释放 → `leak_*_inf`（No-Offload `4.89G`、Upstream `4.74G`、Teardown/VComm `0`）。
- **rollout 通信池** = `roll_nccl + roll_ep (SymmEP)` ≈ **`3.6 GiB`**；在 train 阶段若未释放 → `leak_*_trn`。

`mem_fraction_static=0.70` 只圈住 SGLang **静态池**（代码 `:1499-1501`）：
`static_kv = 0.70×95 − rollout_weights − non_rollout_resident`，其中 `non_rollout_resident`（`:1482`）**含未释放的 train 通信池** → **train 通信池泄漏算在 0.70 静态池内部**，不在上方 30% 动态区。静态池实测闭合到 `66.50 GiB`：

| Scheme | Weights | Train comm leak (in roll) | KV Cache | Resident | 合计 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| No-Offload | 56.86 | 4.89 | 3.46 | 1.29 | 66.50 |
| Upstream 2.32 | 56.86 | 4.74 | 3.59 | 1.32 | 66.50 |
| Full_Teardown | 56.86 | 0.00 | 7.39 | 2.25 | 66.50 |
| VCommPool | 56.86 | 0.00 | 8.25 | 1.39 | 66.50 |

**Gain 机制铁证**：Teardown/VComm 把 train 通信池 `4.9G` pause/destroy 掉（`leak→0`），KV 从 `3.46 → 7.39/8.25 GiB`（`+4~4.8G`，与释放量一一对应），`MaxBS 8→17/19`、`Waves 16→8/7`，rollout 大幅缩短。

**关于上方 30%（28.5 GiB）与图中画法的诚实说明**：`mem_fraction_static=0.70` 静态池之上、以及静态池内的 `Resident`（`1.29/1.39G`，= `66.5 − weights − leak − KV`）都**没有 E2E 实测字段**——前者是未计量的显存余量（rollout 期间实际装着激活、临时 buffer、真正分配的 KV tensor `≈ avail_kv × 0.85`、CUDA Graph workspace 等），后者是反推残差。E2E JSONL 只记录 `weights / train-comm-leak / KV quota` 三项，合计约 `65 GiB`；但独立 slime 显存瀑布流（`h20_slime_...json`，同模型、不同 TP/PP 拓扑）实测 rollout 峰值 **`81.77 GiB`**，证明这段 runtime 占用确实存在。

**当前 `fig_..._breakdown_ab` 的图 (a) 按四类划分并画到 `81.8 GiB` 峰值**（自下而上）：

| 类别 | 数据来源 | No-Offload | Upstream | Teardown | VCommPool |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Weights** | `rollout_weights_gib`（实测） | 56.86 | 56.86 | 56.86 | 56.86 |
| **Active comm** | `roll_active_comm_gib`，rollout 侧活跃 NCCL+EP（实测） | 3.58 | 3.58 | 3.58 | 3.63 |
| **Activation + KV cache** | `81.77 − weights − active − pinned`（残差） | 16.4 | 16.6 | 21.3 | 21.3 |
| **Pinned inactive comm** | `leak_*_inf`，train 池被 pin 在 rollout（实测） | 4.89 | 4.74 | 0.00 | 0.00 |

在这个视角下，**冗余只有 `Pinned inactive comm` 一类**：VCommPool/Teardown 把它从 `4.9 → 0`，显存原样转化为 `Activation + KV cache`（`16.4 → 21.3 GiB`，`+4.9G`），这就是 `MaxBS 8→19`、`Waves 16→7` 的直接来源。Active comm 是 rollout 解码必需的通信池，四方案基本一致，不该算作浪费。`Activation + KV cache` 吸收了 KV quota 和未被 E2E 逐项测量的运行时开销（激活、CUDA Graph、真实 KV tensor），是用外部参考峰值反推的残差，不要把它 `16.4/21.3` 的绝对值当逐项实测。

**图 (b) Train HBM 用完全相同的四类划分**（自下而上）：`Weights+Opt (55.45, train_weights_opt_gib) → Active comm (4.9/4.7/4.7/4.9, train_active_comm_gib) → Activation (15.7/15.7/19.1/18.9, avail_act_gib) → Pinned inactive comm (3.6/3.6/0/0, leak_*_trn)`，柱顶约 `79.5 GiB`。这里被 pin 住的是 **rollout 侧 SymmEP/NCCL 池**（`leak_*_trn`），VCommPool 同样把它 `3.6 → 0`，转化进 train 激活池（`15.7 → 18.9 GiB`）。两图共享同一套图例，`Pinned inactive comm` 是两张图里唯一的冗余来源。

图 (a)/(b) 各只在 Weights 段内画一条 `//` 断线（从 0 跳到 50/45），绿色段保持连续以突出其增长。两图共享同一图例、同一颜色语义与**统一 y 轴刻度 `0/56/65/81.8`**（上限 83），训练态权重含 optimizer，仍归入同一 `Weights` 图例项。绘图区拉高让柱子更大，legend 四项排成一行并放大。不画 `0.70` 静态池上限线、95 GiB cap 或未计量斜线区。

---

## 4. 继续补齐其余 MoE 模型（`Qwen3-30B-A3B` / `GLM-4.5-Air` / `Qwen3.5-397B-A17B`）命令

在 Master（`29.191.137.55`）执行以下命令，跑完后会自动合并本目录已归档的 `Qwen3.5-122B-A10B` 与 `Qwen3-235B-A22B`，输出完整 4 模型汇总表：

```bash
REUSE_RAY=1 SCALE_MODELS="Qwen3-30B-A3B GLM-4.5-Air" NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master scale
```

---

## 5. 新增 100B+ 档位（`Qwen3.5-397B-A17B`）的结构化 profile

- **为什么不下载权重**：`WORKLOAD_PROFILES` 只按 HuggingFace 官方 `config.json` 的维度（层数/隐藏维/头数/专家数/top-k/`moe_intermediate_size`/`linear_*`）实例化同构的 BF16 合成层，因此不拉 `safetensors` 也能复现该模型精确的显存与通信足迹（`maybe_populate_from_safetensors` 在无权重目录时直接返回 0）。
- **精确结构**：`60L` 3:1 混合（`45` 层 Gated DeltaNet + `15` 层 Gated Full-Attn `hd=256`）、`H=4096`、`32Q/2KV`、`512` 路由专家 `Top-10`（`inter=1024`）+ `1` 个 Gated Shared Expert（`inter=1024`）= **`396.35B` 总参数 / `17.35B` 激活**（含 `27L/H=1152` 视觉塔的 HF 官方计数为 `403.40B`）。
- **并行拓扑**：Train `TP=16, PP=2, EP=32`（每 rank `23.1 GiB` 权重，ZeRO 分片优化器下 `60.0 GiB` 训练态 + `11.2 GiB` 激活池，走 `Selective(core_attn+moe_act)` = `+65%` 重计算）；Rollout `TP=16` × `2` 副本（单卡权重 `46.14 GiB` + `15.5 GiB` 工作区，`util=0.70` 下静态池剩余 `+4.9 GiB` 供 KV 与 DeltaNet SSM）。
- **上线前自检**（不需要 Ray、不启动任何 GPU 进程）：

```bash
python3 benchmarks/h20_32gpu/eval_e2e_slime_32gpu.py --dry-run --model-name Qwen3.5-397B-A17B \
  --num-nodes 4 --master-addr 127.0.0.1
python3 tests/test_profile_dryrun.py   # 批量校验 + HF 声明参数量一致性断言
```

---

## 6. S2（64K / TP2PP1EP32）breakdown 图

- 数据文件：`h20_e2e_compare_qwen3_5_122b_a10b_ctx65536_p128_4x8.jsonl`（从会话记录中恢复归档，四方案齐全，`max_resp_len=65536`、`gen_tokens_per_iter=41191443`）。
- 出图目录：`figures_ctx65536/`（与 32K 版 `figures/` 分开，避免覆盖）：
  ```bash
  python3 scripts/h20_32gpu/plot_h20_32gpu_breakdown_split.py \
    --jsonl results/h20_32gpu/h20_e2e_compare_qwen3_5_122b_a10b_ctx65536_p128_4x8.jsonl \
    --out-dir results/h20_32gpu/figures_ctx65536 --rollout-peak 81.77
  ```
- **峰值口径**：64K 没有独立 slime 瀑布流实测 rollout peak；沿用 32K 的 `81.77 GiB`。依据：`weights=56.86`、`mem_fraction_static=0.70` 不变，E2E 实测 KV quota 几乎相同（32K `3.44` vs 64K `3.40 GiB`），只是 `max_bs 8→4`、`waves 16→32`。`Activation+KV` 残差因此与 32K 版接近（`16.4/21.0/21.3/21.3`）。
- S2 四类实测：pinned-in-rollout `4.94/0.29/0/0`、active comm `3.59`、pinned-in-train `3.6/3.6/0/0`；train 激活池 `15.6/15.6/19.1/18.9 GiB`。
- 图 (c) x 轴改为自适应（S2 单轮 `99.0/98.9/76.1/55.2s`，32K 版上限 63s 会截断），右端预留 speedup 标注空间。

## 7. 红段拆分：双边 / 单边 buffer 各占多少

`Pinned inactive comm` 段按 JSONL 的 `leak_ep_*` / `leak_nccl_*` 拆成两个子段：

- **图 (a) 红段** = train 侧 buffer 被 pin 在 rollout：`leak_ep_inf` = **train DeepEP 双边 buffer**（`dispatch/combine`，NVLink+RDMA send/recv）+ `leak_nccl_inf` = train NCCL buffer。
- **图 (b) 红段** = rollout 侧 buffer 被 pin 在 train：`leak_ep_trn` = **rollout SymmEP 单边 buffer**（`vcommPool` 单边 RDMA WRITE）+ `leak_nccl_trn` = rollout NCCL buffer。

实测细分（GiB，`EP + NCCL`）：

| Setting | Scheme | (a) 双边 EP + NCCL | (b) 单边 EP + NCCL |
| :--- | :--- | :--- | :--- |
| S1 32K | No-Offload | 4.70 + 0.19 = 4.89 | 3.49 + 0.09 = 3.58 |
| S1 32K | Upstream 2.32 | 4.70 + 0.04 = 4.74 | 3.49 + 0.08 = 3.57 |
| S2 64K | No-Offload | 4.72 + 0.22 = 4.94 | 3.49 + 0.10 = 3.59 |
| S2 64K | Upstream 2.32 | 0.10 + 0.19 = 0.29 | 3.49 + 0.09 = 3.58 |
| 任意 | Teardown / VCommPool | 0 + 0 | 0 + 0 |

注意 **S2 的 Upstream 双边 buffer 只有 0.1 GiB**（S1 是 4.7 GiB）——NCCL 2.32 在 64K 下把这些 train EP buffer 基本释放了，是真实数据差异，不是 bug。图例去重后五项一行：`Weights / Active comm / Activation + KV cache / Pinned EP buffer / Pinned NCCL buffer`。
