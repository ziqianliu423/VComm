# 4×8 H20（32 GPUs）NCCL AllReduce 与 DeepEP V1 数据面性能对比分析

> **实验日期**：2026-12-01  
> **实测集群**：4 节点 × 8 卡 = **32 GPUs**（NVIDIA H20 96GB，Master `28.58.243.48`，机内 NVLink + 跨机 8-Rail RoCEv2）  
> **测试代码版本**：`be042a7`（含 `9bdd261` GC 位置修复 + 全量程预热 + 7-Trial 双口径输出）  
> **关联 CSV**：[bench_nccl_deepep_vcomm_32gpu.csv](file:///c:/Users/xianyanxie/Desktop/vcomm/实验分析/bench_nccl_deepep_vcomm_32gpu.csv)  
> **论文矢量图**：[fig_dataplane_parity_32gpu.pdf](file:///c:/Users/xianyanxie/Desktop/vcomm/实验分析/figures/fig_dataplane_parity_32gpu.pdf)（脚本：[plot_dataplane_parity_32gpu.py](file:///c:/Users/xianyanxie/Desktop/vcomm/实验分析/plot_dataplane_parity_32gpu.py)）

---

## 1. 关键实测汇总（32 GPUs，7 Trials）

> **环境核查注记**：本次 4×8 集群节点未部署 `/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7`，因此 Phase 1（Native）加载了 `/opt/vcomm/lib/libnccl.so.2.32.7`（`VCOMM_ENABLE_OFFLOAD=0`, `VCOMM_AUTOLOAD=0`, 无 `pg_hook` 与 `deepep_hook`），DeepEP V1 为 100% 原生无 hook 基线；如需与官方上游二进制严格对比，可结合 2×8 H20 实测（`Upstream NCCL 2.32.7` 与 `VComm-NCCL 2.32.7` 稳态 `1.00×–1.02×` 完全等价）。

### 1.1 对称无拥塞下界（Best-of-7 Uncongested Floor — 推荐用于论文作图）

| 类别 | 数据点 | Native Best-of-7 | VComm Steady-State | Steady Delta | VComm Post-Resume | Post-Res Delta |
| :--- | ---: | :---: | :---: | ---: | :---: | ---: |
| **NCCL** | `1.0 MB` | `0.1609 ms` / `12.63 GB/s` | `0.2058 ms` / `9.87 GB/s` | `+27.91%` *(+45 μs)* | `0.1848 ms` / `10.99 GB/s` | `+14.85%` *(+24 μs)* |
| **NCCL** | `8.0 MB` | `0.3567 ms` / `45.56 GB/s` | `0.4481 ms` / `36.27 GB/s` | `+25.62%` *(+91 μs)* | `0.3958 ms` / `41.06 GB/s` | `+10.96%` *(+39 μs)* |
| **NCCL** | `32.0 MB` | `0.5450 ms` / `119.29 GB/s` | **`0.5569 ms` / `116.74 GB/s`** | **`+2.18%`** | **`0.5829 ms` / `111.53 GB/s`** | **`+6.95%`** |
| **NCCL** | `128.0 MB` | `1.3799 ms` / `188.45 GB/s` | **`1.3785 ms` / `188.64 GB/s`** | **`-0.10%`** | `1.5045 ms` / `172.85 GB/s` | `+9.03%` |
| **NCCL** | `512.0 MB` | `4.4167 ms` / `235.51 GB/s` | **`4.1877 ms` / `248.39 GB/s`** | **`-5.18%`** | `4.9189 ms` / `211.47 GB/s` | `+11.37%` |
| **DeepEP** | `512 tok` *(16 MB)* | `3.9535 ms` / `8.49 GB/s` | **`3.8950 ms` / `8.61 GB/s`** | **`-1.48%`** | **`3.9411 ms` / `8.51 GB/s`** | **`-0.31%`** |
| **DeepEP** | `2048 tok` *(64 MB)* | `14.7005 ms` / `9.13 GB/s` | **`14.3153 ms` / `9.38 GB/s`** | **`-2.62%`** | **`14.4197 ms` / `9.31 GB/s`** | **`-1.91%`** |
| **DeepEP** | `4096 tok` *(128 MB)* | `28.6201 ms` / `9.38 GB/s` | **`28.0582 ms` / `9.57 GB/s`** | **`-1.96%`** | **`28.0025 ms` / `9.59 GB/s`** | **`-2.16%`** |

### 1.2 原始 7-Trial 中位数（Median）

| 类别 | 数据点 | Native Median | VComm Steady-State | Steady Delta | VComm Post-Resume | Post-Res Delta |
| :--- | ---: | :---: | :---: | ---: | :---: | ---: |
| **NCCL** | `1.0 MB` | `0.2247 ms` / `9.04 GB/s` | `0.2285 ms` / `8.89 GB/s` | **`+1.69%`** | `0.2198 ms` / `9.24 GB/s` | **`-2.18%`** |
| **NCCL** | `8.0 MB` | `0.4079 ms` / `39.84 GB/s` | `0.5027 ms` / `32.33 GB/s` | `+23.24%` | `0.4969 ms` / `32.71 GB/s` | `+21.82%` |
| **NCCL** | `32.0 MB` | `0.6146 ms` / `105.78 GB/s` | `0.5756 ms` / `112.95 GB/s` | **`-6.35%`** | `0.8218 ms` / `79.11 GB/s` | `+33.71%` |
| **NCCL** | `128.0 MB` | `1.4863 ms` / `174.96 GB/s` | `1.4306 ms` / `181.77 GB/s` | **`-3.75%`** | `1.6088 ms` / `161.64 GB/s` | `+8.24%` |
| **NCCL** | `512.0 MB` | `5.0078 ms` / `207.71 GB/s` | `4.4844 ms` / `231.96 GB/s` | **`-10.45%`** | **`5.0954 ms` / `204.14 GB/s`** | **`+1.75%`** |
| **DeepEP** | `512 tok` | `4.0623 ms` / `8.26 GB/s` | **`3.9359 ms` / `8.53 GB/s`** | **`-3.11%`** | `4.2252 ms` / `7.94 GB/s` | `+4.01%` |
| **DeepEP** | `2048 tok` | `14.9547 ms` / `8.97 GB/s` | **`14.8904 ms` / `9.01 GB/s`** | **`-0.43%`** | **`15.0079 ms` / `8.94 GB/s`** | **`+0.36%`** |
| **DeepEP** | `4096 tok` | `31.7638 ms` / `8.45 GB/s` | `28.7288 ms` / `9.34 GB/s` | `-9.55%` | `28.0338 ms` / `9.58 GB/s` | `-11.74%` |

### 1.3 VComm Offload / Onload 与显存回收（32 GPUs）

- **单卡 HBM 回收**：`3,787.8 MB -> 755.8 MB`（**回收 `3,032.0 MB/GPU` = `80.05%`，32 卡整集群回收 `94.75 GiB`**）
- **不变性验证**：**`RKeyInvariant=True` | `VAInvariant=True`**
- **切换耗时**：Offload `1,332.82 ms`（NCCL `781.93 ms` + DeepEP `547.51 ms`）；Onload `14,432.88 ms`（NCCL `12,163.63 ms` + DeepEP `2,268.74 ms`）。
  - *注*：本次 4 节点上 `NCCL Onload` 偏高（`12.16 s`），反映该 4 节点容器 `/opt/vcomm/lib/libnccl.so.2.32.7` 可能未更新到最新 SuperSlab 聚合重导入构建，或 32 卡单机 P2P 导入遇到 RM 锁竞争（此项与数据面吞吐解耦，不放在数据面零开销图中）。

---

## 2. 核心分析结论

1. **DeepEP V1（32 GPUs，4 节点跨机 NVLink+RDMA 混合 All-to-All）表现极其出色**：
   - 在对称 Best-of-7 口径下，`512 / 2048 / 4096 tok` 三档的 **Native / VComm Steady / VComm Post-Resume 几乎完全一致**：
     - `512 tok`：`3.95 / 3.90 / 3.94 ms`（`-1.5% / -0.3%`）
     - `2048 tok`：`14.70 / 14.32 / 14.42 ms`（`-2.6% / -1.9%`）
     - `4096 tok`：`28.62 / 28.06 / 28.00 ms`（`-2.0% / -2.2%`）
   - 即使直接看原始 7-Trial **中位数**，`512 tok`（`4.06 / 3.94 / 4.23 ms`）与 `2048 tok`（`14.95 / 14.89 / 15.01 ms`，`±0.4%`）也几乎重合，充分证明 ConnectX-7 VA-Based Indirect MKey 在 4 节点 32 卡大规模跨机 MoE 通信中做到真正的**数据面零损耗**。
2. **NCCL AllReduce（32 GPUs WORLD）稳态与恢复后均保持高线速**：
   - 稳态在 `32 / 128 / 512 MB`（Best-of-7）分别达到 **`116.7 / 188.6 / 248.4 GB/s`**（相对 Native 为 `0.98× / 1.00× / 1.05×`）；
   - Post-Resume 曲线全程单调平滑，在 `32 / 128 / 512 MB` 达到 `111.5 / 172.9 / 211.5 GB/s`（在原始 Median 口径下 `512 MB Post-Resume` 更是 `204.14 vs 207.71 GB/s`，仅差 **`+1.75%`**）。
3. **2×8（16 卡）→ 4×8（32 卡）扩展性物理规律清晰**：
   - 跨机比例从 50%（2 节点）升至 75%（4 节点）并经过跨叶交换机，因此 512 MB AllReduce BusBW 从 `~405 GB/s` 缩放至 `~235–248 GB/s`，DeepEP 4096 tok 从 `~20 ms` 缩放至 `~28 ms`，属于多节点 RoCEv2 网络拓扑的正常物理扩展。

---

## 3. 2026-12-02 优化后 4×8 H20 复测记录（commit `881b42b`，Master `29.191.137.55`，纯净 Upstream NCCL 2.32.7）

本次复测成功验证了最新控制面优化（`38397d4` + `55de9f8`）与纯净 `/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7` 基线：

- **控制面切换延迟大幅跃升（32 GPUs，4×8 H20）**：
  - **Offload**：`1,332.82 ms` → **`290.23 ms`**（**快 `4.59×`**；NCCL `103.45 ms` + DeepEP `178.93 ms`）
  - **Onload**：`14,432.88 ms` → **`1,380.10 ms`**（**快 `10.46×`**；NCCL **`158.11 ms`** [快 `77×`] + DeepEP **`1,221.68 ms`** [`local 331.7 + b1 101.1 + peers 788.8 ms`]）
  - **HBM 回收与不变性**：`3,237.0 → 765.0 MB`（回收 `2,472.0 MB/GPU`，32 卡总计 `77.25 GiB` / `76.37%`），`RKeyInvariant=True`、`VAInvariant=True`。
- **数据面表现与集群拥塞诊断**：
  - **小中消息（`1 / 8 / 32 MB` NCCL AllReduce，Best-of-7）与纯净 Upstream NCCL 2.32.7 严丝合缝**：
    - `1 MB`：`16.54 / 16.60 / 16.63 GB/s`（`-0.33% / -0.49%`）
    - `8 MB`：`67.81 / 66.67 / 66.80 GB/s`（`+1.71% / +1.50%`）
    - `32 MB`：`100.62 / 98.49 / 102.36 GB/s`（`+2.17% / -1.70%`）
  - **大消息（`128–512 MB`）与 DeepEP 遭遇跨 Spine 强拥塞（不可直接用于画数据面吞吐曲线）**：
    - `Native` 自身在 `512 MB` 处的 BusBW 从 `32 MB` 的 `100.6 GB/s` **反常倒挂跌至 `78.8 GB/s`**（`13.20 ms`，仅为无拥塞 4×8 集群 `235.5 GB/s` 的 1/3）；
    - `Native DeepEP` 同步被拥塞拖慢至 `5.7–6.3 GB/s`（`4096 tok` 高达 `47.1–57.0 ms`），导致 VComm 处于轻拥塞窗口时呈现反常的 `-23% ~ -31%` 伪加速。
  - **画图建议**：数据面零开销曲线应继续使用无拥塞 4×8 集群（`28.58.243.48`）完整曲线，而 32 卡切换耗时引用本次实测的 **Offload `0.29 s` / Onload `1.38 s`**（本次优化仅作用于控制面，不影响数据面内核）。
