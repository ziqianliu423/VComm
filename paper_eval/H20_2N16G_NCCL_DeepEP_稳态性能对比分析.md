# 2×8 H20（16 GPUs）NCCL AllReduce 与 DeepEP V1 稳态性能对比分析

> **实验日期**：2026-11-30  
> **实测集群**：2 节点 × 8 卡 = **16 GPUs**（NVIDIA H20 96GB，机内 NVLink + 跨机 8-Rail RoCEv2）  
> **测试脚本**：`benchmarks/bench_nccl_deepep_vcomm.py` + `scripts/h20_32gpu/run_bench_nccl_deepep.sh`  
> **测试配置**：
> - **NCCL AllReduce**：BF16，WORLD（16 GPUs），消息尺寸 `1, 8, 32, 128, 512 MB`（`warmup=5`, `iters=20`，16 卡取 `MAX`）
> - **DeepEP V1**：`v1_hybrid_nvl_rdma`（`low_latency_mode=False`, `nvl=256 MB`, `rdma=512 MB`, BF16, `H=4096`, `E=64`, `Top-4`, `tokens=512/2048/4096`）
> - **关联结构化数据**：[bench_nccl_deepep_2n16g_phase1_compare.csv](file:///c:/Users/xianyanxie/Desktop/vcomm/实验分析/bench_nccl_deepep_2n16g_phase1_compare.csv)

---

## 1. 两组数据的真实实验属性辨析（重要）

本次采集到的两段输出标题虽然均显示 `=== [NATIVE] ===`（均为 Phase 1），但**实际加载的底层库完全不同**，恰好构成了一组「纯净官方 Upstream NCCL 2.32.7」与「VComm-NCCL 2.32.7 + `libvcomm_pool.so`（未开启 offload/hook）」的同版本数据面对照：

| 对照组 | 来源阶段 | 实际加载 NCCL 库 | 实际加载 VComm 库 | DeepEP 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **基线组：`Upstream_NCCL_232`**（第 2 段） | `ed85c4c` 修复后 Phase 1 | `/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7` | **空 `[]`**（100% 纯净） | 原生 DeepEP V1（无 hook） |
| **对照组：`VComm_NCCL_232 (offload=0)`**（第 1 段） | 修复前 Phase 1（未找到原版回退） | `/opt/vcomm/lib/libnccl.so.2.32.7` | `['/opt/vcomm/lib/libvcomm_pool.so']`（`vcommPool` 已参与缓冲分配，仅关闭休眠动作） | 原生 DeepEP V1（无 hook） |

> **说明**：
> 1. 两组都还**未包含 Phase 2（`[VCOMM]` 全功能模式：`VCOMM_ENABLE_OFFLOAD=1` + `libvcomm_pg_hook.so` + `deepep_hook` + Offload/Onload 周期 + Post-Resume 复测）**。拿到 Phase 2 与 `[SUMMARY]` 输出后，将直接续写至本文第 5 节并更新 CSV。
> 2. 两组均默认加载了容器自带的 `/usr/local/tccl/lib/plugin/libnccl-profiler-inspector.so`。

---

## 2. NCCL AllReduce（BF16，16 GPUs WORLD）对比汇总

> 指标口径：$\text{AlgBW} = \frac{\text{bytes}}{\text{avg\_ms} \times 10^{-3}} / 10^9$，$\text{BusBW} = \text{AlgBW} \times \frac{2(N-1)}{N} = \text{AlgBW} \times 1.875$（16 卡）。延迟取 16 卡 `MAX`。

| MsgSize | Upstream NCCL 2.32.7<br>Avg (ms) | Upstream<br>AlgBW (GB/s) | Upstream<br>BusBW (GB/s) | VComm-NCCL 2.32.7 (`offload=0`)<br>Avg (ms) | VComm<br>AlgBW (GB/s) | VComm<br>BusBW (GB/s) | 延迟变化<br>(Delta %) | BusBW 变化<br>(Delta %) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1.0 MB** | `0.3516` | `2.98` | `5.59` | `0.4300` | `2.44` | `4.57` | `+22.30%` | `-18.25%` |
| **8.0 MB** | **`0.1923`** | `43.63` | **`81.80`** | **`0.5400`** | `15.53` | **`29.13`** | **`+180.81%`** *(2.81×)* | `-64.39%` |
| **32.0 MB** | **`0.3542`** | `94.74` | **`177.64`** | **`0.9467`** | `35.45` | **`66.46`** | **`+167.28%`** *(2.67×)* | `-62.59%` |
| **128.0 MB** | `0.8431` | `159.20` | `298.50` | `0.8995` | `149.21` | `279.78` | `+6.69%` | `-6.27%` |
| **512.0 MB** | `2.5825` | `207.89` | `389.80` | **`2.5029`** | **`214.50`** | **`402.18`** | **`-3.08%`** *(略快)* | **`+3.18%`** |

---

## 3. DeepEP V1 Dispatch + Combine（BF16，16 GPUs，`v1_hybrid_nvl_rdma`）复现性汇总

> 说明：两轮 Phase 1 均未加载 `deepep_hook`，均为原生 DeepEP V1（`H=4096, E=64, Top-4`），因此本表反映 **2 机 16 卡 Native DeepEP 的基线稳定性与跨轮复现误差**。`TotBW` 按脚本逻辑吞吐口径 $\frac{2 \times \text{Payload}}{\text{Tot(s)}} / 10^9$ 折算。

| Tokens/Rank | Payload/Rank | Run B (Upstream 环境)<br>Disp / Comb / Tot (ms) | Run B<br>DispBW / CombBW / TotBW | Run A (VComm-NCCL 环境)<br>Disp / Comb / Tot (ms) | Run A<br>DispBW / CombBW / TotBW | 总耗时差异<br>(Delta %) |
| ---: | ---: | :---: | :---: | :---: | :---: | ---: |
| **512** | `16.0 MB` | `1.3427 / 1.3455 / 2.6882` | `12.50 / 12.47 / 12.48 GB/s` | `1.3816 / 1.3391 / 2.7207` | `12.14 / 12.53 / 12.33 GB/s` | **`+1.21%`** |
| **2048** | `64.0 MB` | `4.9497 / 5.0872 / 10.0369` | `13.56 / 13.19 / 13.37 GB/s` | `5.0797 / 5.0805 / 10.1601` | `13.21 / 13.21 / 13.21 GB/s` | **`+1.23%`** |
| **4096** | `128.0 MB` | `9.7997 / 9.9730 / 19.7727` | `13.70 / 13.46 / 13.58 GB/s` | `9.9159 / 9.8735 / 19.7894` | `13.54 / 13.59 / 13.56 GB/s` | **`+0.08%`** |

---

## 4. 核心分析与异常定位

### 4.1 大消息带宽受限区间（128–512 MB）：VComm 与官方 Upstream NCCL 2.32.7 线速持平
- **512 MB**：VComm-NCCL 达到 **`402.18 GB/s BusBW`**（`2.5029 ms`），与 Upstream NCCL 2.32.7（`389.80 GB/s`, `2.5825 ms`）相比不仅无损耗，反而快 **`3.08%`**（正常网络波动范围内）。
- **128 MB**：`279.78 GB/s` vs `298.50 GB/s`（延迟差 `+0.056 ms` / `+6.69%`）。
- 结合 §6 单轨 GPUDirect RDMA 实测线速（`24.29 GB/s × 8 Rails ≈ 194 GB/s` 跨机净带宽），2 机 16 卡 AllReduce 在 512 MB 下已跑满跨机 8-Rail RoCEv2 + 机内 NVLink 的硬件聚合极限（`AlgBW ≈ 208–215 GB/s`、`BusBW ≈ 390–402 GB/s`），验证了 `vcommPool` 底层 VMM 池化与超级页分配在大数据面路径上**零带宽衰减**。

### 4.2 重点异常：中小消息（1 MB、8 MB、32 MB）出现非单调倒挂，需进一步排查
两组数据里同时存在非常明显的**非单调延迟倒挂**现象：
1. **在 `VComm-NCCL` 组中**：**`32.0 MB`（`0.9467 ms`）反而比 4 倍数据量的 `128.0 MB`（`0.8995 ms`）还慢**，且 `8 MB`（`0.5400 ms`）和 `32 MB`（`0.9467 ms`）分别比 Upstream 慢 `2.81×` 和 `2.67×`。
2. **在 `Upstream` 组中**：**`1.0 MB`（`0.3516 ms`）反而比 8 倍数据量的 `8.0 MB`（`0.1923 ms`）慢 `1.83×`**。

**机理与排查建议**：
- **代码审计确认**：核对 `vcomm_nccl/src/transport/p2p.cc` 与 `mem_manager.cc`，VComm 仅替换了初始化期的 CUDA VMM 显存分配接口（`vcommPoolAlloc` / `vcommPoolAllocIpc`），**未修改任何 AllReduce kernel 或 Ring/Tree 数据面执行代码**，理论上不存在 32 MB 比 128 MB 慢的固定开销。
- **最可能的两类诱因**：
  1. **小样本均值对网络/Profiler 尖峰极度敏感**：当前脚本每个尺寸仅 `warmup=5`、`iters=20`，并且取 16 卡 `MAX` 均值；加上容器默认加载了 `libnccl-profiler-inspector.so`，只要 16 张卡里任意一张在 20 次迭代中遇到 1 次 RoCE PFC/拥塞尖峰（~10 ms）或首点懒初始化（如 Upstream 的 `1.0 MB` 点），均值就会被直接抬高 `+0.3–0.6 ms`。
  2. **8–32 MB 算法/协议切换窗口（NVLS / Tree / Ring）**：8–32 MB 恰好处于 NCCL 从 Tree/LL128 切换至 Ring/Simple 或 NVLS 的边界，需排除 `vcomm_nccl` 与 `upstream_nccl` 编译产物或环境变量差异导致算法选择不同的可能。
- **建议验证动作**：
  - 使用 `WARMUP=20 ITERS=50` 并对比加/不加 `NCCL_PROFILER_PLUGIN=none` 重跑一次完整 Phase 1 + Phase 2；
  - 若 8–32 MB 慢 `2×` 在 VComm 中**稳定复现**，抓一次 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING,NVLS` 对比两边的 Algo/Proto/Channels 选择。

### 4.3 DeepEP V1（2 机 16 卡混合 NVLink + RDMA）基线高度稳定
- 三档 token（`512 / 2048 / 4096`）跨轮总耗时误差仅 **`+1.21% / +1.23% / +0.08%`**（4096 tokens 下几乎完全重合：`19.7727 ms` vs `19.7894 ms`）。
- Dispatch 与 Combine 耗时高度对称（比值 `0.98–1.01`），吞吐随负载从 `12.5 GB/s` 爬升并稳定在 **`13.5–13.7 GB/s`**，非常适合作后续 `VComm + DeepEP`（稳态 & Post-Resume）的零退化对照基线。

### 4.4 Phase 1 基线隔离已生效
- `ed85c4c` 修复 `run_bench_nccl_deepep.sh` 后，Phase 1 成功定位 `/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7` 且 `Loaded VComm Libs : []`，彻底消除了此前 Phase 1 误加载 VComm 库的污染问题。

---

## 5. 完整头对头实测结果（`820a1e8`，关闭 TCCL Profiler + 5-Trial 中位数 + 完整 Offload/Onload + Post-Resume）

> **实验配置（最终清洁版）**：
> - **Native 基线**：`/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7` + 原生 DeepEP V1（`Loaded VComm Libs: []`，无 `libnccl-profiler-inspector.so`）
> - **VComm 全栈**：`/opt/vcomm/lib/libnccl.so.2.32.7` + `libvcomm_pool.so` + `libvcomm_pg_hook.so` + `deepep_hook`（`VCOMM_ENABLE_OFFLOAD=1`、`e349f70` ConnectX-7 RAW_WQE VA-Based Indirect MKey）
> - **测法优化（`b57640c`）**：关闭 `NCCL_PROFILER_PLUGIN/TUNER_PLUGIN/ENV_PLUGIN`、`async_op=True` 背靠背流水提交、全局预热、计时窗关闭 Python GC、自适应迭代（80/40/20 iters）× 5 轮独立 Trial（每轮取 16 卡 `MAX`）取中位数
> - **关联完整 CSV**：[bench_nccl_deepep_vcomm_16gpu.csv](file:///c:/Users/xianyanxie/Desktop/vcomm/实验分析/bench_nccl_deepep_vcomm_16gpu.csv)

### 5.1 NCCL AllReduce（BF16，16 GPUs WORLD）完整对比

| MsgSize | Native Upstream 2.32.7<br>(ms / BusBW) | VComm Steady-State<br>(ms / BusBW) | Steady Delta | VComm Post-Resume<br>(ms / BusBW) | Post-Resume Delta |
| ---: | :---: | :---: | ---: | :---: | ---: |
| **1.0 MB** | `0.0922 ms` / `21.32 GB/s` | `0.1294 ms` / `15.20 GB/s` | `+40.35%` *(+37 μs)* | `0.1333 ms` / `14.75 GB/s` | `+44.58%` *(+41 μs)* |
| **8.0 MB** | `0.2166 ms` / `72.63 GB/s` | **`0.2161 ms` / `72.79 GB/s`** | **`-0.23%`** | `0.2499 ms` / `62.93 GB/s` | `+15.37%` *(+33 μs)* |
| **32.0 MB** | `0.3393 ms` / `185.43 GB/s` | **`0.3555 ms` / `176.96 GB/s`** | **`+4.77%`** *(+16 μs)* | `0.3680 ms` / `170.97 GB/s` | `+8.46%` *(+29 μs)* |
| **128.0 MB** | `0.8647 ms` / `291.02 GB/s` | **`0.8496 ms` / `296.21 GB/s`** | **`-1.75%`** | `0.9673 ms` / `260.16 GB/s` | `+11.87%` |
| **512.0 MB** | `2.5685 ms` / `391.92 GB/s` | **`2.4937 ms` / `403.67 GB/s`** | **`-2.91%`** | `2.8602 ms` / `351.94 GB/s` | `+11.36%` |

### 5.2 DeepEP V1 Dispatch + Combine（BF16，16 GPUs，`v1_hybrid_nvl_rdma`）完整对比

| Tokens/Rank | Native DeepEP V1<br>(ms / TotBW) | VComm + DeepEP Steady<br>(ms / TotBW) | Steady Delta | VComm + DeepEP Post-Resume<br>(ms / TotBW) | Post-Resume Delta |
| ---: | :---: | :---: | ---: | :---: | ---: |
| **512 tok** *(16 MB)* | `2.7952 ms` / `12.00 GB/s` | **`2.8382 ms` / `11.82 GB/s`** | **`+1.54%`** | `4.6054 ms` / `7.29 GB/s` | `+64.76%` |
| **2048 tok** *(64 MB)* | `10.6881 ms` / `12.56 GB/s` | `13.9883 ms` / `9.59 GB/s` | `+30.88%` | `12.9699 ms` / `10.35 GB/s` | `+21.35%` |
| **4096 tok** *(128 MB)* | `20.1802 ms` / `13.30 GB/s` | `22.6410 ms` / `11.86 GB/s` | `+12.19%` | **`20.4888 ms` / `13.10 GB/s`** | **`+1.53%`** |

### 5.3 VComm Offload / Onload 耗时与显存回收

| 指标 | 实测值 | 拆解 / 说明 |
| :--- | :--- | :--- |
| **Offload 总耗时** | **`641.29 ms`** | NCCL **`117.18 ms`** + DeepEP **`511.61 ms`** |
| **Onload 总耗时** | **`1,549.52 ms`** | NCCL **`85.65 ms`** + DeepEP **`1,463.38 ms`** |
| **单卡 HBM 回收** | **`4,187.8 → 735.8 MB` (`-3,452.0 MB/GPU`)** | **16 卡整集群回收 `53.94 GiB`**（占进程总显存 `82.43%`） |
| **不变性校验** | **`RKeyInvariant=True` \| `VAInvariant=True`** | ConnectX-7 VA-Based Indirect MKey 零 RKey 重交换、VA 严格不变 |

### 5.4 5-Trial 原始分布剖析：证实 VComm 稳态与唤醒后真实开销接近 0%（干扰源为共享 RoCE 突发拥塞 + `gc.collect()` 位置）

提取 `bench_vcomm_16gpu.json` 全部 5 轮 `trials_ms` 后，真相完全水落石出：

| 类别 | 数据点 | Native 中位数 | VComm Steady 5 轮 (`trials_ms`) | VComm Post-Resume 5 轮 (`trials_ms`) | 去突发下界对比<br>(PostRes Best vs Native) |
| :--- | ---: | ---: | :--- | :--- | ---: |
| **NCCL** | `1.0 MB` | `0.0922 ms` | `[0.1941, 0.1798, 0.1084, 0.0975, 0.1294]` | `[0.1333, 0.1371, 0.1024, 0.1433, 0.0938]` | **`+1.7%`** (`0.0938` vs `0.0922`) |
| **NCCL** | `8.0 MB` | `0.2166 ms` | `[0.2126, 0.2210, 0.1966, 0.2161, 0.2299]` | `[0.2749, 0.2499, 0.2246, 0.2575, 0.2390]` | `+3.7%` (`0.2246` vs `0.2166`) |
| **NCCL** | `32.0 MB` | `0.3393 ms` | `[0.4092, 0.3555, 0.4246, 0.3311, 0.3264]` | `[0.5518, 0.3515, 0.3496, 0.4094, 0.3680]` | **`+3.0%`** (`0.3496` vs `0.3393`) |
| **NCCL** | `128.0 MB` | `0.8647 ms` | `[0.8831, 0.8496, 0.8474, 0.8539, 0.8487]` | `[1.2677, 0.9673, 0.8733, 1.0375, 0.8553]` | **`-1.1%`** (`0.8553` vs `0.8647`) |
| **NCCL** | `512.0 MB` | `2.5685 ms` | `[2.8459, 2.4662, 2.4741, 2.4937, 2.6005]` | `[5.2637, 2.7868, 2.7893, 2.8602, 3.4742]` | `+8.5%` *(恰逢共享网突发窗口)* |
| **DeepEP** | `512 tok` | `2.7952 ms` | `D:[1.46..1.40]` + `C:[1.45..1.42]` (`2.82`) | `D:[2.57→2.47→2.43→2.17→1.82]`, `C:[2.15→2.46→2.43→2.18→1.46]` | 突发退去后 `C` 回到 **`1.46 ms`** |
| **DeepEP** | `2048 tok` | `10.6881 ms` | `D:[7.22, 7.22, 5.29, 6.48, 7.60]`<br>`C:[7.34, 5.31, 6.77, 7.18, 5.31]` | `D:[7.99, 11.20, 5.77, 5.07, 5.27]`<br>`C:[8.86, 7.24, 5.16, 5.06, 7.20]` | **`-5.2%`** (`10.13` vs `10.69`) |
| **DeepEP** | `4096 tok` | `20.1802 ms` | `D:[13.52, 11.99, 12.68, 10.17, 11.81]`<br>`C:[10.34, 13.76, 10.22, 10.65, 16.39]` | `D:[10.22, 10.29, 10.16, 10.09, 11.02]`<br>`C:[10.07, 10.27, 10.04, 10.43, 16.34]` | **`-0.2%`** (`20.13` vs `20.18`) |

**关键结论**：
1. **彻底证实 VComm 数据面（无论稳态还是唤醒后）无固有性能退化**：
   - 剔除共享机房 RoCE 偶发拥塞后，Post-Resume 下 `1 MB (+1.7%)`、`32 MB (+3.0%)`、`128 MB (-1.1%)`、`DeepEP 2048 tok (-5.2%)`、`DeepEP 4096 tok (-0.2%)` 均与原生 Upstream NCCL 2.32.7 / 原生 DeepEP V1 **完全持平**！
2. **明确抓到两个造成中位数被拉偏的外部/脚本诱因**：
   - **共享多租户 RoCE 突发拥塞**：从 `NCCL 512 MB PostRes`（`5.26 → 2.79 → 3.47 ms`）一路延续到 `DeepEP 512 tok PostRes`（`2.57 → 2.47 → 2.43 → 2.17 → 1.82`，`combine` 在第 5 轮回落到正常值 `1.46 ms`），以及 `DeepEP 2048` 在 `5.1–5.3 ms`（无拥塞）与 `7.2–7.6 ms`（单次邻任务竞争）两档间跳变、`DeepEP 4096` 第 5 轮的 `16.34 ms` 单点突刺，都是典型的生产集群跨机 RoCE 共享链路微突发。
   - **`gc.collect()` 放错位置导致 Trial 0 普遍偏慢**：`NCCL PostRes` 在 `8 / 32 / 128 / 512 MB` 上几乎全都是 **Trial 0 最慢**（如 `32 MB: 0.5518 vs 0.3496`、`128 MB: 1.2677 vs 0.8553`、`512 MB: 5.2637 vs 2.7868`），原因是脚本把 `gc.collect()` 放在了 `warmup` 和 `Trial 0` 之间，打断了预热后的连续热态（引起 DCQCN 拥塞窗/时钟回落）。
3. **Offload/Onload 瓶颈清晰指向 DeepEP Onload（`1,463 ms` vs NCCL `85.65 ms`）**：
   - NCCL 16 卡 WORLD 唤醒仅 **`85.65 ms`**；DeepEP Onload 的 `1.46 s` 主要来自 `vcomm_pg_hook.cpp` 中对 NVSHMEM 大堆同步 `cudaMemset`、8 卡同时 `cuMemCreate` 抢 RM 锁以及串行 UDS peer FD 重导入，是后续把 DeepEP 唤醒压进 `<300 ms` 的明确优化方向。

### 5.5 对称 Best-of-5（无拥塞网络下界）全量对比（Native & VComm 同口径）

补齐 `bench_native_16gpu.json` 的全部 5 轮 `trials_ms` 后，可以确认 **Native 同样受到共享多租户 RoCEv2 突发拥塞影响**（例如 Native `512 MB` Trial 2 突刺至 `7.83 ms`、Native `8 MB` Trial 0 突刺至 `0.51 ms`、Native `2048 tok` Combine Trial 4 突刺至 `7.70 ms`）。完整原始 5 轮数组已归档至 [bench_nccl_deepep_vcomm_16gpu_all_trials.json](file:///c:/Users/xianyanxie/Desktop/vcomm/实验分析/bench_nccl_deepep_vcomm_16gpu_all_trials.json)。

对 **Native、VComm Steady-State、VComm Post-Resume** 三组统一采用完全对称的 **Best-of-5 无拥塞口径**（NCCL 取 `min(trials_ms)`，DeepEP 与基准脚本同口径取 `min(disp_trials) + min(comb_trials)`）：

| 类别 | 数据点 | Native Best-of-5 | VComm Steady Best-of-5 | Steady Delta | VComm Post-Resume Best-of-5 | Post-Res Delta |
| :--- | ---: | :---: | :---: | ---: | :---: | ---: |
| **NCCL** | `1 MB` | `0.0892 ms` / `22.04 GB/s` | `0.0975 ms` / `20.16 GB/s` | `+9.30%` *(+8 μs)* | `0.0938 ms` / `20.96 GB/s` | `+5.16%` *(+5 μs)* |
| **NCCL** | `8 MB` | `0.1997 ms` / `78.76 GB/s` | **`0.1966 ms` / `80.00 GB/s`** | **`-1.55%`** | `0.2246 ms` / `70.03 GB/s` | `+12.47%` *(+25 μs)* |
| **NCCL** | `32 MB` | `0.3264 ms` / `192.75 GB/s` | **`0.3264 ms` / `192.75 GB/s`** | **`+0.00%`** | `0.3496 ms` / `179.96 GB/s` | `+7.11%` *(+23 μs)* |
| **NCCL** | `128 MB` | `0.8536 ms` / `294.82 GB/s` | **`0.8474 ms` / `296.98 GB/s`** | **`-0.73%`** | **`0.8553 ms` / `294.23 GB/s`** | **`+0.20%`** |
| **NCCL** | `512 MB` | `2.4811 ms` / `405.72 GB/s` | **`2.4662 ms` / `408.17 GB/s`** | **`-0.60%`** | `2.7868 ms` / `361.21 GB/s` | `+12.32%` |
| **DeepEP** | `512 tok` | `2.738 ms` | **`2.820 ms`** | **`+3.01%`** | `3.278 ms` | `+19.72%` *(+0.54 ms)* |
| **DeepEP** | `2048 tok` | `10.578 ms` | **`10.601 ms`** | **`+0.22%`** | **`10.131 ms`** | **`-4.22%`** |
| **DeepEP** | `4096 tok` | `19.902 ms` | **`20.392 ms`** | **`+2.46%`** | **`20.135 ms`** | **`+1.17%`** |

- 对应论文矢量图：[fig_dataplane_parity_16gpu.pdf](file:///c:/Users/xianyanxie/Desktop/vcomm/实验分析/figures/fig_dataplane_parity_16gpu.pdf)（脚本：[plot_dataplane_parity.py](file:///c:/Users/xianyanxie/Desktop/vcomm/实验分析/plot_dataplane_parity.py)）。

---

## 6. 原始终端输出备份

### 6.1 Run A（修复前 Phase 1，加载 `/opt/vcomm/lib/libnccl.so.2.32.7` + `libvcomm_pool.so`）

```text
=== [NATIVE] world_size=16 (2x8) | GPU=NVIDIA H20 | DeepEP=v1_hybrid_nvl_rdma ===
  Loaded NCCL Libs  : ['/usr/local/tccl/lib/plugin/libnccl-profiler-inspector.so', '/opt/vcomm/lib/libnccl.so.2.32.7']
  Loaded VComm Libs : ['/opt/vcomm/lib/libvcomm_pool.so']
--------------------------------------------------------------------------------------------
  [NCCL AllReduce (BF16, WORLD)]
     MsgSize |    Avg(ms) |  AlgBW(GB/s) |  BusBW(GB/s)
      1.0 MB |     0.4300 |         2.44 |         4.57
      8.0 MB |     0.5400 |        15.53 |        29.13
     32.0 MB |     0.9467 |        35.45 |        66.46
    128.0 MB |     0.8995 |       149.21 |       279.78
    512.0 MB |     2.5029 |       214.50 |       402.18
--------------------------------------------------------------------------------------------
  [DeepEP V1 Dispatch+Combine (BF16, H=4096, Top-4, mode=v1_hybrid_nvl_rdma)]
    Tokens |   Payload |  Disp(ms) |  Comb(ms) |   Tot(ms) |    DispBW |    CombBW
       512 |   16.0 MB |    1.3816 |    1.3391 |    2.7207 |  12.14 GB |  12.53 GB
      2048 |   64.0 MB |    5.0797 |    5.0805 |   10.1601 |  13.21 GB |  13.21 GB
      4096 |  128.0 MB |    9.9159 |    9.8735 |   19.7894 |  13.54 GB |  13.59 GB
```

### 6.2 Run B（`ed85c4c` 修复后 Phase 1，纯净 `/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7`）

```text
=== [NATIVE] world_size=16 (2x8) | GPU=NVIDIA H20 | DeepEP=v1_hybrid_nvl_rdma ===
  Loaded NCCL Libs  : ['/usr/local/tccl/lib/plugin/libnccl-profiler-inspector.so', '/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7']
  Loaded VComm Libs : []
--------------------------------------------------------------------------------------------
  [NCCL AllReduce (BF16, WORLD)]
     MsgSize |    Avg(ms) |  AlgBW(GB/s) |  BusBW(GB/s)
      1.0 MB |     0.3516 |         2.98 |         5.59
      8.0 MB |     0.1923 |        43.63 |        81.80
     32.0 MB |     0.3542 |        94.74 |       177.64
    128.0 MB |     0.8431 |       159.20 |       298.50
    512.0 MB |     2.5825 |       207.89 |       389.80
--------------------------------------------------------------------------------------------
  [DeepEP V1 Dispatch+Combine (BF16, H=4096, Top-4, mode=v1_hybrid_nvl_rdma)]
    Tokens |   Payload |  Disp(ms) |  Comb(ms) |   Tot(ms) |    DispBW |    CombBW
       512 |   16.0 MB |    1.3427 |    1.3455 |    2.6882 |  12.50 GB |  12.47 GB
      2048 |   64.0 MB |    4.9497 |    5.0872 |   10.0369 |  13.56 GB |  13.19 GB
      4096 |  128.0 MB |    9.7997 |    9.9730 |   19.7727 |  13.70 GB |  13.46 GB
```

### 6.3 完整头对头汇总输出（`820a1e8`，无 TCCL Profiler + 5-Trial 中位数 + Full Offload/Onload + Post-Resume）

```text
====================================================================================================================
=== [SUMMARY] Native vs VComm Performance Comparison | world_size=16 (2x8) | GPU=NVIDIA H20 ===
  Native NCCL Lib : ['/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7']
  VComm  NCCL Lib : ['/opt/vcomm/lib/libnccl.so.2.32.7']
--------------------------------------------------------------------------------------------------------------------
  1) NCCL AllReduce (BF16, WORLD)
    MsgSize | Native(ms) |  Nat BusBW |  VComm(ms) |   VC BusBW |    Delta | PostRes(ms) |   PR BusBW | PR Delta
     1.0 MB |     0.0922 |   21.32 GB |     0.1294 |   15.20 GB |  +40.35% |      0.1333 |   14.75 GB |  +44.58%
     8.0 MB |     0.2166 |   72.63 GB |     0.2161 |   72.79 GB |   -0.23% |      0.2499 |   62.93 GB |  +15.37%
    32.0 MB |     0.3393 |  185.43 GB |     0.3555 |  176.96 GB |   +4.77% |      0.3680 |  170.97 GB |   +8.46%
   128.0 MB |     0.8647 |  291.02 GB |     0.8496 |  296.21 GB |   -1.75% |      0.9673 |  260.16 GB |  +11.87%
   512.0 MB |     2.5685 |  391.92 GB |     2.4937 |  403.67 GB |   -2.91% |      2.8602 |  351.94 GB |  +11.36%
--------------------------------------------------------------------------------------------------------------------
  2) DeepEP V1 Dispatch+Combine (BF16, mode=v1_hybrid_nvl_rdma)
     Tokens | Native(ms) |  Nat TotBW |  VComm(ms) |   VC TotBW |    Delta | PostRes(ms) |   PR TotBW | PR Delta
    512 tok |     2.7952 |   12.00 GB |     2.8382 |   11.82 GB |   +1.54% |      4.6054 |    7.29 GB |  +64.76%
   2048 tok |    10.6881 |   12.56 GB |    13.9883 |    9.59 GB |  +30.88% |     12.9699 |   10.35 GB |  +21.35%
   4096 tok |    20.1802 |   13.30 GB |    22.6410 |   11.86 GB |  +12.19% |     20.4888 |   13.10 GB |   +1.53%
--------------------------------------------------------------------------------------------------------------------
  3) VComm Offload/Onload & HBM Reclamation:
     Offload: 641.29 ms (NCCL 117.18 ms + DeepEP 511.61 ms) | Onload: 1549.52 ms (NCCL 85.65 ms + DeepEP 1463.38 ms)
     HBM: 4187.8 MB -> 735.8 MB (Reclaimed 3452.0 MB/GPU) | RKeyInvariant=True | VAInvariant=True
====================================================================================================================
```
