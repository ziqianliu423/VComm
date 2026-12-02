# 4×8 H20 (32-GPU) 共置 RL 实验运行指南与完整上下文交接文档

> **用途说明**：本文档汇总了当前 **4×8 = 32 张 NVIDIA H20** 集群环境状态、实验决策、两套共置 RL 实验的一键运行与续跑命令、已产出的实测结果明细、画图脚本及关键工程排障记录。切换本地电脑或开启新会话时，直接阅读本文档即可无缝接续全部工作。

---

## 1. 远端集群拓扑与预装状态（服务器保持不变，开箱即用）

### 1.1 硬件与节点列表（4×8 = 32 GPUs）
- **GPU**：`NVIDIA H20` × 32（8 卡/节点，单卡物理可用显存 `95.00 GiB` / `97,285 MiB`，NVLink 全互联，`CUDA 12.9`，`Driver 535.161.08`）
- **RDMA 网络**：ConnectX-7 RoCEv2 多口聚合 `mlx5_bond_*`（`NCCL_IB_GID_INDEX=3`）
- **节点角色与 IP**：
  - **Master (`Node 0`)**：`29.191.137.55`
  - **Worker 1 (`Node 1`)**：`29.191.138.209`
  - **Worker 2 (`Node 2`)**：`29.181.208.29`
  - **Worker 3 (`Node 3`)**：`29.181.210.158`
- **远端仓库路径**：`/root/workspace/VComm`（远端 `origin/main`：`https://github.com/ziqianliu423/VComm.git`）
- **远端结果与日志目录**：`/root/workspace/vcomm_eval_out/results/` 与 `/root/workspace/vcomm_eval_out/logs/`

### 1.2 4 台节点已完成构建落盘的运行时组件（无需重编）
1. **VComm 主安装目录 `/opt/vcomm`**：
   - `/opt/vcomm/lib/libvcomm_pool.so`（统一 GPU VMM + ConnectX-7 Indirect MKey 通信池）
   - `/opt/vcomm/lib/libnccl.so.2.32.7`（VComm-NCCL 2.32.7）
   - `/opt/vcomm/lib/libvcomm_pg_hook.so`（PyTorch `ProcessGroupNCCL` + `DeepEP` V1/V2 零侵入拦截器）
   - `/opt/vcomm/lib/libvcomm_hostname_shim.so`（解决腾讯云容器主机名同为 `TENCENT64` 触发跨机 NVSHMEM IPC 误判）
2. **官方原版 NCCL Baseline 缓存**：
   - `/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7`（未修改的 NVIDIA 官方 `v2.32.7` 源码编译产物，供 `Upstream_NCCL_232` 与 `Full_Teardown` 使用）
3. **双后端 `DeepEP` 与 `THUDM/slime`**：
   - `deep_ep`（`/root/workspace/DeepEP-dual-a56d615`，已针对 H20 `sm_90` 编译，同时支持 V1 `Buffer` NVSHMEM IBGDA 与 V2 `ElasticBuffer`）
   - `THUDM/slime`（已通过 `00_slime.pth` 注册并挂载 `vcomm.slime_integration` 自动激活钩子）

---

## 2. 已确定的实验设计与方法学决策

1. **聚焦模型：`Qwen3.5-122B-A10B`**（`MODEL_NAME="Qwen3.5-122B-A10B"`, `MODEL_ARCH="qwen3_5_122b_a10b"`）
   - 精确结构：`122.11B` 总参数（`9.77B` 激活参数/token），48 层 3:1 混合注意力（36 层 Gated DeltaNet 线性注意力 + 12 层 Gated Full-Attention QK-Norm）+ `256` 路由专家 Top-8 SwiGLU MoE + 1 Gated Shared Expert。
   - 非对称共置并行拓扑：**Train** `TP=2, EP=32, DP=16`（Dist-FP32 Master + AdamW） $\leftrightarrow$ **Rollout** `TP=4`（8 个推理副本，单卡权重 `56.86 GiB`；32K 上下文下每条轨迹占 `420.6 MiB` = `384 MiB KV + 36.6 MiB FP32 DeltaNet SSM`）。
2. **4 方案对比闭环（不需要老版 `AMem` 2.27）**：
   - `No-Offload`：完全不卸载训练与推理通信显存（`0` 切换开销，但双向泄漏通信显存，挤占 KV Cache 与训练激活空间）。
   - `Upstream_NCCL_232`：NVIDIA 官方主线 `NCCL 2.32.7` 原生 `ncclCommSuspend/Resume`（同源且强于基于 NCCL 2.27 的早期 `AMem`，保留 VA 不破坏 CUDA Graph，但只能挂起双边 NCCL 内部环形缓冲，**动不了占大头的单边对称 `DeepEP` NVL+RDMA 池**）。
   - `Full_Teardown`：每步调用 `destroy_process_group` + 销毁重建对称 RDMA 池与 MR + 重新捕获全部 24 档 Batch Bucket Decode CUDA Graphs（拿回显存，但每步付出建链 + MR 重注册 + CUDA Graph 重捕获高额开销）。
   - `VCommPool_Full`（Ours）：双向池化挂起/恢复 `NCCL + DeepEP/SymmEP`，保持虚拟地址不变与 ConnectX-7 Indirect MKey 免重注册（`0.000s` CUDA Graph 重捕获 + 亚秒级切换）。
   - *可选内部消融*：`eval_e2e_slime_32gpu.py` 还支持 `VCommPool_InfOnly`（仅单向卸载 Train→Rollout，不卸载 Rollout→Train），用于消融双向卸载对训练重计算降级的独立贡献。
3. **SGLang 静态显存池参数**：
   - 采用 `THUDM/slime` 官方 `--colocate` 文档推荐值 `--sglang-mem-fraction-static 0.70`（单卡 `66.50 GiB` 静态池承载权重与 KV Cache，其余空间供运行时激活、CUDA Graphs、通信栈与安全边际使用）；同时在实验一中额外提供 `0.70..0.90` 五点敏感性扫描。

---

## 3. RL 实验运行命令速查（Runbook）

### 3.1 代码同步与集群启动（首次连接或重启 Ray 时）

```bash
# Step 0: 在全部 4 台机器拉取最新代码
cd ~/workspace/VComm && git pull

# Step 1: 在 Master (29.191.137.55) 启动一键脚本（会自动清理残留 GPU 进程并打印 Worker 加入命令）
#   可选模式:
#     e2e : 运行 4 方案端到端对比 (eval_e2e_slime_32gpu.py)
#     rl  : 运行真实 Slime + DeepEP + 0.70..0.90 利用率扫描 (eval_slime_deepep_rl_2node.py)
#     all : 顺序运行 rl + e2e
NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master e2e

# Step 2: 在另外 3 台 Worker (29.191.138.209 / 29.181.208.29 / 29.181.210.158) 粘贴终端打印的 worker 命令，例如：
RAY_HEAD_PORT=6389 bash scripts/h20_32gpu/h20_oneclick.sh worker 29.191.137.55
```

> **提示**：如果某台机器换成了全新裸容器、尚未初始化环境，先在该机器执行一次 `bash scripts/h20_32gpu/h20_oneclick.sh setup` 即可全自动装齐依赖与编译产物。

---

### 3.1.1 `git pull` 之后如何避免误触发全量重编译（重要）

`vcomm_nccl/build/obj` 是 **544 个 host/device TU 的 NVCC 产物，全量重编 40–90 分钟**。旧逻辑用 mtime 判断
（`[ src -nt artifact ]`、`find -newer`），而 `git pull` 会刷新所有源码 mtime，于是"只改了 Python/脚本"的 pull
也会误判成全量重建，并且 `CLEAN_BUILD_OBJS` 默认为 `1` 会顺手 `rm -rf build/obj` 把缓存删掉。现已修正：

| 项 | 现在 | 说明 |
| :--- | :--- | :--- |
| `.o` 缓存 | **默认保留** | `CLEAN_BUILD_OBJS` 默认 `0`；只有 `--clean-objs` / `CLEAN_BUILD_OBJS=1` 才删 |
| `vcomm_pool/build` | **不再整目录删** | 只 `rm -f` 过期的链接产物，`make` 自己判断增量 |
| 重建判定 | **内容 sha256** | 哈希 `.cc/.cpp/.h/.cu` 实际字节，与 mtime / `git status` 脏化无关 |
| 只读预检 | `check` 子命令 | 不删、不编、不装、不探测，秒级返回 |

```bash
# 1) pull 之后先做只读预检（推荐每次都跑，零副作用）
bash scripts/h20_32gpu/h20_oneclick.sh check
# 或直接看 setup 侧的判定
bash scripts/h20_32gpu/setup_tencent_h20_node.sh --check

# 2) 正常启动：内容未变时只会 cp Python/脚本，不会碰任何 C++/CUDA
REUSE_RAY=1 NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master scale

# 3) 只有确实改了 C++ 才需要（也是唯一会走编译的路径）
FORCE_REBUILD=1 REUSE_RAY=1 NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master scale

# 4) 断点回归：确认"pull 不删 .o、不重编"这条约束没被改坏
bash tests/test_no_rebuild_guard.sh
```

> **注意**：`DeepEP`、`torch_memory_saver`、`Slime` 同样只在 `import deep_ep` 真失败时才重建（`deepep_ok`
> 前置判定），正常 pull 不会重新 clone/编译。`pip` 侧只用 `--upgrade-strategy only-if-needed` 且 pin 住
> 镜像自带的 torch/numpy，不会被动升级。

### 3.2 常用快捷重跑命令（在已建好 4 节点 Ray 集群时免重启 Worker）

当 4 节点 Ray 集群已经在线（可在 Master 用 `ray status` 确认看到 `32.0 GPU`）时，直接加 `REUSE_RAY=1` 在 **Master（`29.191.137.55`）** 单点发起即可，**无需操作另外 3 台 Worker**：

```bash
# 1) 完整清空并重跑 4 方案 E2E 对比（每方案跑 3 步：第 1 步 warmup，取 Step 2–3 稳态均值，约 8–10 分钟）
RESET_E2E=1 REUSE_RAY=1 E2E_STEPS=3 NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master e2e

# 2) 增量重跑/补跑某几个方案（默认 RESET_E2E=0 会自动保留 JSONL 中其他已完成方案并合并打印总表！）
REUSE_RAY=1 E2E_STEPS=3 E2E_SCHEMES="Full_Teardown VCommPool_Full" NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master e2e

# 3) 补充内部消融方案 VCommPool_InfOnly（合入现有 4 方案 JSONL 变成 5 方案表）
REUSE_RAY=1 E2E_STEPS=3 E2E_SCHEMES="VCommPool_InfOnly" NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master e2e

# 4) 运行真实 Slime + Qwen3.5-122B-A10B + DeepEP 长轨迹归一化吞吐与 0.70..0.90 扫描实验
REUSE_RAY=1 STEPS=3 NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master rl

# 5) 如遇异常需彻底停止并清理某节点的 Ray 与残留 GPU 进程
bash scripts/h20_32gpu/h20_oneclick.sh clean
```

---

### 3.3 多 MoE 模型扩展评测（4 种真实 MoE 架构，极简端到端 Gain + 单轮耗时 + 单轮训练量）

为验证 VComm 在不同参数规模（`30.5B` $\to$ `106.3B` $\to$ `122.1B` $\to$ `235.1B` $\to$ `396.4B`）、不同注意力机制（标准 GQA + QK-Norm、高头数 GQA + Dense 首层替换、3:1 DeltaNet 混合注意力）及不同非对称推理并行度（`Rollout TP=1 / TP=4 / TP=8 / TP=16`）下的一致收益，已内置基于 HuggingFace 官方 `config.json` 精确维度的 **多 MoE 扩展套件**：

| 模型 (`MODEL_NAME`) | 总参数 / 激活 | 精确官方结构维度 (`HF config.json`) | Train 并行 (`32 GPUs`) | Rollout 并行 (`util=0.70`) | 单轮训练量 (`Prompts×G`, `MaxResp`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen3-30B-A3B`** | `30.53B` / `3.30B` | `48L`, `H=2048`, `32Q/4KV (hd=128, QK-Norm)`, `128E Top-8 (inter=768)` | `TP=2, PP=1, EP=32` | `TP=1` × 32 副本 (`56.87 GiB/卡`, `96 KiB/tok`) | `128×8 = 1,024` 轨迹 (`32K`，默认统一值) |
| **`GLM-4.5-Air`** | `106.27B` / `12.10B` | `46L` (`L0 Dense 10944` + `45 MoE`), `H=4096`, `96Q/8KV (hd=128)`, `128E Top-8 + 1 Shared (inter=1408)` | `TP=2, PP=1, EP=32` | `TP=4` × 8 副本 (`49.50 GiB/卡`, `46 KiB/tok`) | `128×8 = 1,024` 轨迹 (`~20.6M` tok, `32K`) |
| **`Qwen3.5-122B-A10B`** | `122.11B` / `9.77B` | `48L` (`36 DeltaNet + 12 GatedAttn hd=256`), `H=3072`, `256E Top-8 + 1 GatedShared (inter=1024)` | `TP=2, PP=1, EP=32` | `TP=4` × 8 副本 (`56.86 GiB/卡`, `12 KiB/tok + 36.6 MiB SSM`) | `128×8 = 1,024` 轨迹 (`~20.6M` tok, `32K`) |
| **`Qwen3-235B-A22B`** | `235.09B` / `22.14B` | `94L`, `H=4096`, `64Q/4KV (hd=128, QK-Norm)`, `128E Top-8 (inter=1536)` | `TP=4, PP=2, EP=32` | `TP=8` × 4 副本 (`54.74 GiB/卡`, `1 KV head/卡 = 47 KiB/tok`) | `128×8 = 1,024` 轨迹 (`32K`，默认统一值；旧 16K/64 结果见 §4.2) |
| **`Qwen3.5-397B-A17B`** | `396.35B` / `17.35B` | `60L` (`45 DeltaNet + 15 GatedAttn hd=256`), `H=4096`, `512E Top-10 + 1 GatedShared (inter=1024)` | `TP=16, PP=2, EP=32` | `TP=16` × 2 副本 (`46.14 GiB/卡`, `15 KiB/tok + 48.8 MiB SSM`) | `128×8 = 1,024` 轨迹 (`32K`，默认统一值) |
| **`gpt-oss-120b`** | `116.79B` / `5.71B` | `36L` 交替 `18 Slide(win=128) + 18 Full`, `H=2880`, `64Q/8KV (hd=64, attention sink)`, `128E Top-4 (inter=2880)` **无共享专家** | `TP=2, PP=1, EP=32`（TP 不跨机） | `TP=4` × 8 副本 (`54.38 GiB/卡`, `9 KiB/tok` only full layers) | `128×8 = 1,024` 轨迹 (`~10.3M` tok, `32K`) |

```bash
# 1) 一键顺序跑完新增的 3 种 MoE 模型（Qwen3-30B-A3B / GLM-4.5-Air / Qwen3-235B-A22B）
#    终端仅输出精简 Step 进度 + 单轮时间/单轮训练量/端到端 Gain 表，并自动合并已有的 Qwen3.5-122B-A10B 生成 4 模型总表！
REUSE_RAY=1 NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master scale

# 2) 只跑其中某一个扩展模型（例如单独跑 GLM-4.5-Air 或 Qwen3-235B-A22B）
REUSE_RAY=1 SCALE_MODELS="GLM-4.5-Air" NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master scale
REUSE_RAY=1 SCALE_MODELS="Qwen3-235B-A22B" NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master scale

# 3) 如需重跑全部 5 种模型（含 Qwen3.5-122B-A10B 与 397B）并强制覆盖旧记录
RESET_E2E=1 REUSE_RAY=1 SCALE_MODELS="Qwen3-30B-A3B GLM-4.5-Air Qwen3.5-122B-A10B Qwen3-235B-A22B Qwen3.5-397B-A17B" NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master scale

# 4) 只跑 100B+ 的新增档位 `Qwen3.5-397B-A17B`（增量合入既有总表）
REUSE_RAY=1 SCALE_MODELS="Qwen3.5-397B-A17B" NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master scale

# 5) 上真机前先做纯结构显存拟合自检（不需要 Ray / 不下载任何权重，秒级返回）
python3 benchmarks/h20_32gpu/eval_e2e_slime_32gpu.py --dry-run --model-name Qwen3.5-397B-A17B \
  --num-nodes 4 --master-addr 127.0.0.1
# 或批量校验仓库内全部 profile（含 estimator 与 HF 声明参数量的一致性断言）
python3 tests/test_profile_dryrun.py
```

> **默认工作负载统一（2026-12-02 起）**：8 个注册模型的默认 `--max-resp-len` 与 `--num-prompts` 已统一为 **32K / 128**（`128 prompts × G=8 = 1,024` 轨迹/轮），由 `h20_oneclick.sh` 的 `resolve_model_defaults` 统一下发；`Qwen3-235B-A22B`、`Qwen3-30B-A3B`、`Mixtral-8x22B`、`Qwen2.5-72B` 由原先的 16K/64 或 16K/128 升上来了。§4 与 `results/h20_32gpu/` 中的数字是**旧默认值下的历史实测**，不要与按新默认值重跑的结果直接相减比较。注意 235B 在 `util=0.70`、32K 下每 replica 的 KV 并发从约 7 降到约 3~4，单轮 token 量约放大 4×，重跑时间会显著变长；如需复现论文原表，显式传 `MAX_RESP_LEN=16384 NUM_PROMPTS=64`。

> **`gpt-oss-120b` 为什么值得单独一档**：它的权重比 `122B` 还轻（单卡 `54.4 vs 56.9 GiB`），KV 也比 122B 便宜 25%（`324 vs 467 MiB/slot@32K`），但**共享 MLP 与 Token 路由的激活只 5.7B**，所以收益完全落在 Rollout KV 上、而不是训练侧。同时它是第四种独立架构（交替滑窗/全注意力 + 128E-Top4 + 无共享专家 + attention sink），能证明 VComm 不依赖某一种 MoE 内部布局。结构化投影见 `--dry-run` 的 `Gain@32K` 行（`~1.27×`，按 0.93 保守折减）。

> **关于 `Qwen3.6`**：截至 2026-12-02，HuggingFace `Qwen/*` 官方仓库的 `Qwen3.6` 系列只有 `Qwen3.6-35B-A3B` 与 `Qwen3.6-27B`（无 100B+ 档位）。`Qwen3.6-35B-A3B` 的结构与 `Qwen3.5-35B-A3B` 同族（`40L`, `H=2048`, `linear_num_value_heads=32`, `256E Top-8`, `moe_inter=512`），比 122B 更小，因此 **100B+ 的 `Qwen3.6` 档位实际对应 `Qwen3.5-397B-A17B`**（同 `Qwen3_5MoeForConditionalGeneration` 架构：3:1 Gated DeltaNet 混合注意力 + 512 路由专家 Top-10 + Gated Shared Expert，可直接复用现有 DeepEP/Slime 代码路径，只需 profile 维度）。若确实要 `Qwen3.6` 家族本身，`Qwen3.6-35B-A3B` 也已可跑，但会落在 30B 档位而非 100B+。

输出文件说明：
- 各模型独立结果：`/root/workspace/vcomm_eval_out/results/h20_e2e_compare_<model_arch>_4x8.jsonl`
- 多模型合并总表数据：`/root/workspace/vcomm_eval_out/results/h20_moe_scale_summary_4x8.jsonl`

---

### 3.4 查看结果明细、Ray 底层日志与重新生成论文图表

```bash
# 1) 在 Master 查看 4 方案 E2E 原始 JSONL（含每个稳态 step 的 raw_steps 与 30+ 项显存/阶段拆解）
python3 - <<'PY'
import json
from pathlib import Path
p = Path("/root/workspace/vcomm_eval_out/results/h20_e2e_compare_qwen3_5_122b_a10b_4x8.jsonl")
for ln in p.read_text().splitlines():
    if ln.strip():
        obj = json.loads(ln)
        print("=" * 90, "\nScheme:", obj["scheme"])
        print(json.dumps(obj, indent=2))
PY

# 2) 查看实验一（Slime + DeepEP + 0.70..0.90 利用率扫描）生成的完整 JSON 报告
ls -lh /root/workspace/vcomm_eval_out/results/h20_slime_qwen3_5_122b_a10b_4x8*

# 3) 过滤查看 Ray Actor 端每步进度输出
grep -hE '\[(No-Offload|Upstream_NCCL_232|Full_Teardown|VCommPool_Full) ' /tmp/rv_*/session_latest/logs/worker-*.out 2>/dev/null

# 4) 在本地或服务器端一键重新生成 300-DPI 论文分解图（PDF + PNG）
python scripts/h20_32gpu/plot_h20_32gpu_breakdown.py \
  --jsonl results/h20_32gpu/h20_e2e_compare_qwen3_5_122b_a10b_4x8.jsonl \
  --out-dir results/h20_32gpu/figures
```

---

## 4. 已归档入库的 4×8 (32-GPU) H20 实测结果摘要

原始数据与论文矢量图均已保存在本仓库 `results/h20_32gpu/` 下（详见 `results/h20_32gpu/README.md`）：
- `results/h20_32gpu/h20_moe_scale_summary_4x8.jsonl`（多 MoE 模型端到端汇总 JSONL：含单轮耗时、单轮训练量与逐 step 明细）
- `results/h20_32gpu/h20_e2e_compare_qwen3_5_122b_a10b_4x8.jsonl`（`Qwen3.5-122B-A10B` 4 方案端到端拆解）
- `results/h20_32gpu/h20_e2e_compare_qwen3_235b_a22b_4x8.jsonl`（`Qwen3-235B-A22B` 4 方案端到端拆解）
- `results/h20_32gpu/h20_slime_qwen3_5_122b_a10b_4x8.json`（Slime + DeepEP 完整瀑布流与 `0.70..0.90` 利用率扫描）
- `results/h20_32gpu/figures/fig_h20_32gpu_qwen35_122b_breakdown.pdf` & `.png`（3 联论文分解图）

### 4.0 多 MoE 模型扩展评测核心汇总（单轮训练量 + 单轮时间 + 端到端 Gain）

| Model | 1-Iter Workload | `NoOff(s)` | `NCCL232(s)` | `Teardown(s)` | `VComm(s)` | **vs `NoOff`** | **vs `NCCL232`** | **vs `Teardown`** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Qwen3-30B-A3B`** (`30.5B/A3.3B`) | `1,024` traj / `10.30M` tok (`32K`) | `24.60s` | `25.13s` | `30.83s` | **`17.62s`** | **`1.40×`** | **`1.43×`** | **`1.75×`** |
| **`GLM-4.5-Air`** (`106.3B/A12.1B`) | `1,024` traj / `20.60M` tok (`32K`) | `55.43s` | `55.40s` | `57.82s` | **`44.21s`** | **`1.25×`** | **`1.25×`** | **`1.31×`** |
| **`Qwen3.5-122B-A10B`** (`122.1B/A9.8B`) | `1,024` traj / `20.60M` tok (`32K`) | `36.53s` | `37.69s` | `44.28s` | **`27.51s`** | **`1.33×`** | **`1.37×`** | **`1.61×`** |
| **`Qwen3-235B-A22B`** (`235.1B/A22.1B`) | `512` traj / `5.14M` tok (`16K`) | `56.19s` | `56.73s` | `59.46s` | **`43.35s`** | **`1.30×`** | **`1.31×`** | **`1.37×`** |

> `Qwen3-30B-A3B` 与 `GLM-4.5-Air` 均为 2026-12-02 用户提供的终端汇总（新 `32K/128` 默认值），阶段拆解见 `results/h20_32gpu/README.md` §3.0 / §3.0b；原始 JSONL 尚未归档，故未进入 `h20_moe_scale_summary_4x8.jsonl`。剩余 4 个模型（`Qwen3.5-397B-A17B` / `gpt-oss-120b` / `Mixtral-8x22B` / `Qwen2.5-72B`）可通过同一 `scale` 入口增量补齐。

### 4.1 `Qwen3.5-122B-A10B` 4 方案端到端双向共置 RL 对比（稳态 Step 2–3 均值，每轮 `1,024` 轨迹 / `20.60M` tokens）

| Scheme | E2E `tok/s` | vs `No-Offload` | Rollout `Avail KV` | `MaxBS` / `Waves` | Train `Act. Pool` & Recompute | `Roll(s)` | `Train(s)` | `Switch(s)` | `GraphRecap(s)` | `Total(s)` |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **`No-Offload`** | `563,773.4` | `1.00×` | `3.46 GiB` (Leak `4.89G`) | `8` / `16w` | `15.71 GiB` (`65%` attn+moe) | `28.98s` | `7.10s` | `0.002s` | `0.000s` | `36.53s` |
| **`Upstream_NCCL_232`** | `546,515.7` | `0.97×` | `3.59 GiB` (Leak `4.74G`) | `8` / `16w` | `15.71 GiB` (`65%` attn+moe) | `29.03s` | `7.15s` | `1.020s` | `0.000s` | `37.69s` |
| **`Full_Teardown`** | `465,094.0` | `0.82×` | `7.39 GiB` (`0.00G` Leak) | `17` / `8w` | `19.09 GiB` (`35%` attn only) | `21.98s` | `6.35s` | `10.692s` | `4.743s` | `44.28s` |
| **`VCommPool_Full` (Ours)** | **`748,564.6`** | **`1.33×`** | **`8.25 GiB` (`+138%`)** | **`19` / `7w`** | **`18.91 GiB` (`35%` attn only)** | **`18.94s`** | `7.16s` (Step3 `6.81s`) | **`0.927s`** | **`0.000s`** | **`27.51s`** |

- **`VCommPool_Full` 相对加速比**：**`1.33×`** vs `No-Offload`、**`1.37×`** vs `Upstream_NCCL_232`、**`1.61×`** vs `Full_Teardown`。
- **`Full_Teardown` 切换惩罚精细拆解（`15.435s`，占单步 `34.86%`）**：`Destroy+Bootstrap = 4.053s`（`2.228s` 销毁注销 + `1.825s` TCPStore/拓扑发现）+ `RDMA QP/MR 重建 = 6.639s` + `24 档 Decode CUDA Graph 重捕获 = 4.743s`；`VCommPool_Full` 仅需 `0.927s + 0.000s`（**快 `16.7×`**）。

### 4.2 `Qwen3-235B-A22B` 4 方案端到端双向共置 RL 对比（稳态 Step 2–3 均值，每轮 `512` 轨迹 / `5.14M` tokens）

- **精确结构与并行拓扑**：`94L`, `H=4096`, `64Q/4KV (hd=128, QK-Norm)`, `128E Top-8 (inter=1536)`；**Train** `TP=4, PP=2, EP=32`（单卡 `41.08 GiB` 权重+FP32 优化器） $\leftrightarrow$ **Rollout** `TP=8`（4 个推理副本，单卡 `54.74 GiB` 权重，1 KV 头复制 `47 KiB/tok`）。
- **单轮工作量**：`64 prompts × 8 = 512` 轨迹/轮，生成并评分 `5,135,147`（`5.14M`）tokens/轮，GRPO 优化器步训练 `131,072` tokens/轮。

| Scheme | E2E `tok/s` (`traj/s`) | vs `No-Offload` | Rollout `Avail KV` | `MaxBS` / `Waves` | Train `Act. Pool` & Recompute | `Roll(s)` | `Train(s)` | `Switch(s)` | `GraphRecap(s)` | `Total(s)` |
| :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`No-Offload`** | `91,386.5` (`9.11`) | `1.00×` | `5.53 GiB` (Leak `4.94G`) | `7` / `19w` | `30.70 GiB` (`65%` attn+moe) | `49.66s` | `6.14s` | `0.002s` | `0.000s` | `56.19s` |
| **`Upstream_NCCL_232`** | `90,520.2` (`9.03`) | `0.99×` | `5.68 GiB` (Leak `4.90G`) | `7` / `19w` | `30.70 GiB` (`65%` attn+moe) | `49.28s` | `6.28s` | `0.851s` | `0.000s` | `56.73s` |
| **`Full_Teardown`** | `86,360.6` (`8.61`) | `0.95×` | `9.48 GiB` (`0.00G` Leak) | `12` / `11w` | `34.17 GiB` (`35%` attn only) | `35.74s` | `6.57s` | `11.089s` | `5.745s` | `59.46s` |
| **`VCommPool_Full` (Ours)** | **`118,467.0` (`11.81`)** | **`1.30×`** | **`10.52 GiB` (`+90.4%`)** | **`14` / `10w`** | **`33.97 GiB` (`35%` attn only)** | **`36.29s`** | **`5.53s`** | **`1.174s`** | **`0.000s`** | **`43.35s`** |

- **双向加速同时生效**：Rollout KV 翻倍（`5.53 -> 10.52 GiB`）使并发度 `7 -> 14`、波次 `19 -> 10`（Rollout `49.66s -> 36.29s`，快 **`1.37×`**）；Train 激活池从 `30.70 GiB` 扩至 `33.97 GiB`，重计算从 `65%` 降至 `35%`（Train `6.14s -> 5.53s`，快 **`11.1%`**）；`Full_Teardown` 付出 `11.089s + 5.745s = 16.834s`（占整轮 `28.31%`）重建惩罚，`VCommPool_Full` 仅需 `1.174s + 0.000s`（切换快 **`14.3×`**）。

### 4.3 长思维链（`32 traj/GPU × 16K gen`）归一化吞吐（`h20_slime_qwen3_5_122b_a10b_4x8.json`）
- **单卡通信显存回收**：`5,755.3 MiB/GPU`（32 卡合计 **`180 GiB`**），休眠态残余仅 `1.58 GiB/GPU`，`graph_max_err = 0.0`，`va_invariant = 1.0`。
- **SGLang `util=0.70` 主指标**：KV 容量 `2.36 → 8.01 GiB`（`+239.6%`，并发 `5 → 19 seqs/replica`），48 层混合 Decode 实测吞吐 `605.8 → 992.3 tok/s/GPU`（`+64.3%`），工作量归一化 `traj/s/GPU` 加速比：**Fixed-Batch (`32 traj/GPU`) = `1.580×`**（目标 `T(1536): 13.34h → 8.44h`），**Capacity-Matched (`20 → 76 traj/GPU`) = `1.574×`**，VComm 切换耗时占比仅 `0.38%` / `0.17%`。

---

## 5. 关键工程修复备忘（防止后续修改回归）

1. **腾讯云容器同主机名 `TENCENT64` 跨机 NVSHMEM IPC 崩溃**：所有节点容器默认主机名均为 `TENCENT64`，需保持 `libvcomm_hostname_shim.so` 位于 Actor `LD_PRELOAD` 链中（`eval_e2e_slime_32gpu.py` 的 `_chain_actor_preload` 已自动保留）。
2. **容器环境变量污染防护**：NGC / 内部镜像预设了多架构 `TORCH_CUDA_ARCH_LIST` 与非白名单 `MODEL_NAME`，已在 `ensure_runtime_deps.sh`（优先探测真机 `compute_cap=9.0`）和 `h20_oneclick.sh`（白名单过滤 `MODEL_NAME`）中免疫。
3. **单进程 DeepEP V1 NVSHMEM 单例约束**：同一 OS 进程内 `deep_ep.Buffer`（V1）全局单例对称堆不可重复创建第二个 `deep_ep.Buffer`，也不可调用 `nvshmem_finalize()` 后再初始化。因此 `eval_e2e_slime_32gpu.py` 严格只保留 1 个 `train_ep_buf`（`deep_ep.Buffer`），Rollout 对称池由真实 GPU VMM + ConnectX-7 RDMA MR 的 `_RealRolloutSymmEpBuffer` 承载；`Full_Teardown` 分支设置 `VCOMM_POOL_ENABLE_OFFLOAD=1` 使 `train_ep_buf` 绑定 Indirect MKey 安全重映射物理页，同时在原版 `upstream_nccl/libnccl.so.2.32.7` 上真实销毁重建全部 NCCL PG、`_RealRolloutSymmEpBuffer` 与 24 张 CUDA Graphs。
4. **Ray 单卡可见性隔离与多卡同步**：`@ray.remote(num_gpus=1)` 会将进程内 `torch.cuda.device_count()` 隔离为 `1`，因此 `ranks_per_phys_gpu` 必须由驱动端根据 `ray.cluster_resources()["GPU"]` 传入（32 卡集群上为 `1`），且 `free_before_rwt_gib`、`free_rollout_gib`、`avail_act_gib` 均通过 Gloo `ReduceOp.MIN` 全卡对齐，杜绝跨 rank 波次或重计算档位分叉死锁。
