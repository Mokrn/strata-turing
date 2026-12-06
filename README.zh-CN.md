# strata-turing

<p align="center">
  <b>基于 <a href="https://github.com/zongxinqian/strata-ampere">strata-ampere</a> 与上游 <a href="https://github.com/Niko1221/Strata">Strata</a> 深度魔改的 Turing (<code>sm_75</code>) NVLink 双卡无损 TP=2 + EP=2 MoE 推理引擎。</b>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <a href="README.md">English</a>
</p>

`strata-turing` 以 [zongxinqian/strata-ampere](https://github.com/zongxinqian/strata-ampere) 为基线、源自最上游 [Niko1221/Strata](https://github.com/Niko1221/Strata)（`0.1.60.1`）。与面向 Ampere（`sm_86`）非 P2P PCIe 双卡的 `strata-ampere` 不同，本仓库经过 **Wave 1 – Wave 11 共 11 轮系统性重构**，专门针对 **Turing (`sm_75`) + NVLink (`NV2`) P2P 双卡 + AVX-512BW 主机 CPU 专家池** 进行了微内核重写与全链路调优。

在 `Qwen3.8-Flash-Next-UD-Q4_K_XL`（256K 上下文、32K 显存常驻 `int8` KV、MTP `--spec 6`、Engram PLE `--ple-io direct`、零专家丢弃 `STRATA_ROUTE_TAIL_SKIP=0`、双卡 **11,051 个常驻热专家**）下，**Wave 11 (`b2a1ff0`)** 在 2× RTX 2080 Ti 22GB（200W 功耗墙）上实测可达：
- **短对话 Decode**：中位数 **138.9 tok/s**（峰值 **199.6 tok/s**，首字延迟 **0.24 s**）
- **Agent 多轮会话 Decode**：中位数 **113.8 tok/s**（峰值 **134.0 tok/s**，前缀缓存命中率 **70.2%**）
- **32K 全冷启动 Prefill**：中位数 **2,389.3 tok/s**（首字延迟 **13.46 s**）
- **100K 超长上下文实战**：在 90K–104K 上下文下依然稳定维持 **2,158–2,248 tok/s Prefill** 与 **106–124 tok/s Decode**（Wave 9 生产遥测 §2）。
- **本机对比官方 Strata 生产遥测**（同机同模型）：短对话 Decode **+71.1%**、Agent 多轮 Decode **+46.8%**、全冷启动 Prefill **+79–195%**（详见「实测性能数据」§1）。

---

## 参考硬件平台（HP Z4 G4）

| 组件 | 配置 | 关键调优说明 |
| --- | --- | --- |
| **主推理 GPU** | 2× NVIDIA RTX 2080 Ti **22GB** (`sm_75`, TU102) | **NVLink `NV2` P2P 开启**、200W 功耗墙、Persistence Mode、`gpu-unlock` 2.0.0 DKMS 算力解锁 |
| **独立视觉 GPU** | 1× NVIDIA Quadro K620 2GB (`sm_50`) | 可选；单独编译 `sm_50` 版 `strata-vision` 绑定 `cuda_device: 2`，零挤占主卡显存 |
| **CPU** | Intel Xeon W-2135 (6C/12T, **AVX-512BW**) | `--pool-cores 0,1,2,3,4,6,7,8,9,10` + `--host-core last`（隔离调度核减少抖动） |
| **内存与内核** | 128 GiB DDR4 | 启动参数预留 **72 GiB 静态 2MB HugePages**（`hugepagesz=2M hugepages=36864`、`iommu=pt`） |
| **软件环境** | Ubuntu 24.04 (Linux 6.8), Driver `580.196.07`, CUDA 12.8 | CMake Release + `-DCMAKE_CUDA_ARCHITECTURES=75` |

---

## 实测性能数据

### 1. Wave 11 对比官方 Strata（同机同模型）

**Wave 11 列**：标准基准套件（`tools/strata_bench.py --clients 4 --long`），测试模型 `Qwen3.8-Flash-Next-UD-Q4_K_XL`（温度 `0`、thinking off、每项 3 轮取中位数，2× RTX 2080 Ti 22GB 200W）。
**官方列**：同一台 z4g4、同一模型下官方 Strata 引擎自计时的生产实测，口径与注意事项见脚注 †。

| 指标 | 官方 Strata †（生产遥测） | Wave 11 (`b2a1ff0`) | Wave 11 区间 | 提升 |
| --- | ---: | ---: | --- | ---: |
| **短对话 Decode** | 81.2 tok/s (n=396) | **138.90 tok/s** | 77.00 – **199.60** | **+71.1%** |
| **Chat TTFT** | — | **0.24 s** | 0.22 – 0.30 s | — |
| **4K 全冷 Prefill** | 704 tok/s (n=366, 3–6K) | **2,078.50 tok/s** | 1,851.7 – 2,095.3 | **+195.2%** |
| **4K TTFT** | — | **1.96 s** | 1.95 – 2.20 s | — |
| **16K 全冷 Prefill** | 1,256 tok/s (n=152, 12–20K) | **2,343.90 tok/s** | 2,328.8 – **2,394.6** | **+86.6%** |
| **16K TTFT** | — | **6.89 s** | 6.75 – 6.94 s | — |
| **32K 全冷 Prefill** | 1,338 tok/s (n=61, 28–40K) | **2,389.30 tok/s** | 2,360.0 – **2,391.9** | **+78.6%** |
| **32K TTFT** | — | **13.46 s** | 13.44 – 13.63 s | — |
| **Agent 5 轮 Decode** | 77.5 tok/s (n=961, 1–60K ctx) | **113.80 tok/s** | 85.80 – **134.00** | **+46.8%** |
| **Agent 缓存命中率** | — ‡ | **70.15%** | 70.10% – 70.20% | — |
| **Agent TTFT (中位数)** | — | **2.18 s** | 1.45 – 2.82 s | — |
| **4 并发突发总吞吐** | — | **89.57 tok/s** | 69.73 – 101.35 | — |
| **超长上下文全冷 Prefill（60–135K）** | 1,540 tok/s (n=439) | **2,158 – 2,248 tok/s** | 90K–104K 实战（§2） | **+40 – 46%** |
| **超长上下文 Decode（≥60K）** | 74.0 tok/s (n=9,145) | **87.7 – 124.4 tok/s** | 90K–104K 实战（§2） | **+19 – 68%** |

† *官方列：同一台 z4g4、同一 `Qwen3.8-Flash-Next-UD-Q4_K_XL` 模型、官方推荐双卡配置（`--layer-split 26`、`--spec 4`、FP8 PLE）下，官方 Strata 引擎自身 serve 日志（`/data/strata/strata-q4kxl.log`）约 4 周（2026-10-30 → 2026-11-28，至换产切换前）的生产遥测；按上下文分桶对全部真实流量取中位数（n = 各桶样本数），引擎自计时——与 Wave 11 套件同为 tok/s 口径，但为混合真实流量而非受控套件跑分。TTFT 与突发行：官方无同协议数据（HTTP 开销在引擎日志之外）。*

‡ *官方无同协议缓存命中率数据；官方时代混合生产流量命中率为 82–93%（长系统提示复用）——口径不同，不与 fresh-tagged 套件直接对比。*

### 2. 超长上下文实战数据（Wave 9, 50K–104K 上下文）

| 总上下文 (tokens) | 命中缓存 | 实际 Prefill | Prefill 速度 (耗时) | 生成长度 | Decode 速度 | MTP Draft 接受 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 49,917 | 0 | 49,917 | **1,951.4 tok/s** (25.58 s) | 354 | **99.6 tok/s** | 258 / 351 |
| 90,688 | 50,270 | 40,418 | **2,158.3 tok/s** (18.73 s) | 2,869 | **106.9 tok/s** | 1,740 / 2,811 |
| 93,763 | 0 | 93,763 | **2,158.5 tok/s** (43.44 s) | 198 | **87.7 tok/s** | 146 / 223 |
| 97,421 | 96,246 | 1,175 | 731.5 tok/s (1.61 s) | 1,800 | **124.4 tok/s** | 1,424 / 1,709 |
| 99,271 | 16,384 | 82,887 | **2,248.1 tok/s** (36.87 s) | 779 | **111.2 tok/s** | 531 / 719 |
| 100,075 | 100,049 | 26 | — (0.25 s) | 4,086 | **106.2 tok/s** | 2,443 / 4,067 |
| 104,186 | 100,070 | 4,116 | 1,565.0 tok/s (2.63 s) | 1,625 | **107.8 tok/s** | 1,050 / 1,451 |

---

## 核心技术魔改（Wave 1 – Wave 11）

Turing (`sm_75`) 缺少 Ampere 的原生 BF16 Tensor Core 与 `cp.async`，但 2080 Ti 拥有出色的 FP16/INT8 Tensor Core 和 NVLink P2P 互联能力。11 轮优化围绕四大模块展开：

### 1. Turing (`sm_75`) Tensor Core 与 CUDA 微内核重写
- **3×FP16 高精度 Tensor Core 模拟算子**：
  - **QSA Select (`STRATA_SELECT_SM75_TC=1`, Wave 3/4)**：3×FP16 TC 重写 `qsa_select`，**9.0× 加速、0% top-k 差异**，带 `nq>=2` 门控。
  - **GDN Scan + 融合输出归一化 (`STRATA_GDN_TC=1`, Wave 5)**：单缓冲 3×FP16 TC GDN 扫描 + 融合 out-norm（**2.5× 加速**）。
  - **QSA Indexer FP16 (`STRATA_IDX_FP16`, Wave 9)**：移植 FP16 Indexer 并补齐 SM75 TC 支持。
- **INT8 Tensor Core 量化计算**：
  - **K256 合并访存 INT8 TC Q8 GEMV (`STRATA_Q8_FAST=1`, `STRATA_Q8_TC=1`, Wave 4/5)**：**1.35–2.56× 加速**，并支持 `head_tp2` TC（`C>=3`）。
  - **QSA INT8 TC Split-Attention (`STRATA_QSA_SPLIT_ATTN=1`, Wave 7)**：SM75 专用分片注意力（**2.9–6.8× 加速**）。
- **K-Quant 与投机验证微内核**：
  - **SM75 专家 V2K & 5–8 列交错 MMVQ 表 (`kIlRows58_75`, Wave 1/8)**：优化 `--spec 6` 及 lookup 验证窗口的小批量矩阵向量乘。
  - **直接指针表 MMQ (`STRATA_MMQ_DIRECT=1`, `STRATA_MMQ_KQ=1`, Wave 2)**：在独立库 `libstrata_kq.so` 中实现 K-quant 直接指针表 MMQ。
  - **算子融合（Wave 1/5）**：向量化 Prefill Hyper-Connection（HC）、融合 `DS4/D4 swiglu_quant`（`STRATA_PF_SWIGLU_QUANT=1`）。

### 2. 双卡 NVLink P2P `TP=2 + EP=2` 通信与负载均衡
- **NVLink Push + VRAM Flag FP16 AllReduce（Wave 1）**：替代 PCIe host-ring 轮询，通过 `STRATA_TP_AR_P2P=1`、`STRATA_TP_AR_VRAM_FLAG=1`、`STRATA_TP_AR_MODE=fp16` / `STRATA_TP_AR_DECODE=fp16` 走 NVLink 直接推送与显存标志同步。
- **非对称 Prefill 负载切分（Wave 2/3）**：通过 `STRATA_TP2_PF_R0_PCT=67` 与 per-chunk `stream_all` 比例 `STRATA_TP2_PF_STREAM_R0_PCT=53`（67/53 分配）消除长上下文 Prefill 双卡木桶效应。
- **TP=2 全链路补齐（Wave 4/6/7/9/10/11）**：
  - **原生 NVLink P2P 6+6 QSA Indexer 切分 (`STRATA_TP_QSA_IDX_SPLIT=1`, Wave 10B)**：将 12 层 QSA Indexer 按 6+6 切分到 CUDA0/CUDA1 并通过 NVLink P2P 直推 top-k `sel_`（无需 ReBAR VMM），每卡 QSA Indexer 算力减半，双卡常驻热专家扩至 **11,051 个**。
  - **零 PCIe NVLink P2P 双卡 Logits 汇总 (`STRATA_TP_HEAD_P2P=1`, Wave 11)**：用 `p2p_gather_logits_rank0` 替代原本 2× 同步 D2H + 1× H2D 的主机中转，直接复用解码期空闲缓冲通过 NVLink 汇总全词表 logits。
  - **Prefill 预热与自适应调度（Wave 10A）**：修复 `STRATA_IDX_FP16` 快照前缀复用长度，解锁 4K–128K `stream_all` 异步尾路由预热（`STRATA_PREFILL_PREWARM=1`），新增实时投机代价 EMA（`STRATA_SPEC_LIVE_COST=1`）与空闲回合后热专家重平衡（`STRATA_ADAPT_IDLE_SWAPS=256`）。
  - **TP2 原生 Q5_K MTP Head (`STRATA_MTP_HEAD_TP2=1`, Wave 7)**：投机解码 MTP 头部 **2.0× 加速**。
  - **TP2 Park 与 Checkpoint Pool (`STRATA_CKPT_POOL=1`, `STRATA_CKPT_POOL_READY=14`, Wave 6/7)**：会话 Park/Restore **2.4× 加速**。
  - **Verifier 与 VMM 修复（Wave 9）**：裁剪 Verifier `staging_` 暂存开销，修复多卡 VMM active-device 上下文切换问题。

### 3. Host CPU（AVX-512BW）专家池优化
- **零寄存器溢出 AVX-512BW 微内核 (`STRATA_KQ512=1`, Wave 1/6)**：混合 2-row `kq512` 与零溢出的 1-row `Q4_K` / `Q5_1` AVX-512BW 实现。
- **工作量加权调度与并行量化（Wave 6/9）**：引入 `STRATA_POOL_WEIGHTED=1` 工作量加权线程池，Wave 9 新增 `POOL_DEP`、L1 `h-quant` 与 `PAR_DEP_ACTQ` 并行激活量化。

### 4. 第三卡视觉卸载与服务端调优
- **异构第三卡视觉卸载**：为 Maxwell (`sm_50`) 单独编译 `strata-vision` 并通过 `"vision": { "cuda_device": 2 }` 固定运行在 Quadro K620 上，避免多模态编码抢占双 2080 Ti 显存。
- **服务端低延迟微调**：`serve/server.py` 流式响应 socket 开启 `TCP_NODELAY`，配合 `reasoning_loop_recovery: "recover"`、`reasoning_budget_tokens: 8192` 防止长思考死循环。

---

## Wave 1 – Wave 11 演进记录

| 阶段 | Commit | 核心改动 |
| --- | --- | --- |
| Baseline | `4a7b4b3` | 基于 `strata-ampere` 建立基线 |
| Wave 1 | `fe68a18` | SM75 V2K 调优、NVLink push + VRAM flags、向量化 prefill HC、混合 2-row `kq512` |
| Wave 2 | `d34d2bb` | `strata_kq` K-quant 直接指针表 MMQ、TP2 prefill 负载均衡 |
| Wave 3 | `98763c5` | SM75 3×FP16 TC `qsa_select`（9.0× 加速，0% top-k 差异）+ per-chunk `stream_all` TP2 67/53 均衡 |
| Wave 4 | `121f0a2` | SM75 K256 合并访存 INT8 TC Q8 GEMV（1.35–2.56×）、`qsa_select` `nq>=2` 门控、并行 TP2 park/restore |
| Wave 5 | `5db255f` | SM75 单缓冲 3×FP16 TC GDN scan + 融合 out-norm（2.5×）、融合 DS4/D4 `swiglu_quant`、`head_tp2` TC `C>=3` |
| Wave 6 | `2394fad` | 零溢出 1-row Q4_K/Q5_1 AVX-512BW、工作量加权 CPU 线程池、Park 修复 |
| Wave 7 | `366077d` | SM75 QSA INT8 TC split-attn（2.9–6.8×）、TP2 原生 Q5_K MTP head（2×）、TP2 Park `ckpt_pool`（2.4×） |
| Wave 8 | `3c48506` | SM75 5–8 列交错 MMVQ 表（`kIlRows58_75`） |
| Wave 9 | `a9adaef` | 移植 `STRATA_IDX_FP16`（+SM75 TC）、Verifier `staging_` 裁剪、CPU `POOL_DEP` + L1 `h-quant` + `PAR_DEP_ACTQ`、VMM active-device 修复 |
| Wave 10A | `6b35ef3` | 修复 `STRATA_IDX_FP16` 快照长度、`stream_all` 异步尾路由预热、TP2 res1 检查、实时 spec-cost EMA 与空闲重平衡 |
| Wave 10B | `75b0188` | 原生 NVLink P2P 6+6 QSA Indexer 切分（`STRATA_TP_QSA_IDX_SPLIT=1`，双卡常驻热专家扩至 **11,051**） |
| Wave 11 | `b2a1ff0` | 零 PCIe NVLink P2P 双卡 Logits 汇总（`p2p_gather_logits_rank0`，短对话中位数 **138.9 tok/s** / 峰值 **199.6 tok/s**） |

---

## 编译与部署指南

### 1. 编译 Turing (`sm_75`) 引擎
```bash
cmake -B build75 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build75 -j$(nproc)
```

### 2. 系统配置建议（Linux）
- **内核启动参数**（`/etc/default/grub`）：
  ```text
  iommu=pt hugepagesz=2M hugepages=36864
  ```
- **检查 NVLink P2P 状态**：
  ```bash
  nvidia-smi topo -m      # 确认 GPU0 <-> GPU1 为 NV2
  nvidia-smi topo -p2p r  # 确认 GPU0 <-> GPU1 为 OK
  ```
- **功耗墙与持久模式**（实测 200W 不影响解码速度）：
  ```bash
  sudo nvidia-smi -pm 1
  sudo nvidia-smi -i 0,1 -pl 200
  ```
- **运维提示**：建议在 `/etc/apt/apt.conf.d/` 中将 `nvidia-`、`libnvidia-` 加入 `Unattended-Upgrade::Package-Blacklist`，防止无人值守后台升级驱动导致内核与用户态 NVML 版本不匹配。

### 3. 启动服务
复制 `strata-q4kxl-2x2080ti.example.json` 并替换为你的本地模型与二进制路径：
```bash
ulimit -l unlimited
python serve/server.py --engine strata --config strata-q4kxl-2x2080ti.json --port 8080
```

---

## 致谢与协议

- 最上游推理引擎：[Niko1221/Strata](https://github.com/Niko1221/Strata)
- TP=2 + EP=2 架构基线：[zongxinqian/strata-ampere](https://github.com/zongxinqian/strata-ampere)
- 开源协议：沿用上游 MIT License
