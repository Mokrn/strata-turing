# strata-ampere

<p align="center">
  <b>面向消费级双卡 Ampere（<code>sm_86</code> 魔改 RTX 3080 20GB）MoE 大模型推理的 <a href="https://github.com/Niko1221/Strata">Strata</a> 严格无损 TP=2 + EP=2 优化分支</b>
</p>

<p align="center">
  <a href="https://github.com/zongxinqian/strata-ampere/releases/latest"><img src="https://img.shields.io/badge/Release-v2.0.0-00d4ff.svg" alt="Latest Release v2.0.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
  <a href="README.en.md"><img src="https://img.shields.io/badge/Language-English-00b894.svg" alt="English"></a>
  <img src="https://img.shields.io/badge/PCIe%204.0%20P2P-50.86%20GB%2Fs-00e676.svg" alt="50.86 GB/s P2P">
  <img src="https://img.shields.io/badge/Precision-100%25%20Strictly%20Lossless-ffbe28.svg" alt="100% Strictly Lossless">
</p>

<p align="center">
  <img src="docs/assets/dashboard-8080-live.jpg" alt="strata-ampere Port 8080 Live Telemetry Dashboard" width="100%">
  <br>
  <sub>内置 8080 端口实时监控面板 · 完整兼容 OpenAI <code>/v1/*</code> 接口 · 双魔改 RTX 3080 20GB 7×24 稳定运行（<code>0 Xid · 0 AER · 0 OOM</code>）</sub>
</p>

`strata-ampere` 基于 [Strata](https://github.com/Niko1221/Strata) 面向 **双卡 Ampere（`sm_86`，40 GB 总显存）** 深度重构，严守 **100% 无损精度红线**（零目标权重降量化、`STRATA_ROUTE_TAIL_SKIP=0`、全 `BF16` AllReduce、原生 `FP32` Loop 适配器、所有新建 CUDA 核 `0` 栈溢出），将 `262K` 超长上下文 MoE 推理与 `64` 层循环思考压榨到消费级硬件极限。

---

## 核心特性

- **真 `TP=2 + EP=2` + `50.86 GB/s` PCIe 4.0 P2P**：全 48 层张量并行 + 24,576 专家非重叠双卡常驻（约 `10,000+` 热专家驻留 40 GB 显存）；通过 CUDA Driver VMM 选择性映射 + 1-Hop Push-Write，在 **原生 `256 MiB` Dynamic BAR1** 或 **`32 GiB` ReBAR** 上均零 OOM 跑满卡间直连。
- **Ampere `sm_86` 全栈零溢出 Tensor Core 微核**：面向 68-SM `sm_86` 定制 2-Stage `cp.async` + `mma.sync.m16n8k32` INT8 TC（覆盖 DFlash2、MoE、Dense 与 LM Head）及 `mma.sync.m16n8k16` BF16 注意力，全部经 `cuobjdump` 验证 `STACK:0 LOCAL:0`。
- **端到端投机解码闭环**：DFlash2 `Q4_0` 106K CJK 双卡 TP=2 草稿头 + 图内无损概率拒收采样（消除全词表回传）+ `256K` 持久化后缀树 + 在线代价动态选窗。
- **单服务 TP=2 动态 `T=1↔T=2` 循环推理（`v2.0.0` `--loop-adapter`）**：零基础权重改动，单进程同时支持按请求切换 `loop_passes: 1 | 2`、`--loop-direct-t1` 直出自动走 48 层满速、`<think>` 门控 `LoopCD-Hidden` 与可选 `--loop-think-only` 阶段切换（含 `loop_key` 会话隔离与跨图库防 OOM 驱逐）；64 层 Greedy 实测高达 **`130.9 tok/s`**，复杂任务总输出 `-39.6%`、总等待时间反超原版。
- **3 引擎异构 Prefill、NVMe 会话池 & 极速多轮恢复**：双卡 + Zen 2 AVX2 三引擎协同、QSA `prompt_attn_i8v3` 逐位无损输出门融合、`72 × 1 GiB` 静态大页 + `2 MiB` THP PLE、`STRATA_SOLO_DF2_DEFER` 环安全草稿跳过、学习型专家热力图自动持久化、`32 GiB ReBAR` `64 MiB` 大窗口 VMM P2P，以及支持 TP=2 的 **NVMe 磁盘会话快照池**（`--conversation-spill-dir`）与升级版 8080 实时监控面板。

---

## 实测性能（严格 100% 无损）

> 测试平台：双魔改 RTX 3080 20GB（`240W` 功耗墙 + GDDR6X `10,151 MHz` + `50.86 GB/s` P2P）+ Threadripper 3960X + 128 GB DDR4-3200（`72×1 GiB` HugePages），模型为 `Qwen3.8-Flash-Next-UD-Q4_K_XL`（`262K` ctx）+ `DFlash2 Q4_0`。

### 1. 标准 48 层模式（Stock `T=1`）

| 场景（240W 严格无损） | 实测指标 | 说明 |
|---|---|---|
| **常规短/中上下文热态 Decode** | **`236.1 tok/s`**（单任务峰 `287.7` / 突发 `388.3`） | 3 轮全均值 `210.1 tok/s`，`21/21` SHA256 逐位一致 |
| **122K Cold Prefill**（`116.7K` tok） | **`3,645 tok/s`**（`32.01 s`） | `v1.8.0` 3 引擎异构 Prefill + THP PLE（较 `v1.7.2` 快 `3.62 s`） |
| **122K 确定性 Decode**（`temp=0.0`） | **`165.0–167.0 tok/s`**（峰值 **`197.8 tok/s`**） | `v1.8.0` 全栈 INT8 TC + 零溢出微核 |
| **122K 高思考生产对话**（`temp=0.6, pp=1.5`） | **`152–158 tok/s`**（峰值 `173.4` · 追问 TTFT `820 ms`） | 图内无损概率拒收采样 + 512 历史惩罚图内融合 |
| **205K 极限长文高思考**（`205.1K` tok） | **`151.9–155.9 tok/s`** · 追问 TTFT **`799 ms`** | `0 Xid · 0 OOM`，亚秒级超长文多轮首字响应 |

### 2. 64 层循环推理模式（`v1.9.1` Looped `T=2`，`--loop-adapter`）

使用开源 268 MB FP32 循环适配器（[alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)），5 轮高难度竞赛数学与算法自动验算实测：

| 对比维度 | 上游 `--layer-split` `T=2` | 同机 Stock `T=1`（48 层） | **`strata-ampere v1.9.1` TP=2 `T=2`（64 层）** |
|---|---:|---:|---:|
| **Decode 吞吐** | `70.2–88.1 tok/s` | `156.7 tok/s`（加权均速） | **`97.0–118.5 tok/s`**（加权 `109.6` · 比上游快 **`+31% ~ +41.5%`**） |
| **5 题总输出 Token** | — | `45,568 tok` | **`27,504 tok`（直减 `-39.6%`）** |
| **真实总等待时间** | — | `290.8 s` | **`256.7 s`（反超提速 `-11.7%`，净省 `34.1 s`）** |
| **精度与正确性** | FP32 | `UD-Q4_K_XL` | **纯 FP32 严格无损 · `5/5` 全部通过 · `0 Xid`** |

---

## 快速开始

### 1. 编译（Ampere `sm_86`）

```bash
git clone https://github.com/zongxinqian/strata-ampere.git
cd strata-ampere

export PATH=/usr/local/cuda-13.1/bin:$PATH
cmake -B build86 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_WINDOW_MAX_T=16 \
  -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build86 --target strata -j $(nproc)
```

### 2. 启动标准 48 层服务

复制示例配置 [examples/strata-2x3080-20g-dflash2.example.json](examples/strata-2x3080-20g-dflash2.example.json)，修改模型路径与 `api_key` 后启动：

```bash
python3 serve/server.py --config /path/to/your-strata-config.json
```

启动后即可通过 `http://<server-ip>:8080/` 访问内置实时监控面板，或通过 `/v1/chat/completions` 调用兼容 OpenAI 的 API。

### 3. 一键开启 64 层循环思考与动态 `T=1↔T=2`（可选）

下载 [ckpt_final.safetensors](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)（268 MB），在启动参数中追加即可（配合 `--loop-direct-t1` 可让直出请求自动走 48 层满速，思考请求走 64 层）：

```bash
--loop-adapter /path/to/ckpt_final.safetensors --loop-passes 2 --loop-cd-thinking --spec 10
# 在 serve/server.py 或配置中开启 --loop-direct-t1，按需开启 --conversation-spill-dir /path/to/nvme_spill
```

> **完整宿主机环境复现**（`50.86 GB/s` 动态 BAR1 P2P 内核补丁、一键回退脚本、`72 × 1 GiB` 静态大页、`240W` 超频/ACS/DMA 调优与排坑 FAQ）请查阅独立文档：**[docs/AMPERE_P2P_SETUP.md](docs/AMPERE_P2P_SETUP.md)**。

---

## 参考测试平台

| 组件 | 配置 |
|---|---|
| **GPU** | 2× 魔改 RTX 3080 20GB（`sm_86`，40 GB 总显存，`240W` 功耗墙，GDDR6X `10,151 MHz`） |
| **多卡互联** | 双卡直连 CPU PCIe 4.0 x16（ACS 关闭），动态 BAR1 / 32G ReBAR P2P `50.86 GB/s` 全双工 |
| **CPU & 内存** | AMD Threadripper 3960X（24C/48T）+ 128 GB 四通道 DDR4-3200（`72 × 1 GiB` 静态大页） |
| **系统 & 驱动** | Ubuntu Linux（`iommu=pt`）+ `gpu_unlock`（满血 BF16）+ 开源补丁驱动 `595.99.02` + CUDA `13.1` |

---

## 版本演进

完整更新日志、单因子消融与二进制发布请参阅 **[GitHub Releases](https://github.com/zongxinqian/strata-ampere/releases)**：

- **[v2.0.0](https://github.com/zongxinqian/strata-ampere/releases/tag/v2.0.0)** — 全栈三阶段里程碑：**P0** 单服务 TP=2 动态 `T=1↔T=2` + `<think>` 门控 + `GR_DOWN_RPW=1`（64L Greedy 达 `130.9 tok/s`）；**P1** QSA `i8v3` 逐位无损输出门融合 + `32G ReBAR 64M` VMM P2P + 环安全 `SOLO_DF2_DEFER` + 专家热力图自动持久化；**P2** TP=2 NVMe 磁盘会话快照池（`STAGES01` + `loop_key` 隔离）+ 8080 面板 `v2.0` 增强状态卡
- **[v1.9.1](https://github.com/zongxinqian/strata-ampere/releases/tag/v1.9.1)** — 100% 无损 Looped `T=2` 深度调优（`T` 加权 `16..31` 核心专家重排、`float4` 纯 FP32 LoRA 核、`L47`/非 LoRA 融合恢复、`|loopT=N` 代价隔离；Greedy 飙至 `118.5 tok/s`，`+14.3%`）
- **[v1.9.0](https://github.com/zongxinqian/strata-ampere/releases/tag/v1.9.0)** — 首创 TP=2 BAR1 P2P 原生 `--loop-adapter` 循环核心（0 额外 AllReduce，总输出 `-39.6%`，墙钟耗时 `-11.7%`）+ 合并 PR #2（修复 TP=2 `--vision` 多模态）
- **[v1.8.0](https://github.com/zongxinqian/strata-ampere/releases/tag/v1.8.0)** — 全栈 `sm_86` INT8 TC（DFlash2 / MoE / Dense）+ DFlash2 图内无损概率拒收采样 + 3 引擎 Prefill + 2 MiB THP PLE（`122K` 峰值 `197.8 tok/s`，`205K` 追问 TTFT `799 ms`）
- **[v1.5.0 – v1.7.2](https://github.com/zongxinqian/strata-ampere/releases)** — `0-ULP` AVX2 冷专家、L1 融合线程池、FP16 QSA Indexer、动态推测树、无锁 PLE 与 `10,111` 常驻专家 256K 高思考调优
- **[v1.0.0 – v1.4.0](https://github.com/zongxinqian/strata-ampere/releases)** — 原生 `256 MiB` BAR1 动态 P2P（`50.86 GB/s`）、`72×1 GiB` 静态大页、DFlash2 TP=2 草稿头、图内 512 惩罚采样与零冗余显存精简（短文热态 `236.1 tok/s`）

---

## 致谢与协议

- 核心推理引擎派生自 [Niko1221/Strata](https://github.com/Niko1221/Strata)，遵循 **MIT License**（见 [LICENSE](LICENSE)）。
- `--loop-adapter` 递归深度适配器思路与权重致谢 [alesha-pro/Strata](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp)、[alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) 与 [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen)。
- 感谢社区贡献者 [@luomuzhuo](https://github.com/luomuzhuo)（PR #2 修复 TP=2 `--vision` 多模态支持）。
- 消费级动态 BAR1 P2P 驱动补丁（[patches/nvidia-open-595.99.02-dynbar1-p2p.patch](patches/nvidia-open-595.99.02-dynbar1-p2p.patch)，Dual MIT/GPLv2）基于 [NVIDIA/open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules)、[tinygrad](https://github.com/tinygrad/open-gpu-kernel-modules)、[aikitoria](https://github.com/aikitoria/open-gpu-kernel-modules)、[Duanyll](https://github.com/Duanyll/open-gpu-kernel-modules)、[dingiv](https://github.com/dingiv/open-gpu-kernel-modules) 与 [noon-at-cgn/geforce-dynbar1-p2p](https://github.com/noon-at-cgn/geforce-dynbar1-p2p) 移植构建。
