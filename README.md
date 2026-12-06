# strata-turing

<p align="center">
  <b>High-throughput lossless TP=2 + EP=2 fork of <a href="https://github.com/Niko1221/Strata">Strata</a> (based on <a href="https://github.com/zongxinqian/strata-ampere">strata-ampere</a>), engineered for Turing (<code>sm_75</code>) NVLink dual-GPU MoE inference.</b>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <a href="README.zh-CN.md">简体中文</a>
</p>

`strata-turing` is a Turing (`sm_75`) optimization fork built on top of [zongxinqian/strata-ampere](https://github.com/zongxinqian/strata-ampere) and upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) (`0.1.60.1`). While `strata-ampere` targets Ampere (`sm_86`) GPUs over non-P2P PCIe, this fork rewrites the critical CUDA microkernels, Tensor Core paths, NVLink P2P collective communication, and AVX-512BW host expert pool across **11 optimization waves (Wave 1–11)** for dual **RTX 2080 Ti 22GB** GPUs linked by **NVLink (`NV2`)**.

On `Qwen3.8-Flash-Next-UD-Q4_K_XL` (256K context, 32K resident `int8` KV cache, MTP `--spec 6`, Engram PLE `--ple-io direct`, zero dropped routed experts `STRATA_ROUTE_TAIL_SKIP=0`, **11,051 resident hot experts** across both GPUs), **Wave 11 (`b2a1ff0`)** achieves on 2× RTX 2080 Ti 22GB (200W cap):
- **138.9 tok/s** median short-chat decode (peak **199.6 tok/s**, TTFT **0.24 s**)
- **113.8 tok/s** median multi-turn agent decode (peak **134.0 tok/s**, 70.2% prefix cache hit)
- **2,389.3 tok/s** median 32K fresh prefill (TTFT **13.46 s**)
- **100K-context production workloads**: **2,158–2,248 tok/s** fresh prefill and **106–124 tok/s** decode at 90K–104K context (Wave 9 telemetry §2).
- **vs official Strata production telemetry on this same machine & model**: **+71.1%** short-chat decode, **+46.8%** agent decode, **+79–195%** fresh prefill (Benchmark Results §1).

---

## Reference Hardware

| Component | Configuration | Notes |
| --- | --- | --- |
| **Inference GPUs** | 2× NVIDIA RTX 2080 Ti **22GB** (`sm_75`, TU102) | **NVLink `NV2` P2P enabled**, 200W power cap, Persistence Mode ON, `gpu-unlock` 2.0.0 DKMS |
| **Dedicated Vision GPU** | 1× NVIDIA Quadro K620 2GB (`sm_50`) | Optional; runs a separate `sm_50` build of `strata-vision` on `cuda_device: 2` with zero VRAM overhead on the 2080 Ti pair |
| **CPU** | Intel Xeon W-2135 (6C/12T, **AVX-512BW**) | `--pool-cores 0,1,2,3,4,6,7,8,9,10` + `--host-core last` (core 11 isolated for host orchestration) |
| **RAM** | 128 GiB DDR4 | **72 GiB static 2MB HugePages** (`hugepagesz=2M hugepages=36864`, `iommu=pt`) |
| **Software** | Ubuntu 24.04 (Linux 6.8), Driver `580.196.07`, CUDA 12.8 | Built with `-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75` |

---

## Benchmark Results

### 1. Wave 11 vs Official Strata (same machine, same model)

**Wave 11 column**: standard suite (`tools/strata_bench.py --clients 4 --long`) on `Qwen3.8-Flash-Next-UD-Q4_K_XL` (temperature `0`, thinking off, 3 runs per test, median with min–max range).
**Official column**: production telemetry from the official Strata engine's own serve log on this same z4g4 — protocol and caveats in footnote †.

| Metric | Official Strata † (production telemetry) | Wave 11 (`b2a1ff0`) | Wave 11 Range | Delta |
| --- | ---: | ---: | --- | ---: |
| **Chat Decode** | 81.2 tok/s (n=396) | **138.90 tok/s** | 77.00 – **199.60** | **+71.1%** |
| **Chat TTFT** | — | **0.24 s** | 0.22 – 0.30 s | — |
| **4K Fresh Prefill** | 704 tok/s (n=366, 3–6K) | **2,078.50 tok/s** | 1,851.7 – 2,095.3 | **+195.2%** |
| **4K TTFT** | — | **1.96 s** | 1.95 – 2.20 s | — |
| **16K Fresh Prefill** | 1,256 tok/s (n=152, 12–20K) | **2,343.90 tok/s** | 2,328.8 – **2,394.6** | **+86.6%** |
| **16K TTFT** | — | **6.89 s** | 6.75 – 6.94 s | — |
| **32K Fresh Prefill** | 1,338 tok/s (n=61, 28–40K) | **2,389.30 tok/s** | 2,360.0 – **2,391.9** | **+78.6%** |
| **32K TTFT** | — | **13.46 s** | 13.44 – 13.63 s | — |
| **Agent 5-Turn Decode** | 77.5 tok/s (n=961, 1–60K ctx) | **113.80 tok/s** | 85.80 – **134.00** | **+46.8%** |
| **Agent Cache Hit** | — ‡ | **70.15%** | 70.10% – 70.20% | — |
| **Agent TTFT (median)** | — | **2.18 s** | 1.45 – 2.82 s | — |
| **4-Client Burst Total** | — | **89.57 tok/s** | 69.73 – 101.35 | — |
| **Long-Context Fresh Prefill (60–135K)** | 1,540 tok/s (n=439) | **2,158 – 2,248 tok/s** | 90K–104K telemetry (§2) | **+40 – 46%** |
| **Long-Context Decode (ctx ≥ 60K)** | 74.0 tok/s (n=9,145) | **87.7 – 124.4 tok/s** | 90K–104K telemetry (§2) | **+19 – 68%** |

† *Official column: ~4 weeks (2026-10-30 → 2026-11-28, up to the fork cutover) of production telemetry from the official Strata engine's own serve log (`/data/strata/strata-q4kxl.log`) on the **same machine**, same `Qwen3.8-Flash-Next-UD-Q4_K_XL` model, official recommended dual-GPU config (`--layer-split 26`, `--spec 4`, FP8 PLE). Medians over all real traffic per context band (n = sample count), engine self-timed — same tok/s basis as the Wave 11 suite, but mixed production traffic rather than a controlled suite run. TTFT and burst rows: no official same-protocol data (HTTP overhead sits outside the engine log).*

‡ *No official same-protocol cache-hit figure; the official-era hit rate on mixed production traffic ran 82–93% (long reused system prompts) — different basis, not directly comparable to the fresh-tagged suite.*

### 2. Long-Context Production Telemetry (Wave 9, 50K–104K Context)

| Total Context | Cached | Fresh Read | Prefill Speed | Generated | Decode Speed | MTP Draft Accepted |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 49,917 | 0 | 49,917 | **1,951.4 tok/s** (25.58 s) | 354 | **99.6 tok/s** | 258 / 351 |
| 90,688 | 50,270 | 40,418 | **2,158.3 tok/s** (18.73 s) | 2,869 | **106.9 tok/s** | 1,740 / 2,811 |
| 93,763 | 0 | 93,763 | **2,158.5 tok/s** (43.44 s) | 198 | **87.7 tok/s** | 146 / 223 |
| 97,421 | 96,246 | 1,175 | 731.5 tok/s (1.61 s) | 1,800 | **124.4 tok/s** | 1,424 / 1,709 |
| 99,271 | 16,384 | 82,887 | **2,248.1 tok/s** (36.87 s) | 779 | **111.2 tok/s** | 531 / 719 |
| 100,075 | 100,049 | 26 | — (0.25 s) | 4,086 | **106.2 tok/s** | 2,443 / 4,067 |
| 104,186 | 100,070 | 4,116 | 1,565.0 tok/s (2.63 s) | 1,625 | **107.8 tok/s** | 1,050 / 1,451 |

---

## Key Technical Optimizations (Wave 1 – Wave 11)

Turing (`sm_75`) lacks Ampere's native BF16 Tensor Cores and `cp.async`, but offers strong FP16/INT8 Tensor Cores and NVLink P2P on 2080 Ti. The 11 optimization waves systematically unlock this hardware:

### 1. Turing (`sm_75`) Tensor Core & CUDA Microkernels
- **3×FP16 High-Precision Tensor Core Emulation**:
  - **QSA Select (`STRATA_SELECT_SM75_TC=1`, Wave 3/4)**: 3×FP16 Tensor Core `qsa_select` delivering **9.0× speedup** with **0% top-k divergence**, gated at `nq >= 2`.
  - **GDN Scan + Fused Out-Norm (`STRATA_GDN_TC=1`, Wave 5)**: Single-buffer 3×FP16 TC GDN scan fused with output normalization (**2.5× faster**).
  - **FP16 QSA Indexer (`STRATA_IDX_FP16`, Wave 9)**: Ported FP16 indexer with SM75 Tensor Core support.
- **INT8 Tensor Core Quantized Kernels**:
  - **K256 Coalesced INT8 TC Q8 GEMV (`STRATA_Q8_FAST=1`, `STRATA_Q8_TC=1`, Wave 4/5)**: Coalesced INT8 TC GEMV (**1.35–2.56× faster**) plus `head_tp2` TC path for `C >= 3`.
  - **QSA INT8 TC Split-Attention (`STRATA_QSA_SPLIT_ATTN=1`, Wave 7)**: SM75 INT8 TC split-attention (**2.9–6.8× faster**).
- **K-Quant & Speculative Verification Microkernels**:
  - **SM75 Expert V2K & 5–8 Column Interleaved MMVQ (`kIlRows58_75`, Wave 1/8)**: Tuned Turing small-batch verification matvec tables for `--spec 6` / lookup windows.
  - **Direct Pointer-Table MMQ (`STRATA_MMQ_DIRECT=1`, `STRATA_MMQ_KQ=1`, Wave 2)**: Direct pointer-table K-quant MMQ inside `libstrata_kq.so`.
  - **Kernel Fusion (Wave 1/5)**: Vectorized prefill Hyper-Connection (HC) and fused `DS4/D4 swiglu_quant` (`STRATA_PF_SWIGLU_QUANT=1`).

### 2. NVLink P2P `TP=2 + EP=2` Collective & Load Balancing
- **NVLink Push + VRAM-Flag FP16 AllReduce (Wave 1)**: Replaces PCIe host-ring polling with direct NVLink P2P push and VRAM synchronization flags (`STRATA_TP_AR_P2P=1`, `STRATA_TP_AR_VRAM_FLAG=1`, `STRATA_TP_AR_MODE=fp16`, `STRATA_TP_AR_DECODE=fp16`).
- **Asymmetric TP2 Prefill Balancing (Wave 2/3)**: Tuned per-rank and per-chunk `stream_all` split (`STRATA_TP2_PF_R0_PCT=67`, `STRATA_TP2_PF_STREAM_R0_PCT=53`) to eliminate rank imbalance during long prefills.
- **Full TP2 Feature Parity (Wave 4/6/7/9/10/11)**:
  - **NVLink P2P 6+6 QSA Indexer Split (`STRATA_TP_QSA_IDX_SPLIT=1`, Wave 10B)**: Splits the 12 QSA Indexer layers 6+6 across CUDA0/CUDA1 over native NVLink P2P (pushing top-k `sel_` directly, no ReBAR VMM needed), halving QSA Indexer compute per GPU and expanding resident hot experts to **11,051**.
  - **Zero-PCIe NVLink P2P Logits Gather (`STRATA_TP_HEAD_P2P=1`, Wave 11)**: Replaces 2× synchronous D2H + 1× H2D host-bounce logits gather with direct NVLink P2P push into GPU0's idle decode buffer (`p2p_gather_logits_rank0`).
  - **Prefill Prewarm & Adaptive Spec/Cache (Wave 10A)**: Fixed `STRATA_IDX_FP16` conversation snapshot prefix sizing, unlocked `STRATA_PREFILL_PREWARM=1` for 4K–128K `stream_all` chunks, and added live spec-cost EMA (`STRATA_SPEC_LIVE_COST=1`) + idle post-turn hot-expert rebalance (`STRATA_ADAPT_IDLE_SWAPS=256`).
  - **TP2 Native Q5_K MTP Head (`STRATA_MTP_HEAD_TP2=1`, Wave 7)**: **2.0× faster** speculative draft head.
  - **TP2 Park & Checkpoint Pool (`STRATA_CKPT_POOL=1`, `STRATA_CKPT_POOL_READY=14`, Wave 6/7)**: **2.4× faster** conversation park/restore.
  - **Verifier & VMM Fixes (Wave 9)**: Trimmed verifier `staging_` overhead and fixed multi-GPU VMM active-device context restoration.

### 3. AVX-512BW Host CPU Expert Pool
- **Zero-Spill AVX-512BW Kernels (`STRATA_KQ512=1`, Wave 1/6)**: Hybrid 2-row `kq512` and register-spill-free 1-row `Q4_K` / `Q5_1` AVX-512BW kernels.
- **Work-Weighted Scheduling & Parallel Quantization (Wave 6/9)**: Work-weighted CPU thread pool (`STRATA_POOL_WEIGHTED=1`), plus Wave 9 `POOL_DEP`, L1 `h-quant`, and `PAR_DEP_ACTQ` parallel activation quantization.

### 4. Heterogeneous Vision Offload & Serving Tweaks
- **Dedicated Third-GPU Vision Offload**: Compile `strata-vision` separately for `sm_50` (e.g., Quadro K620) and pin via `"vision": { "cuda_device": 2 }` so multimodal requests never evict expert cache or KV cache on the main GPUs.
- **Low-Latency HTTP Streaming**: Enabled `TCP_NODELAY` on streaming response sockets in `serve/server.py`, paired with reasoning loop recovery (`reasoning_loop_recovery: "recover"`, `reasoning_budget_tokens: 8192`).

---

## Commit Wave Summary

| Wave | Commit | Highlights |
| --- | --- | --- |
| Baseline | `4a7b4b3` | Fork baseline from `strata-ampere` |
| Wave 1 | `fe68a18` | SM75 V2K tuning, NVLink push + VRAM flags, vectorized prefill HC, hybrid 2-row `kq512` |
| Wave 2 | `d34d2bb` | K-quant direct pointer-table MMQ in `strata_kq`, TP2 prefill balance |
| Wave 3 | `98763c5` | SM75 3×FP16 TC `qsa_select` (9.0×, 0% top-k diff) + per-chunk `stream_all` TP2 balance (67/53) |
| Wave 4 | `121f0a2` | SM75 K256 coalesced INT8 TC Q8 GEMV (1.35–2.56×), `qsa_select` `nq>=2` gate, parallel TP2 park/restore |
| Wave 5 | `5db255f` | SM75 1-buf 3×FP16 TC GDN scan + fused out-norm (2.5×), fused DS4/D4 `swiglu_quant`, `head_tp2` TC `C>=3` |
| Wave 6 | `2394fad` | Zero-spill 1-row Q4_K/Q5_1 AVX-512BW, work-weighted CPU pool, Park fix |
| Wave 7 | `366077d` | SM75 QSA INT8 TC split-attn (2.9–6.8×), TP2 native Q5_K MTP head (2×), TP2 Park `ckpt_pool` (2.4×) |
| Wave 8 | `3c48506` | SM75 5–8 column interleaved MMVQ table (`kIlRows58_75`) |
| Wave 9 | `a9adaef` | Port `STRATA_IDX_FP16` (+SM75 TC), Verifier `staging_` trim, CPU `POOL_DEP` + L1 `h-quant` + `PAR_DEP_ACTQ`, VMM active-device fix |
| Wave 10A | `6b35ef3` | Fix `STRATA_IDX_FP16` snapshot sizing, `stream_all` async tail route prewarm, TP2 res1 check, live spec-cost EMA & idle rebalance |
| Wave 10B | `75b0188` | Native NVLink P2P 6+6 QSA Indexer split (`STRATA_TP_QSA_IDX_SPLIT=1`, **11,051** resident hot experts) |
| Wave 11 | `b2a1ff0` | Zero-PCIe NVLink P2P TP2 logits gather (`p2p_gather_logits_rank0`, **138.9 tok/s** median / **199.6 tok/s** peak chat decode) |

---

## Build & Deployment Quickstart

### 1. Build for Turing (`sm_75`)
```bash
cmake -B build75 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build75 -j$(nproc)
```

### 2. Host System Prerequisites (Linux)
- **Kernel boot parameters** (`/etc/default/grub`):
  ```text
  iommu=pt hugepagesz=2M hugepages=36864
  ```
- **Verify NVLink P2P**:
  ```bash
  nvidia-smi topo -m      # Expect NV2 between GPU0 and GPU1
  nvidia-smi topo -p2p r  # Expect OK between GPU0 and GPU1
  ```
- **Power cap & persistence** (optional, decode is unaffected at 200W):
  ```bash
  sudo nvidia-smi -pm 1
  sudo nvidia-smi -i 0,1 -pl 200
  ```
- **Recommended**: Pin `nvidia-*` and `libnvidia-*` in `/etc/apt/apt.conf.d/` (`Unattended-Upgrade::Package-Blacklist`) to prevent unattended driver upgrades from causing NVML version mismatches on headless servers.

### 3. Launch
Copy `strata-q4kxl-2x2080ti.example.json`, update your model/pack/executable paths, and run:
```bash
ulimit -l unlimited
python serve/server.py --engine strata --config strata-q4kxl-2x2080ti.json --port 8080
```

---

## Credits & License

- Upstream engine: [Niko1221/Strata](https://github.com/Niko1221/Strata)
- TP=2 + EP=2 baseline: [zongxinqian/strata-ampere](https://github.com/zongxinqian/strata-ampere)
- License: MIT (inherited from upstream)
