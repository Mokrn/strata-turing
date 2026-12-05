# strata-ampere

<p align="center">
  <b>Strictly lossless, high-throughput TP=2 + EP=2 fork of <a href="https://github.com/Niko1221/Strata">Strata</a> engineered for dual consumer Ampere GPUs (<code>sm_86</code> modded RTX 3080 20GB).</b>
</p>

<p align="center">
  <a href="https://github.com/zongxinqian/strata-ampere/releases/latest"><img src="https://img.shields.io/badge/Release-v2.0.0-00d4ff.svg" alt="Latest Release v2.0.0"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
  <a href="README.md"><img src="https://img.shields.io/badge/语言-简体中文-00b894.svg" alt="简体中文"></a>
  <img src="https://img.shields.io/badge/PCIe%204.0%20P2P-50.86%20GB%2Fs-00e676.svg" alt="50.86 GB/s P2P">
  <img src="https://img.shields.io/badge/Precision-100%25%20Strictly%20Lossless-ffbe28.svg" alt="100% Strictly Lossless">
</p>

<p align="center">
  <img src="docs/assets/dashboard-8080-live.jpg" alt="strata-ampere Port 8080 Live Telemetry Dashboard" width="100%">
  <br>
  <sub>Built-in Port 8080 live telemetry dashboard · Full OpenAI <code>/v1/*</code> API compatibility · 24/7 rock-solid on 2× RTX 3080 20GB (<code>0 Xid · 0 AER · 0 OOM</code>)</sub>
</p>

`strata-ampere` is a full-stack Ampere (`sm_86`, 40 GB combined VRAM) optimization fork of [Strata](https://github.com/Niko1221/Strata). Every default optimization obeys a **100% strictly lossless guarantee** (original target quantization, `STRATA_ROUTE_TAIL_SKIP=0`, full `BF16` AllReduce, native `FP32` loop adapters, and `0` CUDA stack spills verified via `cuobjdump`).

---

## Key Highlights

- **True `TP=2 + EP=2` + `50.86 GB/s` PCIe 4.0 P2P**: All 48 layers tensor-parallel with ~`10,000+` disjoint hot experts resident across 40 GB VRAM. Selective CUDA Driver VMM peer mapping + 1-hop Push-Write delivers full-duplex P2P on either **native `256 MiB` Dynamic BAR1** or **`32 GiB` ReBAR** with zero OOM.
- **Zero-Spill Ampere `sm_86` Tensor Core Kernels**: Custom 2-stage `cp.async` + `mma.sync.m16n8k32` INT8 TC (DFlash2, MoE, Dense, LM Head) and `mma.sync.m16n8k16` BF16 attention tuned for 68-SM `sm_86` (`STACK:0 LOCAL:0`).
- **End-to-End Speculative Decoding**: Vocab-parallel TP=2 `DFlash2 Q4_0` CJK draft head + in-graph lossless probabilistic rejection sampling + `256K` persistent suffix tree + live-cost adaptive windowing.
- **Single-Server Dynamic TP=2 `T=1↔T=2` Recurrent Looping (`v2.0.0` `--loop-adapter`)**: Zero base-weight changes; per-request `loop_passes: 1 | 2`, `--loop-direct-t1` auto-routing for non-thinking prompts, `<think>`-gated `LoopCD-Hidden`, opt-in `--loop-think-only`, `loop_key` KV isolation, and cross-bank graph eviction — up to **`130.9 tok/s`** on 64L Greedy while cutting output tokens by `39.6%`.
- **3-Engine Prefill, NVMe Conversation Spill & Live Telemetry**: Bit-exact QSA `prompt_attn_i8v3` gate+FP16 epilogue fusion, `72 × 1 GiB` HugePages + `2 MiB` THP PLE, wrap-safe `STRATA_SOLO_DF2_DEFER`, auto-persisted learned expert profiles, `32 GiB ReBAR` `64 MiB` VMM P2P, TP=2 **NVMe disk conversation spill** (`--conversation-spill-dir`), and upgraded Port 8080 dashboard.

---

## Verified Benchmarks (100% Strictly Lossless)

> Testbed: 2× modded RTX 3080 20GB (`240W` cap, `10,151 MHz` GDDR6X, `50.86 GB/s` P2P) + Threadripper 3960X + 128 GB DDR4-3200 (`72 × 1 GiB` HugePages), running `Qwen3.8-Flash-Next-UD-Q4_K_XL` (`262K` ctx) + `DFlash2 Q4_0`.

### 1. Standard 48-Layer Mode (Stock `T=1`)

| Workload (`240W` Strictly Lossless) | Measured Result | Notes |
|---|---|---|
| **Short/Medium Warm Decode** | **`236.1 tok/s`** (`287.7` task peak / `388.3` burst) | `210.1 tok/s` 3-round all-mean, `21/21` SHA256 bit-exact |
| **122K Cold Prefill** (`116.7K` tok) | **`3,645 tok/s`** (`32.01 s`) | `v1.8.0` 3-engine prefill + 2 MiB THP PLE (`-3.62 s` vs `v1.7.2`) |
| **122K Deterministic Decode** (`temp=0.0`) | **`165.0–167.0 tok/s`** (**`197.8 tok/s`** peak) | `v1.8.0` zero-spill INT8 TC stack |
| **122K Production High-Thinking** (`temp=0.6, pp=1.5`) | **`152–158 tok/s`** (`173.4` peak · `820 ms` follow-up TTFT) | In-graph lossless rejection sampling + 512-token penalized graph |
| **205K Extreme High-Thinking** (`205.1K` tok) | **`151.9–155.9 tok/s`** · **`799 ms`** follow-up TTFT | `0 Xid · 0 OOM`, sub-second multi-turn resume |

### 2. 64-Layer Recurrent-Depth Mode (`v1.9.1` Looped `T=2`, `--loop-adapter`)

Paired 5-run hard competition math & algorithm suite using the open 268 MB FP32 adapter ([alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)):

| Metric | Upstream `--layer-split` `T=2` | Stock `T=1` (48L) | **`strata-ampere v1.9.1` TP=2 `T=2` (64L)** |
|---|---:|---:|---:|
| **Decode Speed** | `70.2–88.1 tok/s` | `156.7 tok/s` (weighted) | **`97.0–118.5 tok/s`** (`109.6` avg · **`+31% to +41.5%`** vs upstream) |
| **Total Output Tokens (5 runs)** | — | `45,568 tok` | **`27,504 tok` (`-39.6%`)** |
| **Total Wall-Clock Time** | — | `290.8 s` | **`256.7 s` (`-11.7%`, `34.1 s` faster)** |
| **Precision & Verification** | FP32 | `UD-Q4_K_XL` | **Pure FP32 lossless · `5/5 PASS` · `0 Xid`** |

---

## Quick Start

### 1. Build (`sm_86`)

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

### 2. Launch Standard 48-Layer Server

Copy [examples/strata-2x3080-20g-dflash2.example.json](examples/strata-2x3080-20g-dflash2.example.json), update model paths and `api_key`, then run:

```bash
python3 serve/server.py --config /path/to/your-strata-config.json
```

Open `http://<server-ip>:8080/` for the live telemetry dashboard, or point any OpenAI-compatible client to `/v1/chat/completions`.

### 3. Enable 64-Layer Looped Mode (Optional)

Download [ckpt_final.safetensors](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) (268 MB) and append to your launch args or `user_args` (omitting it preserves 100% zero-overhead Stock `T=1`):

```bash
--loop-adapter /path/to/ckpt_final.safetensors --loop-passes 2 --spec 10
```

> **Full Host Setup & Reproduction Guide** (Dynamic BAR1 P2P kernel driver patch, one-command rollback, `72 × 1 GiB` HugePages, `240W` tuning, ACS/DMA latency & FAQ): see **[docs/AMPERE_P2P_SETUP.md](docs/AMPERE_P2P_SETUP.md)**.

---

## Reference Testbed

| Component | Configuration |
|---|---|
| **GPUs** | 2× modded RTX 3080 20GB (`sm_86`, 40 GB total VRAM, `240W` cap, `10,151 MHz` GDDR6X) |
| **Interconnect** | Direct CPU PCIe 4.0 x16 (ACS off), Dynamic BAR1 / 32G ReBAR P2P `50.86 GB/s` full-duplex |
| **CPU & RAM** | AMD Threadripper 3960X (24C/48T) + 128 GB quad-channel DDR4-3200 (`72 × 1 GiB` HugePages) |
| **OS & Driver** | Ubuntu Linux (`iommu=pt`) + `gpu_unlock` (full-rate BF16) + patched open driver `595.99.02` + CUDA `13.1` |

---

## Release Milestones

See **[GitHub Releases](https://github.com/zongxinqian/strata-ampere/releases)** for complete changelogs and ablation notes:

- **[v2.0.0](https://github.com/zongxinqian/strata-ampere/releases/tag/v2.0.0)** — P0/P1/P2 full-stack release: single-server TP=2 dynamic `T=1↔T=2` + `<think>` gating + `GR_DOWN_RPW=1` (`130.9 tok/s` 64L Greedy); bit-exact QSA `i8v3` gate fusion + `32G ReBAR 64M` VMM P2P + `SOLO_DF2_DEFER` + auto-persisted learned profiles; TP=2 NVMe conversation spill (`STAGES01` + `loop_key`) + Port 8080 v2.0 feature telemetry
- **[v1.9.1](https://github.com/zongxinqian/strata-ampere/releases/tag/v1.9.1)** — 100% lossless Looped `T=2` tuning (`T`-weighted `16..31` core profile, `float4` pure FP32 LoRA, restored `L47`/non-LoRA fusion, `|loopT=N` draft-cost key; `118.5 tok/s` Greedy, `+14.3%`)
- **[v1.9.0](https://github.com/zongxinqian/strata-ampere/releases/tag/v1.9.0)** — Native TP=2 BAR1 P2P `--loop-adapter` recurrent core (`0` extra AllReduces, `-39.6%` tokens, `-11.7%` wall-clock) + PR #2 TP=2 `--vision` fix
- **[v1.8.0](https://github.com/zongxinqian/strata-ampere/releases/tag/v1.8.0)** — Full-stack `sm_86` INT8 TC + in-graph DFlash2 probabilistic rejection sampling + 3-engine prefill + 2 MiB THP PLE (`197.8 tok/s` peak @ `122K`, `799 ms` TTFT @ `205K`)
- **[v1.5.0 – v1.7.2](https://github.com/zongxinqian/strata-ampere/releases)** — `0-ULP` AVX2 cold experts, L1-fused threadpool, FP16 QSA indexer, dynamic tree verify, lockless PLE, and `10,111`-expert 256K high-thinking tuning
- **[v1.0.0 – v1.4.0](https://github.com/zongxinqian/strata-ampere/releases)** — Native `256 MiB` Dynamic BAR1 P2P (`50.86 GB/s`), `72 × 1 GiB` HugePages, TP=2 DFlash2 draft head, in-graph 512 penalized sampling (`236.1 tok/s` warm)

---

## Acknowledgments & License

- Core inference engine forked from [Niko1221/Strata](https://github.com/Niko1221/Strata) under the **MIT License** ([LICENSE](LICENSE)).
- `--loop-adapter` recurrent-depth inspiration & weights: [alesha-pro/Strata](https://github.com/alesha-pro/Strata/tree/feat/looped-qwen4exp), [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next), and [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen).
- Community contributor [@luomuzhuo](https://github.com/luomuzhuo) (PR #2 fixing TP=2 `--vision` multimodal support).
- Dynamic BAR1 P2P driver patch ([patches/nvidia-open-595.99.02-dynbar1-p2p.patch](patches/nvidia-open-595.99.02-dynbar1-p2p.patch), Dual MIT/GPLv2) built upon [NVIDIA/open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules), [tinygrad](https://github.com/tinygrad/open-gpu-kernel-modules), [aikitoria](https://github.com/aikitoria/open-gpu-kernel-modules), [Duanyll](https://github.com/Duanyll/open-gpu-kernel-modules), [dingiv](https://github.com/dingiv/open-gpu-kernel-modules), and [noon-at-cgn/geforce-dynbar1-p2p](https://github.com/noon-at-cgn/geforce-dynbar1-p2p).
