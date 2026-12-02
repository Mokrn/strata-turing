# Strata-Ampere Optimization Playbook (`Dual RTX 3080 20GB sm_86 + 24-Core Zen 2`)

> **Purpose**: Single source of truth for all past experiments, verified wins, rejected dead-ends (DO NOT REPEAT), `sm_86` hardware utilization gaps, and true from-scratch rewrite opportunities. Start any new optimization session by reading this document.
>
> **Last Updated**: 2026-12-02 | **Current Baseline**: `v1.8.0` (Dual RTX 3080 20GB `sm_86` + TR 3960X: `164.96–167.04 tok/s` @ 122K `temp=0` [T2 peak `197.76 tok/s`], `151.64–158.67 tok/s` @ 122K `temp=0.6 pp=1.5` [peak `173.44 tok/s`], `155.91 tok/s` & `799 ms` follow-up TTFT @ **205K** extreme context, `32.01 s` cold 122K prefill [`-3.62 s / -10.2%`], `820 ms` follow-up TTFT [`-12.2%`]).

---

## 1. Hardware & Live Deployment Topology (`192.168.10.91`)

| Component | Spec / Measured Limit | Live Role |
| :--- | :--- | :--- |
| **GPUs** | 2× Modded RTX 3080 20GB (`sm_86`, 68 SMs/card, **760 GB/s** GDDR6X/card, **238 TOPS** INT8 Tensor Core vs **~59.5 TOPS** `dp4a` SIMT, `cp.async` supported, 99 KB opt-in smem, 128 KB L1+smem unified) | TP=2 Dense + EP=2 Disjoint Routed MoE (`10,111` resident hot experts across 39.8 GiB VRAM) |
| **GPU Interconnect** | **50.86 GB/s** full-duplex P2P over PCIe + Dynamic 256 MiB BAR1 (`51 / 256 MiB` used) | 96 BF16 P2P AllReduces/window + sparse MoE push + QSA indexer split |
| **CPU** | 24-core / 48-thread Zen 2 (physical cores `0..23`, SMT `24..47`, AVX2/FMA/F16C, 16 YMM regs, 32 KB L1d, no AVX-512) | 20 physical workers (`1..20`) for cold MoE misses; Core `0` for OS/CUDA; `23,47` for `--aux-cpus` |
| **System RAM** | 72 × 1 GiB Static HugePages (`--ple-io ram`, mmap'd ~50 GB cold experts + ~26.8 GB PLE + KV host pool) | Cold MoE weights, host KV streaming pool (`--kv-resident 32768`), PLE table |
| **Model** | `Qwen3.8-Flash-Next-UD-Q4_K_XL` (`n_embd=2560`, 48 layers: 36 GDN + 12 QSA, `hc=4`, `hc_lr=320`, 512 experts, top-10, `n_ff=640`) + DFlash2 (`--spec 8`, `--draft-conf 0.50`) | Target workload: **128K–201K High-Thinking Agent** (`enable_thinking=True`, `temp=0.6`, `top_p=0.95`, `presence_penalty=1.5`) |

- **Remote repo**: `/home/qianzongxin/strata-0160-mod` (build dir: `build86_w16`, Ninja)
- **Live service**: `strata@iq3_s` using `/root/Strata-0.1.34/strata-iq3_s.json`
- **Build & Test**:
  - `ninja -C build86_w16 strata pool_tasks_test`
  - `python3 tools/check_cuda_spills.py --cuobjdump /usr/local/cuda-13.1/bin/cuobjdump <obj.o>`
  - Always verify **100% deterministic parity** (`temp=0, seed=42, --adapt-every 999999, STRATA_ADAPT_NOWAIT=0`) + **multi-run (≥8 turns/arm) 122K & 201K High-Thinking Agent A/B** before shipping anything!

---

## 2. Current Measured Bottleneck Profile (`v1.6.0` @ 122K–201K)

- **Live Speed (`v1.6.0`)**:
  - **124K High-Thinking Agent**: `146.5–146.8 tok/s` weighted (`149.6 tok/s` mean, peak `156–165 tok/s`)
  - **201K High-Thinking Agent (`201,669` tokens)**: **`148.2–149.6 tok/s` weighted** (`150–154 tok/s` mean, peak `169.0 tok/s`, `44–47°C`, `51/256 MiB BAR1`, `0 Xid`, `0 OOM`)
- **Decode Window Breakdown (`14.96–16.02 ms/window`, `STRATA_VERIFY_PROFILE=1`)**:
  | Stage | Time (ms/window) | Share | Primary Bottleneck |
  | :--- | :---: | :---: | :--- |
  | **Dense GEMV + GDN + QSA proj/attn** | ~3.8–4.2 ms | ~26% | Scalar `dp4a` SIMT (no `mma.sync` / `cp.async` at `T=3..8`) |
  | **VRAM-Hit MoE (`VRAM hits`)** | 2.1–2.8 ms | ~17% | Scalar `dp4a`, `GRP_NC=4` (2× read at 5–8 hits), separate GU & Down |
  | **GPU `waitCPU` stall** | 1.5–2.8 ms | ~15–19% | Per-layer lockstep CPU DDR4 GEMV (`1 - 0.85^80 ≈ 100%` layers miss) |
  | **Hyper-Connections (`hc0`/`hc1`)** | ~1.6–2.2 ms | ~12–15% | BF16 weights (1.26 GB/window), 41 blocks on 68 SMs (40% SMs idle) |
  | **DFlash2 Draft (`draft`)** | 1.2–1.3 ms | ~8% | Strictly serial after `verify`; GPU1 & CPU 100% idle |
  | **QSA `scores+topk`** | 0.84–1.15 ms | ~7% | FP32 `idx_pooled` (201 MB @ 128K, 402 MB @ 262K) |
  | **Router + Plan + Bell** | ~1.0–1.15 ms | ~7% | Redundant router/plan on both GPUs + PCIe bell |
  | **Copy + Combine + Head + Shared** | ~2.1–2.3 ms | ~14% | 96 P2P AllReduces/window + LM head scalar `dp4a` |
- **Incremental Agent Prefill Breakdown (`578–710` new tokens @ 122K, `~580–623 ms`)**:
  - **`wait copy`: `317–329 ms` (52.7–55.2%)** — staged walk syncs every layer
  - `gemm gate/up`: `107–116 ms` (18.6%)
  - `qsa select`: `34–40 ms` (6.5%)
  - Host `PLE`: `55–57 ms` (down from `77–78 ms` after parallel `gather_raw_iq4nl`)
  - **KV RAM streaming**: `+1.4–2.3 GiB` read from RAM per 4-turn session (`kv_stage_from_host` copies ALL `[0, p0)` blocks on every QSA layer!).

---

## 3. Verified Wins Ledger (Keep & Build On)

| Version / File | Optimization | Verified Impact | Parity |
| :--- | :--- | :--- | :--- |
| `v1.4.0–v1.5.1` | P2P 50.86 GB/s BAR1 transport, TP=2 QSA indexer split (`STRATA_TP_QSA_IDX_SPLIT=1`), `--adapt-decay 0.92`, `--kv-resident 32768`, `STRATA_POOL_DEP=1`, `STRATA_DEQUANT_SIDE=1` | Foundation: `130.33 tok/s` @ 122K, `10,111` hot experts, `51 MiB` BAR1 | 100% Lossless |
| `v1.6.0` (`pool.hpp`, `pool.cpp`) | L1-cache-fused Gate/Up → `native_quant_h_slice` (`dep_fuse_hq_`) inside `dep_task` + Zen 2 20 physical cores (`1..20`) | `waitCPU`: `6.90 → 1.52–2.77 ms` (**-60% to -78%**); 122K decode `130.33 → 146.81 tok/s` (**+12.6%**) | 360/360 bitwise + 16K BIT-EXACT |
| `v1.6.0` (`qsa_select.cu`) | Enable `STRATA_TOPK_SPLIT=1` by default for Ampere `sm_86` (`major==8 && minor==6`) | `scores+topk`: `1.41 → 0.84–0.90 ms` (**-38%**), 201K hits `149.6–154 tok/s` | 16K BIT-EXACT + 0 spills |
| Local (`dense_i8_tc.cu`, `native_mmvq.cu`) | **Rewrite 1**: Clean-room Ampere `sm_86` 2-stage `cp.async.cg` (128-bit) double-buffered `mma.sync.m16n8k32` INT8 Tensor Core for `Q4_K`/`Q5_K` (`ncols >= 5`, immune to `STRATA_Q8_PACKED`) | Microbench: `Q4_K` **`1.57×`** (`22.5 → 14.3 us`), `Q5_K` **`1.47×`** (`23.0 → 15.6 us`) at `T=8`; Live 122K 8-turn A/B: **`144.41 → 152.66 tok/s (+5.7%)`**, mean **`143.45 → 152.35 tok/s (+6.2%)`**, peak **`179.1 tok/s`** | 0/35 spills + 16K 2-turn BIT-EXACT |
| Local (`layer.*`, `qsa_select.*`, `native_qsa_indexer.*`, `verify*`, `prefill.cpp`, `conversation_*`) | **Rewrite 3B (Opt-in `STRATA_IDX_FP16=1`)**: Full FP16 `idx_pooled` storage + 2× bandwidth `uint2`/`__half22float2` QSA scorer across decode, prefill, two-pass, tree snap/restore, and snapshots | Frees **184 MiB VRAM (+64 hot experts: `10,111 → 10,175`)**; 122K 8-turn A/B: **`147.26 → 148.34 tok/s (+0.73%)`**, mean **`147.79 → 149.81 (+1.37%)`**, peak **`164.6 tok/s`**; 201K `T4` `+4.15%` (`142.2 → 148.1`), overall 201K noisy (`145.44 vs 140.37` due to `-3%` draft acc variance) | 0 spills + 16K T1 BIT-EXACT, T2 valid near-tie; kept opt-in (`default 0`) |
| Local (`kq_avx2.cpp`) | Zen 2 zero-spill `q8_0_dot_4r_nt1` (4×1) & `q8_0_dot_2r_nt2` (2×2) AVX2 microkernels | `Q8_0 Down nt=1`: `69.1 → 58.3 us` (**-15.6%**), 0 extra RAM | 360/360 bitwise + 16K BIT-EXACT |
| Local (`ngram.cpp`) | 8-thread parallel + `madvise` `PleTable::gather_raw_iq4nl()` | Host PLE: `78 → 55–57 ms` (**-25%**) | 16K BIT-EXACT |
| Local (`prefill.cpp`) | Fix `st.kv_hybrid` (`--kv k8v4`) bypassing `host_by_dma` / `kv_unstage_to_host` | Eliminates 0.24 GB/s (50 µs/tok) kernel-to-host PCIe store stall when using `k8v4` | Lossless bugfix |

---

## 4. Rejected Experiments Ledger (DO NOT REPEAT!)

| Experiment | Measured Result | Physical Root Cause |
| :--- | :--- | :--- |
| `--kv-resident 131072 / 262144` | Slower at 122K | Lost 400–919 hot experts in VRAM, dropping expert hit rate by -12% |
| `--kv-resident 16384` | Slower at 122K | Doubled RAM KV streaming to 3.47 GiB/session |
| `--pcie-frac 0.25 / 0.40` | Decode dropped `140.8 → 136.2 / 125.0 tok/s` | Synchronous PCIe staging cost 65 hot experts and increased `GPU-reach wait` |
| `STRATA_PREFILL_CPU_SHARE=auto` | **Parity DIFF** + slower incremental prefill (`1554 → 1698 ms`) | FP32 CPU vs BF16 GPU diff; GPU `combine` stalled `291 ms (46.7%)` waiting on CPU |
| `STRATA_PREFILL_STREAM_MIN=256` | Incremental prefill **regressed `1674 → 2660 ms`** | In TP=2, `stream_all` pushes all non-resident experts to BOTH GPUs (`host staging 2809 vs 357 ms`) |
| `STRATA_PF_KV_SPARSE_RESOLVE=1` (**Rewrite 2**: Sparse-Union Prefill KV Resolve) | 16K BIT-EXACT, **but 201K incremental prefill regressed `1548 → 1760 ms` and `incr_kv_ram` doubled `1508 → 3437 MiB`** | Async `m.kv_copy` prefetch already hid full staging at ~0 ms without touching `st.map`; 50× sub-batch `kv_stream_resolve` calls serialized on `m.cs` and thrashed the 8,192-slot `st.map` CLOCK cache for subsequent decode |
| `STRATA_DENSE_I8_TC=1, MIN_T=4` (all types incl. `Q8_0`) | **BROKEN** (`33.9 tok/s`, greedy output truncated 418 → 46 chars) | `STRATA_Q8_PACKED=1` repacks `Q8_0` weights incompatibly with `dense_i8_tc`; fixed in Rewrite 1 by restricting auto-TC to 16B-aligned `Q4_K`/`Q5_K` at `ncols >= 5` |
| `STRATA_ADAPT_CROSS_LAYER=1` (Global Cross-Layer Slot Stealing) | Warm hit rate `+0.95%` (`83.18 → 84.13%`), **but decode slightly slower (`143.86 → 143.25`)** | `+1%` hit rate doesn't break the `1 - 0.84^80 ≈ 100%` per-layer `waitCPU` wall while extra H2D swaps contend on PCIe |
| `STRATA_GR_V3=1` + `GR_V3_PF=5` on `sm_86` | Standalone `fused_gr_bench` **-10% to -24% faster**, **but live 122K decode `-0.7% to -1.6%` slower (`146.55 → 144.20`)** | 80 KB smem (`Carveout=100`) shrinks `sm_86` L1 cache from 128 KB → 28 KB, hurting following GDN/QSA kernels |
| `STRATA_HC_Q8=1` (**Rewrite 3A Audit**) | Already auto-enabled at boot by `NativeDense::apply_hc_q8_default` (`0.63 GiB`/card Q8_0 HC, `add_hc_skip` already skips BF16 copies, runs zero-spill `launch_q8_512_t`) | Both arms 100% identical (`147.82 vs 147.36 tok/s`, `10,111` experts, 201K `148.09 tok/s`, 0 Xid); no further HC_Q8 VRAM headroom left |
| `STRATA_S27_FUSED_GU=1` (**Rewrite 1B**: `s27_gu_swiglu_kernel` for `Q4_K`/`Q5_K` MoE) | 0 spills, 16K 100% BIT-EXACT, **but 122K decode neutral/slower (`148.69 → 148.48 tok/s`, mean `149.78 → 147.01`, `-1.85%`)** | Fusing 32 channels/block shrinks `grid.x` from `160–320` to `20`; on EP=2 with `2–3` active hot groups/GPU, `40–60` blocks under-fill 68 SMs |
| `STRATA_Q8_TC_MIN_T=4/5` (**Rewrite 1C**: `q8_imma_m16n8k32` at `T=4..7`) | 0 spills, **but 122K decode regressed (`147.45 → 145.82` at `MIN_T=5`, `137.34` at `MIN_T=4`, `-6.86%`)** + turn2 near-tie diff | Packed `Q8_0` is pure GDDR6X BW-bound (`1 B/weight`); 8-warp `q8_subwarp_rows_8_push_kernel` (128-bit `int4` loads, 32–48 warps/SM) beats 2-warp `imma` at `T < 8` |
| Zen 2 `4-row`/`2-row` for `Q4_K` & `Q5_1` | `Q4_K` 4-row spilled (`89.8 → 113.9 us`); 2-row neutral (`89.8 vs 91.3 us`) | AVX2 only has 16 YMM regs; `Q4_K`/`Q5_1` are bound by on-the-fly nibble/scale bit-unpacking |
| `STRATA_SELECT_LONG=1` / `STRATA_SCORES_HALVE=1` | Slightly slower on `sm_86` at 122K | Built for Pascal/Turing; `sm_86` already runs faster on default + `STRATA_TOPK_SPLIT=1` |
| GPU1 DFlash2 Speculative Pre-Drafting (separate copy) | Net loss by physics (`-0.24 ms` expected vs `+0.40 ms` `waitCPU`) | 4-step exact match prob `0.7^4 = 24%`, while duplicating 600 MB DFlash2 weights on GPU1 costs ~350 hot experts |

---

## 5. Honest `sm_86` & Full-Hardware Utilization Audit

**Short answer: NO — we have NOT yet fully exploited Ampere `sm_86`!**
What IS well-utilized today:
- ✅ Dual-card P2P bandwidth (50.86 GB/s) & 256 MiB BAR1 efficiency (`51 MiB`)
- ✅ 40 GB VRAM packing (`10,111` hot experts, `~19.95 GiB/card`)
- ✅ 20-core Zen 2 CPU L1-fused `dep_task` + `Q8_0` 4-row microkernel

What is **STILL MASSIVELY UNDERUTILIZED on Ampere `sm_86`** (requires true from-scratch rewrites):
1. **Ampere INT8 Tensor Cores (`238 TOPS` vs `~15 TOPS` effective scalar `dp4a`) — 0% USED IN DECODE!**
   - Every single Dense projection (`3.8 ms`), LM Head (`0.7 ms`), and VRAM-Hit MoE (`2.7 ms`) at `T=3..8` runs **scalar `dp4a` SIMT** with **zero `mma.sync.m16n8k32`** and **zero `cp.async`**! That is **~7.2 ms/window (~48% of decode!)** leaving Ampere's Tensor Cores and async global→smem DMA engine completely idle!
2. **Ampere `cp.async.cg.shared.global` — 0% USED IN DECODE!**
   - `sm_86` can asynchronously DMA quantized weight tiles from GDDR6X straight into shared memory while SIMT/TC computes the previous K-tile. None of `native_mmvq.cu`, `iq_kernels.cu`, or `fused_gr.cu` use `cp.async`!
3. **GDDR6X Bandwidth & VRAM Capacity Wasted by FP32/BF16 Metadata & Full-Prefix KV Copies**:
   - `idx_pooled` is stored in **FP32 (`402 MB` VRAM at 262K!)** instead of FP16/INT8.
   - `hc0`/`hc1` streams **1.26 GB/window of BF16 weights** (if replaced *in-place* with Q8_0 — no BF16 duplicate! — it both **halves HC bandwidth** AND **frees ~600 MB VRAM = +350 more hot experts!**).
   - `kv_stage_from_host()` copies **1.4–2.5 GB of full-prefix `[0, p0)` KV over PCIe** on every 200K Agent turn even though QSA only uses 512 blocks!

---

## 6. True From-Scratch Rewrite Roadmap (High-Ceiling Innovations)

Ranked by **Engineering ROI × Real-World Impact** (assuming full permission to rewrite any kernel/subsystem from scratch):

### Rewrite 1 (S-Tier Decode — **100% Lossless**): Clean-Room Ampere `sm_86` `cp.async` + `mma.sync.m16n8k32` Kernel Suite for `T=3..8`
- **Target**: `src/kernels/cuda/native_mmvq.cu`, `src/kernels/cuda/dense_i8_tc.cu`, `src/kernels/cuda/iq_kernels.cu`
- **What to rewrite**:
  1. Debug & rewrite `dense_i8_tc.cu` for `T=3..8` (padding `N=T` to 8 in the B-fragment at zero TC cost) with 2-stage `cp.async` double-buffering so SIMT dequantizes tile `k+1` while Tensor Cores execute `mma.sync.m16n8k32` on tile `k`.
  2. Rewrite VRAM-Hit MoE (`iq_kernels.cu`) into a **single fused GU→SwiGLU→Down kernel** using `cp.async` + `mma.sync` for hot experts (`n >= 3`), keeping the tiny `2.8–5.7 KB` `hq` in smem (eliminating global `hq` round-trip and `GRP_NC=4` double-reads).
- **Expected Gain**: `-1.5 to -2.5 ms/window` → **122K–201K decode `150 → 175–190 tok/s` (100% lossless!)**.

### Rewrite 2 (S-Tier Long-Context Agent TTFT — **100% Lossless**): Sparse-Union Prefill KV Resolve + Prefix-Preserving Conversation Restore
- **Target**: `src/prefill/prefill.cpp:5130-5330`, `src/core/conversation_snapshot.cpp:424-425`
- **What to rewrite**:
  1. In `prefill.cpp`, reorder QSA layers so `qsa_block_scores` + `qsa_block_topk` run **BEFORE** `kv_stage_from_host()`, take the union of selected block IDs across the chunk's queries, and use `kv_stream_resolve()` to fetch **only missed union blocks** instead of copying all `[0, p0)` (1.4–2.5 GB/turn!).
  2. In `conversation_snapshot.cpp:425`, replace unconditional `kv_stream_reset()` with **prefix-preserving invalidation** (only evict slots with `block >= common_prefix_blocks`).
- **Expected Gain**: **5×–20× less PCIe KV traffic** on 128K–256K Agent turns + frees full-context `m.stage` VRAM buffer (→ more hot experts!).

### Rewrite 3 (S-Tier Decode + VRAM — **Near-Lossless `<1e-3` RMS**): True In-Place Q8_0 HC Weight Replacement + FP16/INT8 `idx_pooled`
- **Target**: `src/core/native_dense.cpp:644-687`, `src/core/layer.cpp:920`, `src/kernels/cuda/qsa_select.cu`
- **What to rewrite**:
  1. Fix `native_dense.cpp` so TP=2 `STRATA_HC_Q8=1` **frees/skips the BF16 HC copy** instead of keeping both BF16 and Q8_0 in VRAM → **frees ~600 MB VRAM (+350 hot experts across 2 GPUs)** + halves HC DRAM bandwidth (and fix the 16 stack-spill violations in `gr_*_q8_*` kernels!).
  2. Store `idx_pooled` in FP16 (or INT8 + boundary FP32 rescore) → **frees 200–300 MB VRAM (+100–150 hot experts)** + **2×–4× faster QSA indexer scoring at 128K–256K**.
- **Expected Gain**: **+450–500 more hot experts in VRAM** (`10,111 → ~10,600`) + faster HC & QSA → **`+10–18 tok/s`**.

### Rewrite 4 (S-Tier Long-Context Decode — **100% Lossless**): Union-KV Tensor Core FlashDecoding (`qsa_decode_attn.cu`)
- **Target**: `src/kernels/cuda/qsa_decode_attn.cu:384-420`
- **What to rewrite**: Deduplicate the >95% overlapping top-2048 cell IDs across the `T` speculative verify tokens, load each KV page **once** from DRAM, and execute `Q×K^T` (`mma.sync.m16n8k32` INT8) and `P×V` (`mma.sync.m16n8k16` FP16) across all `12 × T` query heads together.
- **Expected Gain**: **3×–5× faster QSA decode attention** at 32K–256K.

### Rewrite 5 (Paradigm-Shift Architecture — **100% Lossless**): Dynamic Multi-Branch Star-Fork Tree Verification (Single Reusable CUDA Graph per `T`) — **IMPLEMENTED & MEASURED**
- **Implemented across**: `dflash2.hpp/cu/cpp` (Top-4 extraction at 0 µs), `native_ple_postops.hpp/cu`, `sampler.hpp/cu`, `verify_kernels.hpp/cu`, `native_qsa_indexer.hpp/cu`, `verify.hpp/cpp`, `generate.cpp`.
- **What we built & verified**:
  1. **Dynamic `tree_cfg[4] = {fork, parent, multi_sib, T}` in device memory**: replaced static per-`(T, fork, parent)` CUDA Graphs with **ONE reusable dynamic CUDA Graph per `T`**. Crushed graph captures from **`297` (~5.35 s thrashing!) → `6` steady-state (`0` after warmup)**, **0 CUDA spills (`0/0/0/0`)**, **0 Xid / 0 OOM**.
  2. **1-Pass QSA Tree Indexer (`native_qsa_indexer_append_tree_a_dyn` + `native_qsa_indexer_fix_tree_scores_dyn`)**: cut QSA `idx_pooled` DRAM reads for tree windows in **HALF** (1× instead of 2×) by scoring all `T` queries once and patching only the 0–1 newly completed tail blocks in `< 2 µs`.
  3. **2 Real Bugs Caught & Fixed**: (a) dynamic tree PLE forced onto `native_ple_postops_batch_snap` (`verify.cpp:1952`), (b) `d_tree_cfg_` moved from side stream `in_s` to main stream `cs` (`verify.cpp:1819`) to eliminate a Layer 0 GDN conv race.
  4. **DFlash2 Top-4 Empirical Hit Rates (122K High-Thinking `temp=0.6, top_p=0.95, presence_penalty=1.5`)**:
     - `interior_miss`: `top2 = 33–42%`, `top3 = 10–22%`, `top4 = 5–14%` (combined `53–68%`).
     - `frontier`: `top1..top4` combined `56–73.5%`.
- **Real Hardware A/B Results (`192.168.10.91`, 175K High-Thinking Agent, 8 turns/arm, `temp=0.6, top_p=0.95, presence_penalty=1.5`)**:
  - `LINEAR_BASE`: `decode_wt = 156.47 tok/s`, `tok/win = 2.442`, `ms/win = 15.61`, `wall = 124.31 tok/s`, `caps_steady = 0`.
  - `DYN_TREE_1FORK` (`STRATA_DF2_TREE_SAMPLED=1, MULTI_TREE=1`): `decode_wt = 153.15 tok/s (-2.12%)`, `tok/win = 2.563 (+4.95%)`, `ms/win = 16.74 (+7.24%)`, `caps_steady = 8`.
  - `DYN_TREE_MULTI3` (`STRATA_DF2_TREE_SAMPLED=1, MULTI_TREE=3`): **`decode_wt = 156.29 tok/s (-0.11%)`**, **`tok/win = 2.591 (+6.10%)`**, `ms/win = 16.58 (+6.21%)`, **`wall = 124.92 tok/s (+0.49%)`**, `caps_steady = 6`.
  - Tighter EV thresholds (`MULTI3_STRICT` `b_scale=0.65`, `MULTI3_ULTRA` `b_scale=0.58`): `-2.49%` / `-1.50%` decode.
  - Greedy (`temp=0.0`, 16K T2): **`124.1 → 133.0 tok/s (+7.2%)`**.
- **Root-Cause Physical Lesson (DO NOT FORGET)**:
  - On Dual 3080 20GB with **50 GB CPU-offloaded MoE**, extra tokens in `T` are **NOT free** — sibling tokens at the same position have lower expert overlap and trigger ~190 cold CPU MoE experts (`~1.6–2.0 ms/token = +11%` window time). Under `temp=0.6 + presence_penalty=1.5`, the `+6.10% tok/win` gain is almost exactly offset by `+6.21% ms/win` CPU MoE cost (net break-even `-0.11%`).
  - **Status**: Kept in codebase (dynamic single-graph + 1-pass QSA + Top-4 multi-branch active for `temp=0` greedy; opt-in `STRATA_DF2_TREE_SAMPLED=1` **OFF by default** for `temp > 0`).

### Option 2 (CPU MoE Cold-Expert Latency + `dense_i8_tc` In-Place Packed Fix) — **IMPLEMENTED & MEASURED**
- **Threadripper 3960X Hardware Roof-Line Ground Truth** (`lscpu`, custom STREAM BW test, `kq_cpu_bench`, `kq_window_bench`):
  - **Topology**: 24 physical cores across **8 separate Zen 2 CCXs** (3 cores + 16 MiB private L3 per CCX = 128 MiB total L3, NOT unified), 1 NUMA node, quad-channel DDR4.
  - **DDR4 Read Ceiling**: **`74.12 – 75.20 GB/s`** across 20–24 threads (`nt=21: 74.12 GB/s`, `nt=23: 75.20 GB/s`).
  - **AVX2 Kernel Saturation**: `kq_avx2.cpp` ALREADY hits **`76.8 – 77.8 GB/s` (100% of DDR4 ceiling!)** at 16 threads across `q4_K/q5_1`, `q5_K/q8_0`, `q6_K/q8_0`, `q8_0/q8_0` — rewriting AVX2 dot math has **zero** remaining headroom.
  - **`ExpertPool` Window Efficiency**: `kq_window_bench` (48 layers × 4.48 cold experts/layer) measures **`10.20 ms/window (65.6 GB/s = 88% of raw STREAM ceiling)`** across all pool modes (`DEP=1/0`, `FUSED=0/1`, `T=21/23`, `TASKS=42/63/84` all within `10.20–10.34 ms`).
- **DEAD END #5 — `STRATA_L3_PREWARM` (Mode 1 & Mode 2) on Zen 2 8-CCX**:
  - **Mode 1 (BF16 router prediction)**: `45.5%` recall, but 60 layers × 2.62 MiB routers = **157 MiB > 128 MiB L3** (thrashes L3) + `39.3%` abort → `ms/win 15.04 → 15.88 ms (-5.49% decode)`.
  - **Mode 2 (cold streak)**: even with `0.1%` abort, `ms/win` regressed (`15.04 → 15.29 ms` at S=2; `15.47 → 15.62 ms` at S=1 K=2) because Zen 2 has **8 separate 16 MiB CCX L3 caches** (prewarming on the wrong CCX incurs Infinity Fabric snoop penalties) + 120 extra 21-thread barriers/window (`~0.24 ms`). **Keep OFF on Zen 2.**
- **VERIFIED KEEP #1 — Parallel Activation Quantization in `ExpertPool::dep_task` (`PAR_DEP_ACTQ`)**:
  - **Files**: `include/strata/kernels/cpu/pool.hpp` (`dep_n_act_`), `src/kernels/cpu/pool.cpp` (default ON in `mode_ == 11`, kill-switch `STRATA_DEP_PAR_ACTQ=0`, deadlock-proof guard `batch_pre->n_toks <= n_`).
  - **Mechanism**: Eliminated the serial main-thread `native_quant_act` bottleneck before the 48-layer CPU MoE dispatch by fanning out per-token activation quantization across worker threads inside `dep_task` (`pool_test` passed, 0 failures).
- **CRITICAL BUGFIX #2 — `STRATA_DENSE_I8_TC=1` × `STRATA_Q8_PACKED=1` (`non-finite logits #879` at 175K)**:
  - **File**: `src/kernels/cuda/native_mmvq.cu:3744-3757, 4202`
  - **Root Cause**: When `STRATA_Q8_PACKED=1` packs 300 `Q8_0` dense matrices **in-place** (`STRATA_Q8_INPLACE=1`), `native_mmvq` with `STRATA_DENSE_I8_TC=1` intercepted `Q8_0` at `T >= 9` (`--lookup-max-t 12` prompt/lookup windows) **without** checking `q8_packed_registry()` (or `q6_packed_registry()`), causing `dense_i8_tc_mmvq` to read repacked INT8 weight bytes as FP16 scales → instant `NaN/Inf` → `non-finite logits (#879)` (causing 52s full-prompt re-prefill loops at 175K!). Also fixed `tc_auto_k` `(tc_mode < 0)` → `(tc_mode != 0)` so `STRATA_DENSE_I8_TC=1` no longer disables `Q4_K/Q5_K` `cp.async` Tensor Cores at `T = 5..8`.
  - **Isolation Verification (`/tmp/iso_nf.py`, 175K T1/T2)**: `I8_TC_ONLY` went from `dt1=52.43s, dt2=52.00s, nonfinite=6` → **`dt1=3.40s, dt2=2.77s, nonfinite=0`**.
- **Real Hardware A/B Results (`192.168.10.91`, 175K Context, `enable_thinking=True`)**:
  - **Deterministic (`temp=0.0`, 4 turns/arm — zero variance, identical tokens)**:
    - `PROD_BASE` (`DEP_PAR_ACTQ=0, DENSE_I8_TC=0, IDX_FP16=0`): `decode_wt = 159.22 tok/s`, `wall = 123.97 tok/s`, `tok/win = 2.506`, `ms/win = 15.74 ms`, `xids/nf = 0`.
    - `PAR_DEP_ACTQ` (`DEP_PAR_ACTQ=1, DENSE_I8_TC=0, IDX_FP16=0`): **`decode_wt = 162.85 tok/s (+2.28%)`**, `mean = 163.07 (+2.43%)`, `wall = 124.80 (+0.67%)`, `tok/win = 2.530`, **`ms/win = 15.54 ms (-1.26%)`**, `xids/nf = 0`.
    - `FULL_STACK` (`DEP_PAR_ACTQ=1, DENSE_I8_TC=1, IDX_FP16=1`): **`decode_wt = 162.71 tok/s (+2.19%)`**, `mean = 162.97 (+2.37%)`, **`wall = 130.25 tok/s (+5.07%)`**, `tok/win = 2.506` (exact match!), **`ms/win = 15.40 ms (-2.15%)`**, `xids/nf = 0`.
  - **Sampled High-Thinking (`temp=0.6, top_p=0.95, presence_penalty=1.5`, 8 turns/arm)**:
    - `PROD_BASE`: `decode_wt = 156.17`, `wall = 125.50`, `tok/win = 2.335`, `ms/win = 14.95`, `xids = 0`.
    - `PAR_DEP_ACTQ`: `decode_wt = 157.01 (+0.54%)`, `wall = 124.41`, `tok/win = 2.533`, `ms/win = 16.13` (variance from higher `tok/win`), `xids = 0`.
    - `FULL_STACK`: `decode_wt = 153.26`, `wall = 125.48`, `tok/win = 2.277`, `ms/win = 14.86 (-0.62%)`, `peak = 194.00`, `xids = 0` (0 non-finite resets).

### 100%-Lossless Breakthroughs 1–4 Campaign (Post-`v1.7.0`, Verified on `192.168.10.91`)
- **Breakthrough 3 (`STRATA_SPEC_LIVE_COST=1` — Cold-Expert-Aware Dynamic Spec Depth) & Breakthrough 4 (`STRATA_ADAPT_IDLE_SWAPS=256` — Idle Post-Turn Bulk Expert Rebalance) — VERIFIED KEEP (Opt-In)**:
  - **Files**: `include/strata/spec/draft_policy.hpp`, `src/spec/draft_policy.cpp`, `src/program/generate.cpp`.
  - **Mechanism**:
    - `B3` (`STRATA_SPEC_LIVE_COST=1`): tracks EMA of `round_ms / cost_ms(T)` in `DraftPolicy` and scales incremental token cost `ct - c1` in `keep_draft`, `chain_snapshot`, `choose`, `chain`, and `choose_tree`.
    - `B4` (`STRATA_ADAPT_IDLE_SWAPS=256`): runs one drained `adapt()` + `apply_pending(true)` batch swap right after `DONE` is flushed to stdout (post-turn tool-wait idle window). With `--adapt-every 1` already active, promotes ~5–65 lagging experts in `1.3–5.2 ms` post-turn (0 ms during decode).
  - **175K 4-Turn Deterministic (`temp=0.0`) A/B over `v1.7.0 FULL_STACK` (`strata-iq3_s.log`)**:
    - `BASE_V170`: `decode_wt = 158.23`, `mean = 159.02`, `wall = 124.16`, `tok/win = 2.670`, `ms/win = 16.87`, `xids = 0`.
    - `B3_LIVE_COST`: `decode_wt = 160.14 (+1.21%)`, `wall = 124.98 (+0.66%)`, `tok/win = 2.705`, `ms/win = 16.89`, `xids = 0`.
    - `B4_IDLE_REBAL`: `decode_wt = 157.44 (-0.50%)`, `wall = 121.57`, `rebal = 1×65 (5.2 ms)`, `xids = 0`.
    - `B3_PLUS_B4`: **`decode_wt = 161.88 (+2.31%)`**, **`mean = 162.57 (+2.23%)`**, `wall = 125.17 (+0.81%)`, `tok/win = 2.794`, `rebal = 3× (27/5/13 experts in 1.3–2.7 ms)`, `xids = 0`.
- **DEAD END #6 — Breakthrough 2 (`Rewrite 2`: `STRATA_PF_KV_SPARSE=1` Sparse-Union Prefill KV Resolve on TP2)** — **PROVEN NEGATIVE & REVERTED**:
  - **Profiler Ground Truth (`STRATA_PREFILL_TIMING=1`, 175K `T=564` Agent follow-up turn)**:
    - `BASE_STAGE`: `GPU timeline = 632 ms, wall = 641 ms` -> **`kv stage = 0.0 ms (0.0%)`** (because `STRATA_KV_PREFETCH=1` overlaps all 12 layers' `kv_stage_from_host` asynchronously behind **`wait copy = 351 ms (55.6%)`** expert H2D DMA!), `qsa attn = 8 ms (1.3%)`, `gemm gate/up = 103 ms`, `PLE = 73–105 ms`.
    - `SPARSE_KV` (`kv_stream_resolve` in `q_batch = 8192/514 = 15` sub-batches): pushed `qsa attn` from **`8 ms → 100 ms` (`641 → 701 ms`, +60 ms slower!)** by serializing 38 tiny `resolve`+`qsa_prompt_attn_batch` launches per layer on `m.cs`, and introduced a non-bitwise `c2` drift. **Reverted cleanly from `kv_stream.hpp/cu` & `prefill.cpp`.**
  - **Key Lesson**: On 50 GB CPU-offloaded TP2, follow-up prefill wall time at `T~500` is dominated by **`wait copy` (55.6%, cold expert PCIe DMA)** and **`PLE` (73–105 ms host gather)**, NOT `kv_stage`.
- **DEAD END #7 — Breakthrough 1 (Small-Sample 25K Full-Weight Domain Fine-Tuning of DFlash2 Draft Model)** — **DROPPED ON UNSEEN 175K A/B**:
  - Collected `25,016` Coding/`<think>`/Agent tokens (`28` trajectories, `1.60 GB` `STRATA_TAP_FILE` hidden taps) + BF16 PyTorch distillation (`AdamW`, unary CE + `candidate_selector` CE) on RTX 3080 20GB.
  - **Offline Held-Out Short-Context Val (`val_n=164`)**: `E[acc]` rose `1.3841 → 1.4512 (+4.85%)`, `sel[0]` `56.7% → 62.2%`.
  - **Unseen 175K Real Server A/B (4–6 turns/arm)**:
    - `temp=0.0`: `BASE_DF2` `decode_wt=152.87, tok/win=2.496, acc=50.7% (1183/2334)` vs `TUNED_DF2` `decode_wt=147.91, tok/win=2.412, acc=48.5% (1038/2139)`.
    - `temp=0.6, pp=1.5`: `BASE_DF2` `decode_wt=133.17, tok/win=1.858, acc=56.5%` vs `ALL_OPT` (`TUNED_DF2+B3+B4`) `decode_wt=131.37, tok/win=1.775, acc=56.3%`.
  - **Root Cause**: `/root/Strata-data/dflash2/model.safetensors` is already Strata's large-corpus `strata1` checkpoint; updating all 603M parameters (including 248K-row codebooks) on only 25K short tokens overfit slightly and hurt unseen 175K generalization (`50.7% → 48.5%`). Original `qwen3.8-flash-next-dflash2.q4_0.pack` kept untouched.
- **3-Engine Heterogeneous Prefill (`STRATA_PREFILL_CPU_SHARE=auto` + `STRATA_TP2_COLD_PCT=67`) + Lockless `PLE` Gather (`ngram.cpp`) — VERIFIED KEEP**:
  - **Files**: `src/kernels/ngram.cpp` (`gather_raw_iq4nl` releases `impl_->mu` during `in_ram` gather and unpins worker threads from `--aux-cpus`), `src/prefill/prefill.cpp` (`tp2_cold_pct0()` biases non-resident cold-expert ownership `67:33` toward GPU 0 when `cpu_share_on()` so GPU 0 offloads excess cold experts to the 20-core CPU pool in lockstep with GPU 1).
  - **175K 4-Turn Agent Follow-Up A/B (`parse_fu.py`, excluding initial 49s warmup, `temp=0.0`)**:
    - `BASE_V170` (`CPU_SHARE=0`): `p_ms = 3640 ms` (`wait_copy = 392.1 ms`, `pf_wall = 764.6 ms`), `decode = 150.39 tok/s`, `turn_wall = 98.00 tok/s`, `xids = 0`.
    - `CPU_SHARE_50` (`auto, PCT=50` — symmetric baseline): `p_ms = 4024 ms (+10.5% SLOWER!)` (`wait_copy = 340.0 ms`, `pf_wall = 843.8 ms`), `decode = 154.73 tok/s`, `turn_wall = 96.22 tok/s`.
    - `CPU_SHARE_67` (`auto, PCT=67` — balanced 3-engine): **`p_ms = 3549 ms (-2.5% vs BASE, -11.8% vs PCT=50)`** (`wait_copy = 317.5 ms [-74.6 ms]`, `pf_wall = 737.0 ms`), **`decode = 157.48 tok/s (+4.71%)`**, **`turn_wall = 99.42 tok/s`**, `xids = 0`.
    - `FULL_NEW_STACK` (`CPU_SHARE=auto, PCT=67, SPEC_LIVE_COST=1, ADAPT_IDLE_SWAPS=256`): **`p_ms = 3549 ms`**, **`wait_copy = 312.6 ms (-79.5 ms)`**, `pf_wall = 729.0 ms`, **`decode = 155.70 tok/s (+3.53%, t1 peak 204.70 tok/s)`**, `turn_wall = 98.67 tok/s`, `xids = 0`.

### `v1.8.0` Full-Stack Lossless Campaign (Verified on `192.168.10.91`, 0 New CUDA Spills, 0 New Xids, 0 OOM)
- **Shipped ON by Default (All 100% Lossless, Individually Gated & A/B Verified)**:
  1. **DFlash2 Top-16 In-Graph TP=2 Probabilistic Rejection Sampling + `temp=1.0` Pre-Draw Confidence (`dflash2.cu/cpp`, `sampler.cu`, `verify.cpp`, `generate.cpp`, `STRATA_DF2_PROB_SAMPLE=1`)**: Exports Top-16 `(id, q_prob)` from `select_kernel` and runs `min(1, p(d)/q(d))` + residual `norm(max(0, p-q))` **in-graph inside `tp2_head_merge_kernel`** (0 extra smem, 0 spills, removes 7.95 MiB full-logits gather). Key bug caught during ablation: reporting `temp=1.0` `1/z_raw` (pre-draw) prevents `temp=0.6` sharpening from inflating window `T` by `+38%`. Combined with sampled-only `STRATA_DF2_COST_WIN=1`, boosted 122K `temp=0.6, pp=1.5` decode from `147.82 → 151.64–157.71 tok/s` (`+2.6% ~ +6.7%`, peak `173.44 tok/s`).
  2. **DFlash2 Fixed-`B=8` `Q4_0` `cp.async` + `mma.sync.m16n8k32` INT8 TC + Precomputed `xsum` (`dflash2.cu/cpp`, `STRATA_DF2_Q4_TC=1`)**: 0 spills, `< 24 KB` smem; single-factor A/B lifted `T2_det` `154.85 → 158.61 tok/s (+2.43%)` and `T2_t06` `149.89 → 160.15 tok/s (+6.84%)`.
  3. **VRAM-Hit MoE `GRP_NC=8` + `cp.async` + `mma.sync.m16n8k32` INT8 TC (`iq_kernels.cu`, `STRATA_S27_TC=1`)**: Preserves `16` output rows/CTA (`grid.x = 80/160` saturating 68 SMs, `11.75–12.75 KB` smem, 0 spills) across `Q4_K`/`Q5_K` GU and `Q5_1`/`Q8_0` Down; cut window time `16.43 → 15.87 ms/win (-0.56 ms/win)`.
  4. **Dense `Q4_0`/`Q6_K`/`IQ3_S`/`IQ4_XS` 2-Stage `cp.async` INT8 TC Extension at `T=5..16` (`dense_i8_tc.cu`, `native_mmvq.cu`, `STRATA_DENSE_I8_TC_EXT=1`)**: 46/46 kernels 0 spills, `9.0–11.5 KB` smem, safely guarded against `q4/q6/q8_packed_registry()`.
  5. **3-Engine Prefill Overhaul (`prefill.cpp`, `qsa_select.cu`, `nv_defaults.cpp`)**: Resident-First staged walk + full `m.ring` lookahead (`STRATA_PF_RES_FIRST=1`, bit-exact), zero-comm `cnt`-sorted TP2+CPU partition (`STRATA_TP2_CNT_SPLIT=1`) + `STRATA_PF_SHARE_OWN=1`, single-rank TP2 PLE gather (`STRATA_TP2_PLE_ONCE=1`), `kl=0` FP16 Two-Pass shortcut (`qsa_select.cu`), and `STRATA_GDN_TC=1` / `STRATA_GDN_CONVL2=2` defaults. Cut 122K cold prefill `35,633 → 32,011 ms (-10.2%, -3.62 s)` and follow-up TTFT `934 → 820 ms (-12.2%)`.
  6. **CPU Pool, 2 MiB THP PLE, Incremental Suffix/RollingSuffix, Parallel Snapshot & Burst SSE (`ngram.cpp`, `pool.hpp/cpp`, `kq_avx2.cpp`, `conversation_snapshot.cpp`, `generate.cpp`, `serve/server.py`)**: Anonymous 2 MiB THP PLE (`STRATA_PLE_HUGEPAGE=1`, `AnonHugePages: 103 GB`), AVX2 `iq4nl_dequant_row` + zero decode `madvise`, 64B padded `wstate_` + 16-float Down alignment + CAS-free `mode_ == 11` (`360/360` `pool_tasks_test`), `kq_avx2` `kMaxStackT=32`, incremental `SuffixDrafter` + delta `RollingSuffixSource`, sparse `res_patch` in `apply_pending`, zero-copy `std::from_chars`, parallel host `std::memcpy` snapshots + selective suffix `kv_stream` invalidation, and burst-coalesced SSE + O(N) `api_monitor`.
- **Honest Rejected / Opt-In Only (`=0` by Default)**:
  - **DEAD END #8 — `STRATA_GR_Q8_V4=0` (`fused_gr.cu`)**: 0 spills and `gr_parity` 0 failures, **but measured `+1.06 ms/win` slower (`17.49 vs 16.43 ms/win`)** due to extra prequant global write/read + 320-block `atomicAdd` contention. Kept opt-in (`default 0`).
  - **DEAD END #9 — `STRATA_QSA_UNION_KV=0` (`qsa_prompt_attn.cu`)**: 0 spills, **but regressed 122K `DET` decode `158.86 → 151.35 tok/s` (`-4.7%`)** because `94.6 KB` `SmemUnion` shrinks `sm_86` L1 cache to 32 KB (same L1 effect as `GR_V3`) + adds 12 prep-kernel barriers. Kept opt-in (`default 0`).
  - **`STRATA_DF2_COST_WIN=1` (Sampled-Only Default)**: Boosted 122K `temp=0.6` by `+9.89 tok/s`, while hurting greedy `temp=0` (`158.86 → 151.92`) due to probe overhead vs hand-tuned `--draft-conf 0.50`; solved cleanly by defaulting to sampled-only (`mode=1`, `=2` for all, `=0` off), delivering **BOTH** `164.96 tok/s` greedy AND `151.64–157.71 tok/s` sampled!

---

## 7. Next-Session Quick-Start Checklist
1. Check `git status` in `d:\Strata\work\strata-ampere` (committed `v1.7.0` at `f0ccf59`; uncommitted verified keeps: `B3` `STRATA_SPEC_LIVE_COST` in `draft_policy.hpp/cpp`, `B4` `STRATA_ADAPT_IDLE_SWAPS` in `generate.cpp`, lockless/unpinned `gather_raw_iq4nl` in `ngram.cpp`, and 3-engine `STRATA_TP2_COLD_PCT` in `prefill.cpp`, plus this playbook). **Do NOT push to GitHub until user approves.**
2. Production `/root/Strata-0.1.34/strata-iq3_s.json` now runs the full verified stack: `STRATA_DENSE_I8_TC=1`, `STRATA_IDX_FP16=1`, `STRATA_SPEC_LIVE_COST=1`, `STRATA_ADAPT_IDLE_SWAPS=256`, `STRATA_PREFILL_CPU_SHARE=auto`, `STRATA_TP2_COLD_PCT=67` (+ `PAR_DEP_ACTQ` default ON).
3. Remaining unattempted target: **Rewrite 4** (`qsa_decode_attn.cu` Union-KV Tensor Core FlashDecoding) and investigating why `ple_land()` CPU wall reports `~80–115 ms` (shared `m.copy` DMA / `ngram_rows` vs page table overhead).
4. Always validate with: (a) unit test + `check_cuda_spills.py`, (b) 16K/175K deterministic parity (`temp=0`), (c) ≥4–8-turn unseen 175K High-Thinking Agent A/B on `192.168.10.91`. Never ship a microbench/short-val win that regresses unseen end-to-end!
