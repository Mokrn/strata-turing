// src/kernels/cuda/fused_gr.cu - see include/strata/kernels/fused_gr.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/defaults_026.hpp"
#define STRATA_Q81_FASTMATH_DIV 1   // #3948: the q8_1 tails divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "strata/kernels/q8_1_finite.hpp"   // #606: q8_1_ds
#include "strata/core/geometry.hpp"
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int N = strata::core::kCompiledGeometry.n_embd;         // 2560 in Flash-Next
constexpr int HC = strata::core::kCompiledGeometry.hc;           // streams
constexpr int D = N * HC;       // 10240
constexpr int LR = strata::core::kCompiledGeometry.hc_lr;         // 320
// the latency-hidden norm/up (gr_norm_fast_kernel / gr_up_fast_kernel, STRATA_GR_FAST): gfx906's, built for CUDA too
#if defined(STRATA_HIP_GFX906) || !defined(__HIPCC__)
#define STRATA_GR_FAST_BUILD 1
#else
#define STRATA_GR_FAST_BUILD 0
#endif
static_assert(N == strata::core::kCompiledGeometry.n_embd && HC == strata::core::kCompiledGeometry.hc && LR == strata::core::kCompiledGeometry.hc_lr, "fused_gr is compiled for core/geometry.hpp");
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int DOWN_BLOCKS = LR / WARPS;          // 40 blocks of 8 rows; one more for the inject rows
constexpr int UP_COLS = 32;                      // columns d per `up` block (x 4 streams = 128 rows)
constexpr int UP_BLOCKS = N / UP_COLS;           // 80

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// warp_sum of 8 independent values at once, token t's total ending in every lane whose bits 4..2 spell t ((lane >> 2) & 7).  The same
// additions as warp_sum(a[t]) in the same order (offset 16, 8, 4, 2, 1; a + b = b + a, so a lane adding its partner's value to its own gets the
// bits the plain butterfly gets): each level only exchanges the half of the values the partner keeps, 4 + 2 + 1 + 1 + 1 shuffles instead of 40.
__device__ __forceinline__ float warp_sum8(const float (&a)[8], int lane) {
    const bool h4 = (lane & 16) != 0, h3 = (lane & 8) != 0, h2 = (lane & 4) != 0;
    float b[4], c[2];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float send = h4 ? a[j] : a[j + 4], keep = h4 ? a[j + 4] : a[j];
        b[j] = keep + __shfl_xor_sync(0xffffffffu, send, 16);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float send = h3 ? b[j] : b[j + 2], keep = h3 ? b[j + 2] : b[j];
        c[j] = keep + __shfl_xor_sync(0xffffffffu, send, 8);
    }
    const float send = h2 ? c[0] : c[1], keep = h2 ? c[1] : c[0];
    float d = keep + __shfl_xor_sync(0xffffffffu, send, 4);
    d += __shfl_xor_sync(0xffffffffu, d, 2);
    d += __shfl_xor_sync(0xffffffffu, d, 1);
    return d;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// 8 bf16 packed in a uint4, unpacked to two float4 once when reused across tokens.
struct Bf16x8 { float4 a, b; };
__device__ __forceinline__ Bf16x8 unpack8(const uint4 w) {
    return {
        make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u),
                    __uint_as_float(w.y << 16), __uint_as_float(w.y & 0xffff0000u)),
        make_float4(__uint_as_float(w.z << 16), __uint_as_float(w.z & 0xffff0000u),
                    __uint_as_float(w.w << 16), __uint_as_float(w.w & 0xffff0000u))
    };
}
__device__ __forceinline__ float dot8u(const Bf16x8& w, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(w.a.x, x0.x, acc);
    acc = fmaf(w.a.y, x0.y, acc);
    acc = fmaf(w.a.z, x0.z, acc);
    acc = fmaf(w.a.w, x0.w, acc);
    acc = fmaf(w.b.x, x1.x, acc);
    acc = fmaf(w.b.y, x1.y, acc);
    acc = fmaf(w.b.z, x1.z, acc);
    acc = fmaf(w.b.w, x1.w, acc);
    return acc;
}
__device__ __forceinline__ float dot8u_ptr(const Bf16x8& w, const float* x) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    return dot8u(w, x4[0], x4[1]);
}

// 8 bf16 packed in a uint4 against 8 16-byte-aligned floats (same 8-FMA order).
__device__ __forceinline__ float dot8(const uint4 w, const float* x) {
    return dot8u_ptr(unpack8(w), x);
}

// STRATA_HC_Q8: a weight chunk of 8 values in one uint4 register either way - bf16 (4 words), or Q8 (8 int8 codes in
// .x/.y and the chunk's 32-value block scale in .z), so the kernels keep their register budget.
__device__ __forceinline__ float dot8q(const uint32_t a, const uint32_t b, const float* x) {
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = fmaf((float) (int8_t) (a >> (8 * i)), x[i], acc);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = fmaf((float) (int8_t) (b >> (8 * i)), x[4 + i], acc);
    return acc;
}
/// STRATA_HC_REQ8: the chunk at element `e` (a multiple of 8) of a matrix - bf16 `wb`, or (Q8 and `sq` non-null)
/// int8 codes with scales `sq`, packed into the same uint4 register as 8 int8 codes in .x/.y and the 32-value block's
/// scale in .z.  Q8 is a template parameter: the BF16 instantiations compile exactly as before.
template <bool Q8>
__device__ __forceinline__ uint4 ldw(const uint16_t* wb, const float* sq, size_t e) {
    if constexpr (Q8) {
        if (sq != nullptr) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(wb) + e));
            return make_uint4(v.x, v.y, __float_as_uint(__ldg(sq + e / 32)), 0u);
        }
    }
    return __ldg(reinterpret_cast<const uint4*>(wb + e));
}
template <bool Q8>
__device__ __forceinline__ float dotw(const bool q8, const uint4 w, const float* x) {
    if constexpr (Q8) {
        if (q8) return __uint_as_float(w.z) * dot8q(w.x, w.y, x);
    }
    return dot8(w, x);
}

// The single-token down kernel keeps the whole normalised hidden row (D floats) in shared memory: static while it fits the
// 48 KB a static allocation may take (Flash-Next: 40 KB), dynamic (opted in at the launch) beyond (hidden 3072 and up).
constexpr bool kDownDynXn = (size_t) D * 4 + 512 > 48 * 1024;
template <bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_down_kernel(FusedGrArgs a) {
    __shared__ __align__(16) float xn_static[kDownDynXn ? 1 : D];
    extern __shared__ __align__(16) float xn_dyn[];
    float* const xn = kDownDynXn ? xn_dyn : xn_static;
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    // 1. R' * w_norm into shared memory, and the per-stream sums of squares of R'.
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        if (blockIdx.x == 0) a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
    __syncthreads();
    // 2. one warp per output row: 10240 bf16 = 1280 chunks of 8, 40 per lane.
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    if (inject_block && (a.w_inject == nullptr || warp >= HC)) return;
    const uint16_t* wmat = inject_block ? a.w_inject : a.w_down;
    const float* sq = (Q8 && !inject_block) ? a.s_down : nullptr;   // the inject rows stay bf16
    const bool q8 = Q8 && !inject_block;
    float acc = 0.0f;
#pragma unroll 4
    for (int j = lane; j < D / 8; j += 32) acc += dotw<Q8>(q8, ldw<Q8>(wmat, sq, (size_t) row * D + (size_t) j * 8), xn + j * 8);
    acc = warp_sum(acc);
    if (lane != 0) return;
    if (inject_block) {
        a.inject_out[row] = acc;
    } else {
        const float x = acc / (float) HC;
        a.lo[row] = x / (1.0f + __expf(-x));
    }
}

template <bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_up_kernel(FusedGrArgs a) {
    __shared__ __align__(16) float lo[LR];
    __shared__ float g[HC][UP_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP_COLS;
    for (int k = t; k < LR; k += THREADS) lo[k] = a.lo[k];
    __syncthreads();
    // 128 rows (4 streams x 32 columns), 16 per warp: 320 bf16 = 40 chunks of 8.
    for (int r = warp; r < HC * UP_COLS; r += WARPS) {
        const int c = r / UP_COLS, dd = r - c * UP_COLS, i = c * N + d0 + dd;
        const bool q8 = Q8;
        float acc = dotw<Q8>(q8, ldw<Q8>(a.w_up, a.s_up, (size_t) i * LR + (size_t) lane * 8), lo + lane * 8);
        if (lane < LR / 8 - 32)
            acc += dotw<Q8>(q8, ldw<Q8>(a.w_up, a.s_up, (size_t) i * LR + (size_t) (32 + lane) * 8), lo + (32 + lane) * 8);
        acc = warp_sum(acc);
        if (lane == 0) {
            float rv = a.R[i];
            if (a.apply) {
                rv = fmaf(a.bo_prev[d0 + dd], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                a.R_out[i] = rv;                       // this block owns column d0+dd of every stream
            }
            const float x = rv * a.w_norm[i] * a.rs[c];
            g[c][dd] = x * sigmoidf_(acc);
        }
    }
    __syncthreads();
    if (t < UP_COLS) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[c][t];
        a.mixed[d0 + t] = s / (float) HC;
    }
}

// ================================ plan v0.3 P6: T tokens, one weight read ================================
struct GrMulti {
    FusedGrArgs a[kFusedGrMaxT];
    float* xn;
    int T;
};


// S26 STRATA_QFUSE=1: the q8_1 image of `mixed`, written by the up kernels below. A q8_1 block is 32 columns and an
// up block owns UPM_COLS = 16, so the second of the two blocks that own a 32-column group (a per-group counter,
// incremented after the block's writes are fenced, reset by that block for the next launch) reads the 32 values back
// and quantizes them with native_quantize_q8_1_kernel's quantizer: one warp per token, the same XOR-tree max and sum,
// d = amax / 127, roundf(x / d), ds = (d, sum) - the bytes the separate launch writes.
struct GrQ81 { half2 ds; int8_t qs[32]; };
static_assert(2 * 16 == 32, "two up blocks per q8_1 group");
__device__ __forceinline__ void gr_q8_tail(const GrMulti& m, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.a[0].q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == 1u;
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp >= m.T) return;
    const int c0 = (d0 / 32) * 32;
    const float xi = *reinterpret_cast<const volatile float*>(m.a[warp].mixed + c0 + lane);
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));   // #606: as native_quantize_q8_1_kernel - finite blocks bit for bit
    const int8_t q = q8_1_quant(xi, d, amax);
    GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + c0 / 32;
    y->qs[lane] = q;
    if (lane == 0) y->ds = q8_1_ds(d, sum);   // #606: clamped scale/sum - an unclamped pair NaN-poisons the dot path
}
// Step 1 of `gr_down_kernel`, one block per token, same threads and reduction order: rs[t] and xn[t] to global.
__global__ void __launch_bounds__(THREADS) gr_norm_multi_kernel(GrMulti m) {
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = t * 4; i < D; i += THREADS * 4) {
        const int c = i / N, d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw[c], r.x); r.y = fmaf(b.y, gw[c], r.y);
            r.z = fmaf(b.z, gw[c], r.z); r.w = fmaf(b.w, gw[c], r.w);
        }
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        a.rs[t] = s_rs[t];
    }
    __syncthreads();
    for (int i = t; i < D; i += THREADS) xn[i] *= s_rs[i / N];
}

// Step 2 of `gr_down_kernel` for T tokens.  One warp per row (so each lane accumulates the same chunks in the
// same order as the single-token kernel); per tile the lane's weight chunks are loaded BEFORE the activation
// tile is staged, so the DRAM and L2 traffic are in flight together.
//
// TILEV = xn floats per token staged at a time.  The tile only changes the staging granularity: the lane's chunk
// order (lane + 32*q within the tile, tiles ascending) is strictly increasing for either value, so the results are
// bitwise identical to `gr_down_kernel` for both.  2560 stages 320 chunks of 8 per tile (10 per lane); cards whose
// opt-in below 8 * 2560 * 4 B slices the tokens - sm_75 (64 KiB) carries 6 tokens of it - run TILEV 1280 instead,
// which fits all eight tokens in one 40 KiB launch and stages 160 chunks of 8 (5 per lane, half the registers held
// for the weight prefetch); smaller tiles raise how many blocks share an SM (the 41-block grid), e.g. three blocks
// of four tokens instead of one on sm_75.
template <int TILEV, int MAX_T = kFusedGrMaxT, bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_down_multi_kernel(GrMulti m) {
    constexpr int TQ = TILEV / 8 / 32;      // uint4 weight chunks per lane per tile
    extern __shared__ __align__(16) float tile[];   // [T][TILEV]
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wmat = inject_block ? m.a[0].w_inject : m.a[0].w_down;
    const float* sq = (Q8 && !inject_block) ? m.a[0].s_down : nullptr;   // the inject rows stay bf16
    const bool q8 = Q8 && !inject_block;
    const size_t row0 = (size_t) (active ? row : 0) * D;
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
    for (int base = 0; base < D; base += TILEV) {
        uint4 wv[TQ];
        if (active) {
#pragma unroll
            for (int q = 0; q < TQ; ++q) wv[q] = ldw<Q8>(wmat, sq, row0 + (size_t) base + (size_t) (lane + 32 * q) * 8);
        }
        __syncthreads();                                   // the previous tile is consumed
        const float4* src4 = reinterpret_cast<const float4*>(m.xn);
        float4* tile4 = reinterpret_cast<float4*>(tile);
        for (int i = t; i < T * (TILEV / 4); i += THREADS) {
            const int k = i / (TILEV / 4), off = i - k * (TILEV / 4);
            tile4[i] = src4[((size_t) k * D + base) / 4 + off];
        }
        __syncthreads();
        if (!active) continue;
#pragma unroll
        for (int q = 0; q < TQ; ++q) {
            const int j = lane + 32 * q;
#pragma unroll
            for (int k = 0; k < MAX_T; ++k)
                if (k < T) acc[k] += dotw<Q8>(q8, wv[q], tile + k * TILEV + j * 8);
        }
    }
    if (!active) return;
    float s[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) s[k] = k < T ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (k >= T || lane != k) continue;
        if (inject_block) {
            m.a[k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

constexpr int UPM_COLS = 16;                      // columns per block (x 4 streams = 64 rows, 8 per warp)
constexpr int UPM_BLOCKS = N / UPM_COLS;          // 160

// `gr_up_kernel` for T tokens: each row of w_up read once; the T dots reduced by xor so every lane holds every
// sum, and lane k runs token k's epilogue - the T epilogues in parallel instead of one after another.
template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false, bool Q8 = false>
__global__ void __launch_bounds__(THREADS) gr_up_multi_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        uint4 qa = make_uint4(0, 0, 0, 0), qb = make_uint4(0, 0, 0, 0);
        Bf16x8 wa{}, wb{};
        if constexpr (Q8) {
            qa = ldw<true>(m.a[0].w_up, m.a[0].s_up, (size_t) i * LR + (size_t) lane * 8);
            if (lane < LR / 8 - 32) qb = ldw<true>(m.a[0].w_up, m.a[0].s_up, (size_t) i * LR + (size_t) (32 + lane) * 8);
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            wa = unpack8(__ldg(w4 + lane));
            wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        }
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc;
            if constexpr (Q8) {
                acc = dotw<true>(true, qa, lo[k] + lane * 8);
                if (lane < LR / 8 - 32) acc += dotw<true>(true, qb, lo[k] + (32 + lane) * 8);
            } else {
                acc = dot8u_ptr(wa, lo[k] + lane * 8);
                if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            }
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}

// 149-cuda: the same up projection with one warp per row instead of eight rows per warp.  A block still covers
// all HC streams x a few columns, so the cross-stream sum stays in shared memory, and every row's dot, xor tree
// and epilogue are gr_up_multi_kernel's - bitwise the same outputs.  8 warps cover 2 columns x 4 streams (8
// rows), so the grid grows from UPM_BLOCKS (160) to N/2 (1280): the card's SMs get ~8x the warps, which is what
// this read is short of on a 12.0 card (160 blocks do not fill 192 SMs; measured 2.6 ms per round for 1.26 GB,
// about 0.5 TB/s).  Not used when the S26 q8_1 tail is on (its counter assumes UPM_COLS columns a block).
constexpr int UPW_COLS = 2;
constexpr int UPW_BLOCKS = N / UPW_COLS;

/// STRATA_GR_UP_WIDE: the wide up read.  ON BY DEFAULT on a 12.0 card (sm120_series.hpp; STRATA_SM120_PERF=0 or
/// STRATA_GR_UP_WIDE=0 turns it off, =1 forces it on any card).  Measured on the RTX PRO 5000 (IQ3_S, all experts
/// resident, 5 interleaved pairs of fresh engines): story 197.6 -> 201.3 tok/s (+1.9%), code 243.5 -> 245.1 (+0.7%),
/// the produced token ids identical in 6/6 runs; the isolated read (fused_gr_bench) is bitwise the old kernel's.
bool gr_up_wide_on() {
#if defined(__HIPCC__)
    // A HIP build never takes it: gfx1200 / gfx1201 report compute capability 12.0 too, and sm120_default() would turn the
    // CUDA-measured kernel on there (unmeasured on AMD).  The persistent HC read is the HIP card's own opt-in.
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_GR_UP_WIDE");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = strata::gr_up_wide_default(false, major, minor, strata::qwen_defaults_026()) ? 2 : 1;
        cudaGetLastError();   // drop what an attribute query on a CPU-only box leaves behind
    }
    return per_dev[dev] == 2;
#endif
}

template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS) gr_up_wide_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][UPW_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPW_COLS;
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    if (warp < HC * UPW_COLS) {
        const int c = warp / UPW_COLS, dd = warp - c * UPW_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        const Bf16x8 wa = unpack8(__ldg(w4 + lane));
        const Bf16x8 wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc = dot8u_ptr(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPW_COLS; i += THREADS) {
        const int k = i / UPW_COLS, col = i - k * UPW_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}

// Turing (sm_75): gr_up_multi_kernel's rows, sums and epilogue with the latency taken out of the warp's chain.  A warp's
// 8 rows of w_up are all loaded before any dot (was: one row's load after the previous row's epilogue: ~9k of the
// warp's ~22k cycles were waits on memory, ncu on an RTX 2080 Ti); a token's 8 activations per lane are read from
// shared memory once for the 8 rows; and the 8 rows' xor reductions run interleaved (8 independent shuffles per stage
// instead of one chain of 5 per row).  A row's last 8 chunks (lanes 0-7 of gr_up_multi_kernel) are held 4 rows to a
// uint4 - lane 8 i + j holds chunk 32 + j of row i - and their dot is shuffled to lane j before it is added, so lane j
// still sums its two dots in gr_up_multi_kernel's order.  Every row's lane sums, xor tree and epilogue are
// gr_up_multi_kernel's: the same bits.  STRATA_GR_UP75=0 keeps gr_up_multi_kernel.
template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS, 4) gr_up75_kernel(GrMulti m) {
    constexpr int RPW = HC * UPM_COLS / WARPS;    // 8 rows per warp: row r = warp + WARPS i -> stream i / 2
    static_assert(RPW == 8 && UPM_COLS == 2 * WARPS && HC == 4, "geometry");   // the tail of 8 chunks (LR == 320) is checked where the kernel is launched (up75_on)
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    const int tj = lane & 7, ti = lane >> 3;       // tail: chunk 32 + tj of row 4 b + ti
    float mine[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) mine[i] = 0.0f;
#pragma unroll
    for (int bt = 0; bt < 2; ++bt) {               // two batches of 4 rows: 4 loads in flight, registers for 4 blocks
        uint4 wa[4], wt;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = 4 * bt + i, c = r >> 1, dd = warp + WARPS * (r & 1), row = c * N + d0 + dd;
            wa[i] = __ldg(reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) row * LR) + lane);
        }
        {
            const int r = 4 * bt + ti, c = r >> 1, dd = warp + WARPS * (r & 1), row = c * N + d0 + dd;
            wt = __ldg(reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) row * LR) + 32 + tj);
        }
        if (bt == 0) {
            for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
            __syncthreads();
        }
#pragma unroll 1
        for (int k = 0; k < T; ++k) {
            const float4* la = reinterpret_cast<const float4*>(lo[k] + lane * 8);
            const float4* lb = reinterpret_cast<const float4*>(lo[k] + (32 + tj) * 8);
            const float tb = dot8u(unpack8(wt), lb[0], lb[1]);
            const float4 x0 = la[0], x1 = la[1];
            float p[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float b = __shfl_sync(0xffffffffu, tb, i * 8 + tj);
                float acc = dot8u(unpack8(wa[i]), x0, x1);
                if (lane < 8) acc += b;
                p[i] = acc;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
                for (int i = 0; i < 4; ++i) p[i] += __shfl_xor_sync(0xffffffffu, p[i], o);
            }
            if (lane == k) {
#pragma unroll
                for (int i = 0; i < 4; ++i) mine[4 * bt + i] = p[i];
            }
        }
    }
    if (lane < T) {
        const FusedGrArgs& a = m.a[lane];
        const bool apply = a.apply;
        float rv[RPW], wn[RPW], bo[RPW];
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int c = i >> 1, dd = warp + WARPS * (i & 1), row = c * N + d0 + dd;
            rv[i] = a.R[row];
            wn[i] = a.w_norm[row];
            bo[i] = apply ? a.bo_prev[d0 + dd] : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int c = i >> 1, dd = warp + WARPS * (i & 1), row = c * N + d0 + dd;
            float x0 = rv[i];
            if (apply) {
                x0 = fmaf(bo[i], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), x0);
                a.R_out[row] = x0;
            }
            const float x = x0 * wn[i] * a.rs[c];
            g[lane][c][dd] = x * sigmoidf_(mine[i]);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE, as gr_up_multi_kernel
}


// 143-amdk (STRATA_QFUSE_HC): gr_up_multi_kernel with 32 columns a block (512 threads, 80 blocks, the same 8 rows a warp), so a block owns a whole
// q8_1 group of `mixed` and writes its image itself.  STRATA_QFUSE's version (16 columns a block) needs a counter, two fences and a last block
// to finish the group; this one needs none.  Every row's math is gr_up_multi_kernel's.  Needs q8_mixed set for every token.
constexpr int Q32_COLS = 32, Q32_THREADS = 512, Q32_WARPS = Q32_THREADS / 32, Q32_BLOCKS = N / Q32_COLS;
template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(Q32_THREADS) gr_up_q32_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float g[MAX_T][HC][Q32_COLS];
    __shared__ float mixed_s[MAX_T][Q32_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * Q32_COLS;
    for (int i = t; i < T * LR; i += Q32_THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    for (int r = warp; r < HC * Q32_COLS; r += Q32_WARPS) {
        const int c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        const Bf16x8 wa = unpack8(__ldg(w4 + lane));
        const Bf16x8 wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc = dot8u_ptr(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * Q32_COLS; i += Q32_THREADS) {
        const int k = i / Q32_COLS, col = i - k * Q32_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        const float v = s / (float) HC;
        m.a[k].mixed[d0 + col] = v;
        mixed_s[k][col] = v;
    }
    __syncthreads();
    // the block owns the whole q8_1 group (32 columns): quantize it here, no counter, no fence.  One warp a token, the
    // quantizer of gr_q8_tail (native_quantize_q8_1's: XOR-tree max and sum, d = amax / 127, roundf(x / d)).
    if (warp < T) {
        const float xi = mixed_s[warp][lane];
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + d0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}



// ================================ hc read v3 (opt-in: STRATA_GR_V3=1) - two kernels, stream-split ================
// The norm kernel runs on only T blocks (~16 us of pure latency per call) and `down` on 41 blocks (~280 GB/s).
// v3: `down` is split over (row group, stream[, column half]) = 164 or 328 blocks; each block stages its slice of
// R' * w_norm for the T tokens, reduces that slice's sum of squares itself, and writes UNSCALED partial dots.  The
// rms scale is per stream, so  w_down . xn = sum_c rs[c] * (w_down[:, c] . (R'[c] * w_norm[c]))  - `up` applies it
// in its prologue (lo, inject, rs).  Same maths, ANOTHER SUMMATION ORDER: not bitwise the default kernels, hence
// opt-in.  Dynamic shared memory is T * (N / S) floats: S (1 or 2 column halves) is the smallest that fits the
// card's opt-in limit at kFusedGrMaxT tokens (Ampere 99 KB: S = 1; Turing / HIP 64 KB: S = 2); a card where
// neither fits keeps the default kernels.
constexpr int PR = LR + HC;                        // partial rows per (token, stream): 320 down + 4 inject

// BW-DENSE (STRATA_GR_V3_PF): the v3 kernels issue their weight loads FIRST, into registers, so the DRAM fetch overlaps the
// prologue (gr_down: staging R / bo / w_norm into shared memory; gr_up: the partial sums -> lo) instead of starting behind it.
// The same loads, the same values, the same arithmetic in the same order: bitwise the kernels without it (gr_v3_screen).
// ld.global.nc as a volatile asm so the compiler cannot sink the load back to its first use, behind the barrier.
__device__ __forceinline__ uint4 ldg_v4(const uint4* p) {
#if defined(__HIPCC__)
    return *p;   // (PTX does not exist on HIP; the plain load)
#else
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#endif
}
constexpr int TQ3 = N / 8 / 32;                    // uint4 weight chunks per lane in one stream's slice (10)

// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the staging's loads (R, bo, w_norm of every token) before using any
// of them; bit 1 loads the warp's weight row into registers first. R2V == 1, S == 1 only.
// RB (DF2-MORE, STRATA_GR_V3_PF bit 7 (windows of 5+ rows, 2 rows a warp) / bit 8 (4 rows, any window), R2V > 1 only, bitwise the RB = false kernel): the dot phase loops over the lane's chunks first, then the tokens, then
// the warp's R2V rows, so a token's 8 activations are read from shared memory once for all R2V rows (it was once per row).  Each (row, token) accumulator
// adds the same chunk dots in the same ascending order, then the same warp reduction.
template <int S, int MAX_T = kFusedGrMaxT, bool EXACT_T = false, int R2V = 1, int PF = 0, bool RB = false>
__global__ void __launch_bounds__(THREADS) gr_down_v3_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    extern __shared__ __align__(16) float xs[];    // [T][N / S]
    constexpr int R2 = R2V;                        // down rows per warp (R2V > 1: fewer blocks, each stages its stream slice once for R2V x the rows; the same dots)
    __shared__ float red[WARPS][MAX_T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    // S = 2: each stream's 2560 columns in two halves (blockIdx.y = stream * S + half): twice the blocks
    constexpr int SL = N / S, TQS = SL / 8 / 32;
    const int rg = blockIdx.x, c = blockIdx.y / S, h = blockIdx.y - (blockIdx.y / S) * S;
    constexpr int NDB = LR / (WARPS * R2);          // down row blocks per stream; block NDB = the inject rows
    const bool inject_block = rg == NDB;
    // warp w owns rows row0 + w * R2 + r (r < R2); the inject block: warps 0-3, one row each
    const int row0 = inject_block ? warp : (rg * WARPS + warp) * R2;
    const int nrows = inject_block ? ((m.a[0].w_inject != nullptr && warp < HC) ? 1 : 0) : R2;
    const bool active = nrows > 0;
    const uint16_t* wbase = inject_block ? m.a[0].w_inject : m.a[0].w_down;
    uint4 wq[(PF & 2) ? TQS : 1];   // PF bit 1: this warp's row of weights, loaded before the staging below
    if constexpr (PF != 0) static_assert(R2V == 1 && S == 1, "the prefetch variants are for the one-row-a-warp kernels");
    if constexpr ((PF & 2) != 0) {
        if (active) {
            const uint4* w4 = reinterpret_cast<const uint4*>(wbase + (size_t) row0 * D + (size_t) c * N + (size_t) h * SL);
#pragma unroll
            for (int q = 0; q < TQS; ++q) wq[q] = ldg_v4(w4 + lane + 32 * q);
        }
    }
    float ssp[MAX_T];
    if constexpr ((PF & 1) != 0) {
        // the same per-thread sums in the same order (items i = t, t + THREADS, ... ascending, tokens in order), with the
        // loads of a group of tokens in flight together instead of one dependent L2 round trip per item
        constexpr int NI = (SL / 4 + THREADS - 1) / THREADS;
        constexpr int TG = MAX_T < 4 ? MAX_T : 4;
        float4 gv[NI];
#pragma unroll
        for (int ii = 0; ii < NI; ++ii) {
            const int i = t + ii * THREADS;
            gv[ii] = i < SL / 4 ? reinterpret_cast<const float4*>(m.a[0].w_norm + (size_t) c * N + (size_t) h * SL)[i] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int k0 = 0; k0 < MAX_T; k0 += TG) {
            float4 rv[TG][NI], bv[TG][NI];
#pragma unroll
            for (int kk = 0; kk < TG; ++kk) {
                const int k = k0 + kk;
                if (k >= MAX_T || (!EXACT_T && k >= T)) continue;
                const FusedGrArgs& a = m.a[k];
                const float4* R4 = reinterpret_cast<const float4*>(a.R + (size_t) c * N + (size_t) h * SL);
                const float4* B4 = reinterpret_cast<const float4*>(a.bo_prev + (size_t) h * SL);
#pragma unroll
                for (int ii = 0; ii < NI; ++ii) {
                    const int i = t + ii * THREADS;
                    rv[kk][ii] = i < SL / 4 ? R4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
                    bv[kk][ii] = (a.apply && i < SL / 4) ? B4[i] : make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
#pragma unroll
            for (int kk = 0; kk < TG; ++kk) {
                const int k = k0 + kk;
                if (k >= MAX_T) continue;
                ssp[k] = 0.0f;
                if (!EXACT_T && k >= T) continue;
                const FusedGrArgs& a = m.a[k];
                const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
                float4* X4 = reinterpret_cast<float4*>(xs + (size_t) k * SL);
#pragma unroll
                for (int ii = 0; ii < NI; ++ii) {
                    const int i = t + ii * THREADS;
                    if (i < SL / 4) {
                        float4 r = rv[kk][ii];
                        if (a.apply) {
                            const float4 b = bv[kk][ii];
                            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                        }
                        const float4 g = gv[ii];
                        ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                        X4[i] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                    }
                }
            }
        }
    } else {
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        ssp[k] = 0.0f;
        if (!EXACT_T && k >= T) continue;
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        const float4* R4 = reinterpret_cast<const float4*>(a.R + (size_t) c * N + (size_t) h * SL);
        const float4* G4 = reinterpret_cast<const float4*>(a.w_norm + (size_t) c * N + (size_t) h * SL);
        const float4* B4 = reinterpret_cast<const float4*>(a.bo_prev + (size_t) h * SL);
        float4* X4 = reinterpret_cast<float4*>(xs + (size_t) k * SL);
        for (int i = t; i < SL / 4; i += THREADS) {
            float4 r = R4[i];
            if (a.apply) {
                const float4 b = B4[i];
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = G4[i];
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            X4[i] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    }
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if (!EXACT_T && k >= T) break;
        const float v = warp_sum(ssp[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float sum = 0.0f;
        for (int w = 0; w < WARPS; ++w) sum += red[w][t];
        ssg[(t * HC + c) * S + h] = sum;
    }
    if (!active) return;
    if constexpr (RB && R2V > 1) {
        static_assert(S == 1 && EXACT_T && PF == 0, "the register-blocked down dots are for the exact-T, one-half, plain-staging kernels");
        float accr[R2][MAX_T];
#pragma unroll
        for (int r = 0; r < R2; ++r)
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) accr[r][k] = 0.0f;
        const uint4* w4r[R2];
#pragma unroll
        for (int r = 0; r < R2; ++r)
            w4r[r] = reinterpret_cast<const uint4*>(wbase + (size_t) (row0 + (r < nrows ? r : 0)) * D + (size_t) c * N + (size_t) h * SL);
        uint4 wch[R2][TQS];
#pragma unroll
        for (int q = 0; q < TQS; ++q)
#pragma unroll
            for (int r = 0; r < R2; ++r) wch[r][q] = __ldg(w4r[r] + lane + 32 * q);
#pragma unroll
        for (int q = 0; q < TQS; ++q) {
            const int j = lane + 32 * q;
            Bf16x8 wv[R2];
#pragma unroll
            for (int r = 0; r < R2; ++r) wv[r] = unpack8(wch[r][q]);
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                const float4* x4 = reinterpret_cast<const float4*>(xs + (size_t) k * SL + j * 8);
                const float4 x0 = x4[0], x1 = x4[1];
#pragma unroll
                for (int r = 0; r < R2; ++r) accr[r][k] += dot8u(wv[r], x0, x1);
            }
        }
#pragma unroll
        for (int r = 0; r < R2; ++r) {
            if (r >= nrows) break;
            const int prow = inject_block ? LR + warp : row0 + r;
            if constexpr (MAX_T >= 5 && MAX_T <= 8) {
                float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) accs[k] = accr[r][k];
                const float d8 = warp_sum8(accs, lane);
                const int k = (lane >> 2) & 7;
                if ((lane & 3) == 0 && k < MAX_T) part[(((size_t) k * HC + c) * S + h) * PR + prow] = d8;
            } else {
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    const float v = warp_sum(accr[r][k]);
                    if (lane == 0) part[(((size_t) k * HC + c) * S + h) * PR + prow] = v;
                }
            }
        }
        return;
    }
#pragma unroll
    for (int r = 0; r < R2; ++r) {
        if (r >= nrows) break;
        const uint4* w4 = reinterpret_cast<const uint4*>(wbase + (size_t) (row0 + r) * D + (size_t) c * N + (size_t) h * SL);
        float acc[MAX_T];
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int q = 0; q < TQS; ++q) {
            const int j = lane + 32 * q;
            Bf16x8 wvq;
            if constexpr ((PF & 2) != 0) wvq = unpack8(wq[q]);
            else wvq = unpack8(__ldg(w4 + j));
#pragma unroll
            for (int k = 0; k < MAX_T; ++k)
                if (EXACT_T || k < T) acc[k] += dot8u_ptr(wvq, xs + (size_t) k * SL + j * 8);
        }
        const int prow = inject_block ? LR + warp : row0 + r;
        if constexpr (EXACT_T && MAX_T >= 5 && MAX_T <= 8) {   // warp_sum8: token k's total sits in lanes 4k..4k+3
            float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) accs[k] = acc[k];
            const float d8 = warp_sum8(accs, lane);
            const int k = (lane >> 2) & 7;
            if ((lane & 3) == 0 && k < MAX_T) part[(((size_t) k * HC + c) * S + h) * PR + prow] = d8;
        } else {
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[(((size_t) k * HC + c) * S + h) * PR + prow] = v;
        }
        }
    }
}

// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the loads of the partial sums and of every row's R / w_norm / bo / inj before
// their first use (the in-place store of R in the row loop otherwise ends each row's loads at a full latency); bit 1 loads the
// warp's w_up rows first. S == 1, EXACT_T only.
// PF (BW-DENSE, bitwise the PF = 0 kernel): bit 0 issues the loads of the partial sums and of every row's R / w_norm / bo / inj before
// their first use (the in-place store of R in the row loop otherwise ends each row's loads at a full latency); bit 1 loads the
// warp's w_up rows first. S == 1, EXACT_T only.
template <int S, int MAX_T = kFusedGrMaxT, bool EXACT_T = false, int PF = 0>
__global__ void __launch_bounds__(THREADS) gr_up_v3_kernel(GrMulti m, const float* __restrict__ part,
                                                           const float* __restrict__ ssg) {
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ float rsS[MAX_T][HC];
    __shared__ float g[MAX_T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    constexpr int RPW = HC * UPM_COLS / WARPS;     // 8 rows per warp
    uint4 pwa[(PF & 2) ? RPW : 1], pwb[(PF & 2) ? RPW : 1];   // PF bit 1: the warp's 8 rows of w_up, loaded before the prologue
    if constexpr (PF != 0) static_assert(S == 1 && EXACT_T, "the prefetch variants are for the exact-T, one-half kernels");
    if constexpr ((PF & 2) != 0) {
#pragma unroll
        for (int q = 0; q < RPW; ++q) {
            const int r = warp + q * WARPS;
            const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            pwa[q] = ldg_v4(w4 + lane);
            pwb[q] = lane < LR / 8 - 32 ? ldg_v4(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
        }
    }
    constexpr int NIT = (MAX_T * LR + THREADS - 1) / THREADS;
    float ppv[(PF & 1) ? NIT : 1][HC];                        // PF bit 0: the partial sums lo is built from
    float prv[(PF & 1) ? RPW : 1], pwn[(PF & 1) ? RPW : 1], pbo[(PF & 1) ? RPW : 1], pip[(PF & 1) ? RPW : 1];
    if constexpr ((PF & 1) != 0) {
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const int i = t + it * THREADS;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                ppv[it][c] = 0.0f;
                if (i < MAX_T * LR) {
                    const int k = i / LR, r = i - k * LR;
                    ppv[it][c] = part[(((size_t) k * HC + c) * S + 0) * PR + r];
                }
            }
        }
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
#pragma unroll
            for (int q = 0; q < RPW; ++q) {
                const int r = warp + q * WARPS;
                const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
                prv[q] = a.R[i];
                pwn[q] = a.w_norm[i];
                pbo[q] = 0.0f;
                pip[q] = 0.0f;
                if (a.apply) { pbo[q] = a.bo_prev[d0 + dd]; pip[q] = a.inj_prev[c]; }
            }
        }
    }
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int h = 0; h < S; ++h) ss += ssg[t * S + h];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    if constexpr ((PF & 1) != 0) {
#pragma unroll
        for (int it = 0; it < NIT; ++it) {
            const int i = t + it * THREADS;
            if (i < MAX_T * LR) {
                const int k = i / LR, r = i - k * LR;
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    float p = 0.0f;
                    p += ppv[it][c];
                    sum = fmaf(rsS[k][c], p, sum);
                }
                const float x = sum / (float) HC;
                lo[k][r] = x / (1.0f + __expf(-x));
            }
        }
    } else
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int h = 0; h < S; ++h) p += part[(((size_t) k * HC + c) * S + h) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        const float x = sum / (float) HC;
        lo[k][r] = x / (1.0f + __expf(-x));
    }
    if (blockIdx.x == 0 && t < T * HC) {
        const int k = t / HC, cc = t - k * HC;
        if (m.a[k].w_inject != nullptr) {
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int h = 0; h < S; ++h) p += part[(((size_t) k * HC + c) * S + h) * PR + LR + cc];
                sum = fmaf(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[cc] = sum;
        }
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        const int r = warp + q * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        Bf16x8 wa, wb;
        if constexpr ((PF & 2) != 0) {
            wa = unpack8(pwa[q]);
            wb = unpack8(pwb[q]);
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
            wa = unpack8(__ldg(w4 + lane));
            wb = unpack8(lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0));
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            apply = a.apply;
            if constexpr ((PF & 1) != 0) { rv = prv[q]; wn = pwn[q]; bo = pbo[q]; ip = pip[q]; }
            else {
                rv = a.R[i];
                wn = a.w_norm[i];
                if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
            }
        }
        float mine = 0.0f;
        if constexpr (EXACT_T && MAX_T >= 5 && MAX_T <= 8) {   // the tokens' warp sums together (warp_sum8, missing tokens 0): the same bits
            float accs[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                float acc = dot8u_ptr(wa, lo[k] + lane * 8);
                if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
                accs[k] = acc;
            }
            const float d8 = warp_sum8(accs, lane);
            mine = __shfl_sync(0xffffffffu, d8, (lane & 7) << 2);
        } else {
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (!EXACT_T && k >= T) break;
            float acc = dot8u_ptr(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8u_ptr(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[lane][c];
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
}
// ================================ #315: split / staged - the same arithmetic, split differently ==================
// The multi read's variants beside the plain read (0.1.31's default; not main's opt-in STRATA_GR_V3 read, which sums
// in another order).  Every variant computes each output with exactly the plain read's operations in its order (so
// bitwise the plain read and the single-token read); only who does what, and when, changes.  `fused_gr_check`
// compares them on the card before a verify window uses them (STRATA_HC_SPLIT below).
//  - the norm (split and staged): one block per token AND stream instead of one per token.  Each thread visits
//    exactly the elements, in the order, it visited for that stream in the plain read, so every sum of squares and rs
//    is the same; it stores R' * w_norm and scales it in place, with the plain read's two roundings.
//    Before this scratch reuse, the split norm measured 0.23 ms per 4-token round (96 launches) on an RTX 4080
//    SUPER, compared with 0.58 ms for the plain read's norm.
//  - the down projection, split: the plain read's kernel.
//  - the down projection, staged: the plain read's 8 rows per block and lane order, but the activations arrive by
//    cp.async in half-stream tiles, two in flight, so no thread waits on a chain of loads, and they sit in shared
//    memory as two planes (floats 0-3 and 4-7 of every 8), so a warp's reads hit no bank twice.  The next tile's
//    weights are loaded while the current one is used.  A tile is 160 = 5 x 32 chunks of 8, so a lane still
//    accumulates its chunks lane + 32 q in ascending order, as in the plain read with either tile.  Before sm_80
//    (and on HIP) the staging is a plain copy: the same bits, only not asynchronous.
constexpr int kHcPlain = 1, kHcSplit = 2, kHcStaged = 3;
constexpr int H_TILE = N / 2;                         // staged tile: half a stream = 160 chunks of 8, 5 per lane (1280 for Flash-Next)
constexpr int HQ = H_TILE / 8 / 32;
constexpr int N_HTILES = D / H_TILE;                  // 8
static_assert(N % H_TILE == 0 && N % 512 == 0, "a staged tile never straddles two streams");
static_assert(H_TILE % 256 == 0, "a staged tile holds whole rounds of 32 chunks: the plain read's lane order");

__global__ void __launch_bounds__(THREADS) gr_norm_split_kernel(GrMulti m) {
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    const FusedGrArgs& a = m.a[blockIdx.x];
    const int c = blockIdx.y;
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss = 0.0f;
    for (int i = t * 4; i < D; i += THREADS * 4) {
        if (i / N != c) continue;                       // another stream's element: another block's
        const int d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        ss += sq;
        // Retain the unscaled product in the existing scratch instead of reloading R
        // and recomputing the pending write after the reduction.
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    __syncthreads();
    const float rs = s_rs;
    for (int d = t; d < N; d += THREADS) xn[c * N + d] *= rs;
}

// 143-amdk: gr_norm_split_kernel with the loads of a thread's (at most three) float4 issued together and the scaled
// product written once from registers.  The same elements go through the same operations in the same order (the
// thread's own sum of squares ascends in k; the warp sum, part[] sum and rsqrt are the kernel's), so rs and xn are
// bitwise the same; what goes is the loop's one-iteration-at-a-time loads and the second pass that read xn back from
// global memory (a write, a barrier, a read: two memory latencies).
__global__ void __launch_bounds__(THREADS) gr_norm_split_fast_kernel(GrMulti m) {
    __shared__ float part[WARPS];
    __shared__ float s_rs;
    const FusedGrArgs& a = m.a[blockIdx.x];
    const int c = blockIdx.y;
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    // the thread's float4 of stream c: i = 4 t + 1024 k in [c N, (c + 1) N), ascending k; N / 1024 = 2.5 -> at most 3
    constexpr int KS = 3;
    int k0 = (c * N - 4 * t + THREADS * 4 - 1) / (THREADS * 4);
    if (k0 < 0) k0 = 0;
    float4 r[KS], g[KS];
    bool ok[KS];
#pragma unroll
    for (int j = 0; j < KS; ++j) {
        const int i = t * 4 + (k0 + j) * THREADS * 4;
        ok[j] = i < (c + 1) * N;
        if (ok[j]) {
            r[j] = *reinterpret_cast<const float4*>(a.R + i);
            g[j] = *reinterpret_cast<const float4*>(a.w_norm + i);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (i - c * N));
                r[j].x = fmaf(b.x, gw, r[j].x); r[j].y = fmaf(b.y, gw, r[j].y);
                r[j].z = fmaf(b.z, gw, r[j].z); r[j].w = fmaf(b.w, gw, r[j].w);
            }
        }
    }
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < KS; ++j) {
        if (ok[j]) {
            const float sq = r[j].x * r[j].x + r[j].y * r[j].y + r[j].z * r[j].z + r[j].w * r[j].w;
            ss += sq;
            r[j] = make_float4(r[j].x * g[j].x, r[j].y * g[j].y, r[j].z * g[j].z, r[j].w * g[j].w);
        }
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    __syncthreads();
    const float rs = s_rs;
#pragma unroll
    for (int j = 0; j < KS; ++j)
        if (ok[j])
            *reinterpret_cast<float4*>(xn + t * 4 + (k0 + j) * THREADS * 4) =
                make_float4(r[j].x * rs, r[j].y * rs, r[j].z * rs, r[j].w * rs);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)
#define STRATA_GR_CP_ASYNC 1
#endif
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
#if defined(STRATA_GR_CP_ASYNC)
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gmem) : "memory");
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_async_wait1() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_async_wait0() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

// `dot8` with its 8 activations as two float4: the same eight fmaf in the same order
__device__ __forceinline__ float dot8v(const uint4 w, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(__uint_as_float(w.x << 16), x0.x, acc);
    acc = fmaf(__uint_as_float(w.x & 0xffff0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(w.y << 16), x0.z, acc);
    acc = fmaf(__uint_as_float(w.y & 0xffff0000u), x0.w, acc);
    acc = fmaf(__uint_as_float(w.z << 16), x1.x, acc);
    acc = fmaf(__uint_as_float(w.z & 0xffff0000u), x1.y, acc);
    acc = fmaf(__uint_as_float(w.w << 16), x1.z, acc);
    acc = fmaf(__uint_as_float(w.w & 0xffff0000u), x1.w, acc);
    return acc;
}

// Stage tile `h` of every token into `buf`: [T][2 planes][160 chunks] float4, plane 0 = floats 0-3 of a chunk.
__device__ __forceinline__ void stage_htile(const GrMulti& m, int T, int h, float4* buf, int t, int k0 = 0) {
    for (int i = t; i < T * (H_TILE / 4); i += THREADS) {
        const int k = i / (H_TILE / 4), s4 = i - k * (H_TILE / 4);   // s4: float4 of the tile, chunk s4/2, half s4&1
        const float* src = m.xn + (size_t) (k0 + k) * D + (size_t) h * H_TILE + (size_t) s4 * 4;
        cp_async16(buf + (size_t) k * (H_TILE / 4) + (s4 & 1) * (H_TILE / 8) + (s4 >> 1), src);
    }
}

template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS) gr_down_staged_kernel(GrMulti m) {
    extern __shared__ __align__(16) float4 hbuf[];      // 2 buffers x [T][2][160] float4
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    // sm_75: a launch of EXACT_T groups of MAX_T tokens, one per blockIdx.y (gridDim.y 1: the whole launch); every
    // (row, token) is summed by one warp exactly as before - only more blocks share the card (#down-tg)
    const int k0 = EXACT_T ? (int) blockIdx.y * MAX_T : 0;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    const size_t buf_f4 = (size_t) T * (H_TILE / 4);    // float4 per buffer (the second one follows the first)
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
    uint4 wv[HQ], wnext[HQ];
    if (active) {
#pragma unroll
        for (int q = 0; q < HQ; ++q) wv[q] = __ldg(w4 + lane + 32 * q);
    }
    stage_htile(m, T, 0, hbuf, t, k0);
    cp_async_commit();
    stage_htile(m, T, 1, hbuf + buf_f4, t, k0);
    cp_async_commit();
#pragma unroll 1
    for (int h = 0; h < N_HTILES; ++h) {
        if (active && h + 1 < N_HTILES) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) wnext[q] = __ldg(w4 + (h + 1) * (H_TILE / 8) + lane + 32 * q);
        }
        if (h + 1 < N_HTILES) cp_async_wait1();         // tile h has landed (h + 1 may still be on its way)
        else cp_async_wait0();
        __syncthreads();
        const float4* cur = hbuf + (h & 1) * buf_f4;
        if (active) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) {
                const int j = lane + 32 * q;
                const Bf16x8 wvq = unpack8(wv[q]);
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    if (EXACT_T || k < T) {
                        const float4* pk = cur + (size_t) k * (H_TILE / 4);
                        acc[k] += dot8u(wvq, pk[j], pk[H_TILE / 8 + j]);
                    }
                }
            }
        }
        __syncthreads();                                // every warp is done with buffer h & 1
        if (h + 2 < N_HTILES) stage_htile(m, T, h + 2, hbuf + (h & 1) * buf_f4, t, k0);
        cp_async_commit();                              // an empty group at the end keeps the wait counts simple
        if (h + 1 < N_HTILES) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) wv[q] = wnext[q];
        }
    }
    if (!active) return;
    float s[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) s[k] = (EXACT_T || k < T) ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if ((!EXACT_T && k >= T) || lane != k) continue;
        if (inject_block) {
            m.a[k0 + k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k0 + k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

// the current device is Volta (sm_70): the fast norm/up is its default
bool cur_dev_volta() {
#if defined(__HIPCC__)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = major == 7 && minor == 0 ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

// The tokens a down kernel may carry in one launch on the current card, and the plain read's tile: the plain read
// stages n_tok * TILEV floats ((N / 2) on sm_75, N elsewhere), staged two tiles of n_tok * H_TILE.  The shared-memory
// opt-in is set here once per device (a per-DEVICE setting: a layer split runs these kernels on two cards).
int down_chunk(bool staged, int* tile_out) {
    static bool attr[64] = {};
    static int chunk[64] = {};   // tokens the plain down kernel may carry in one launch on this card
    static int chunk_staged[64] = {};  // the same for staged
    static int tile[64] = {};    // the plain down kernel's TILEV on this card ((N / 2) on sm_75, N elsewhere)
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) {
        *tile_out = N;
        return kFusedGrMaxT;
    }
    if (!attr[dev]) {
        int optin = 0;
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        optin = strata::smem_optin_of(optin);   // STRATA_EMULATE_CC (tests only)
        // the down kernel stages n_tok*TILEV floats of dynamic shared memory - 80 KB at the full 8 tokens of the
        // CUDA tile.  sm_75 gets the smaller tile: all eight tokens fit one 40 KiB launch there (no more slicing),
        // the TQ-5 prefetch holds half the registers, and the smaller blocks raise how many of the 41-block grid
        // share an SM.  Cards whose opt-in is still below that (or that report no opt-in at all) slice the tokens;
        // the down kernel's outputs (lo, inject_out) are strictly per-token, so the chunk boundaries are safe, and
        // the up kernel below still sees every token of the batch in one launch.
#if defined(__HIPCC__)
#if defined(STRATA_HIP_GFX906)
        const bool small_tile = false;  // gfx906: 64 KiB LDS, the N tile as before (8 tokens slice into launches)
#else
        const bool small_tile = true;   // all eight tokens fit gfx1100's 64 KiB LDS at this tile
#endif
#else
        int cc_maj = 0, cc_min = 0;
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev);
        const bool small_tile = strata::cc_major_of(cc_maj) * 10 + strata::cc_minor_of(cc_min) == 75;
#endif
        const int tv = small_tile ? (N / 2) : N;
        tile[dev] = tv;
        int want = (int) (kFusedGrMaxT * tv * sizeof(float));
        if (optin > 0 && want > optin) want = optin;
        if (small_tile) {
            cudaFuncSetAttribute(gr_down_multi_kernel<(N / 2)>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<(N / 2), kFusedGrMaxT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<(N / 2), 4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        } else {
            cudaFuncSetAttribute(gr_down_multi_kernel<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<N, kFusedGrMaxT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<N, 4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        }
        auto set_staged_attr = [&](auto kernel, int max_t) {
            int ws = (int) (2 * max_t * H_TILE * sizeof(float));
            if (optin > 0 && ws > optin) ws = optin;
            if (ws > 48 * 1024)
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ws);
            cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        set_staged_attr(gr_down_staged_kernel<1, true>, 1);
        set_staged_attr(gr_down_staged_kernel<2, true>, 2);
        set_staged_attr(gr_down_staged_kernel<3, true>, 3);
        set_staged_attr(gr_down_staged_kernel<4, true>, 4);
        set_staged_attr(gr_down_staged_kernel<5, true>, 5);
        set_staged_attr(gr_down_staged_kernel<6, true>, 6);
        set_staged_attr(gr_down_staged_kernel<4, false>, 4);
        set_staged_attr(gr_down_staged_kernel<kFusedGrMaxT, false>, kFusedGrMaxT);
        cudaGetLastError();      // drop any error the attempt left behind
        // The opt-in is a promise a pre-Volta card does not keep: an sm_60 answers 65536 and accepts the
        // cudaFuncSetAttribute for 61440 B, then fails the LAUNCH with "invalid argument".  What such a card
        // will launch is its per-block limit, so the capacity comes from that below sm_70 - the same tokens
        // the "no opt-in" branch assumes, but taken from the attribute that is actually enforced.
#if defined(__HIPCC__)
        const int usable = optin > 0 ? optin : 48 * 1024;
#else
        int cc = 0, per_block = 0;
        cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&per_block, cudaDevAttrMaxSharedMemoryPerBlock, dev);
        cc = strata::cc_major_of(cc);
        const int usable = (cc >= 7 && optin > 0) ? optin : per_block;
#endif
        const int capacity = usable / (int) (tv * sizeof(float));
        chunk[dev] = capacity < 1 ? 1 : (capacity > kFusedGrMaxT ? kFusedGrMaxT : capacity);
        const int capacity_staged = usable / (int) (2 * H_TILE * sizeof(float));
        chunk_staged[dev] = capacity_staged < 1 ? 1 : (capacity_staged > kFusedGrMaxT ? kFusedGrMaxT : capacity_staged);
        attr[dev] = true;
    }
    *tile_out = tile[dev] ? tile[dev] : N;
    return staged ? chunk_staged[dev] : chunk[dev];
}

// The multi read as `variant` (kHcPlain, kHcSplit or kHcStaged): the norm, the down projection in launches of as
// many tokens as fit the card, the up projection; the profile's stamps after the norm and after the down projection.
// kHcPlain is the default read exactly as before (never main's opt-in STRATA_GR_V3 path, which fused_gr_read_multi
// takes first).
#if STRATA_GR_FAST_BUILD
__global__ void __launch_bounds__(THREADS) gr_norm_fast_kernel(GrMulti m);   // below, with the AMD fast path
__global__ void __launch_bounds__(THREADS) gr_up_fast_kernel(GrMulti m);
}  // namespace
static bool gr_fast();
namespace {
#endif
// STRATA_GR_DOWN_MAX4=1 (opt-in): launches of up to 4 tokens hold 4 tokens' sums per thread instead of kFusedGrMaxT (the
// same bits; checked bitwise on the 5070 for 0.1.40). Default off: a 10-pair interleaved decode A/B on the RTX 5070 (Q2_0,
// default config) did not show the +2.8-3.5% of bench #832 (medians 0.97-0.99 of the off arm).
bool gr_down_max4() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GR_DOWN_MAX4");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

// the split norm with registers (gr_norm_split_fast_kernel): on by default on gfx12; CUDA opt-in (measured on sm_70 only);
// STRATA_GR_NORM_FAST=0 / 1 forces it off / on
bool norm_fast_on() {
#if defined(__HIPCC__)
    static const int env = [] { const char* e = std::getenv("STRATA_GR_NORM_FAST"); return e != nullptr ? (std::atoi(e) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    // CUDA: opt-in with STRATA_GR_NORM_FAST=1 (measured on sm_70 only)
    static const bool on = [] { const char* e = std::getenv("STRATA_GR_NORM_FAST"); return e != nullptr && std::atoi(e) != 0; }();
    return on;
#endif
}

// STRATA_QFUSE_HC_LOCAL=0 puts the atomic-tail up kernel back under STRATA_QFUSE_HC (default: the 32-column kernel)
bool qfuse_hc_local() {
    const char* e = std::getenv("STRATA_QFUSE_HC_LOCAL");
    return e == nullptr || std::atoi(e) != 0;
}
// Turing: gr_up75_kernel for 3+ tokens (bitwise gr_up_multi_kernel; fused_gr_bench cold on an RTX 2080 Ti, up incl. a
// stamp: T 3 27.3 -> 24.6 us, T 4 33.2 -> 28.7, T 6 46.6 -> 36.6); STRATA_GR_UP75=0 / 1 forces it off / on
bool up75_on() {
    if (LR != 320) return false;   // the kernel holds the row's last 8 chunks 4 rows to a uint4: a tail of exactly 8 chunks
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] { const char* v = std::getenv("STRATA_GR_UP75"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        // Turing (STRATA_SM75_PERF=1), and a 12.0 card (sm120_series.hpp: RTX PRO 5000, a 4-token verify round -1.7%)
        per_dev[dev] = strata::sm75_default(major, minor) || strata::sm120_default(major, minor) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}
// sm_75 / a 12.0 card: the staged down kernel's tokens per block (gridDim.y = ct / tg), 0 = one block row for all of them.
// STRATA_GR_DOWN_TG=n forces n where it divides the launch (0 = off).
int down_tg(int ct) {
#if defined(__HIPCC__)
    (void) ct;
    return 0;
#else
    static const int env = [] { const char* v = std::getenv("STRATA_GR_DOWN_TG"); return v ? std::atoi(v) : -1; }();
    if (ct < 2) return 0;
    if (env >= 0) return env > 0 && env <= 3 && ct % env == 0 ? env : 0;
    // fused_gr_bench cold on an RTX 2080 Ti (down incl. a stamp): T 4 29.1 -> 27.3 us, T 6 38.5 -> 32.2 with pairs;
    // one token per block is slower at every T (the weights are read from L2 once per group)
    static int per_dev[64];   // 0 unknown, 1 no, 2 sm_75, 3 a 12.0 card with 80+ SMs, 4 a smaller 12.0 card
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    if (!per_dev[dev]) {
        int major = 0, minor = 0, sms = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        per_dev[dev] = strata::sm75_default(major, minor) ? 2 : strata::sm120_default(major, minor) ? (sms >= 80 ? 3 : 4) : 1;   // Turing, STRATA_SM75_PERF=1
    }
    // a 12.0 card (sm120_series.hpp) with 80+ SMs: one token a block row for every launch of 2+ tokens (RTX PRO 5000, fixed
    // rounds against token pairs: 2 tokens -2.1%, 3 -2.3%, 4 -0.2%, 5 -2.5%; pairs against no split at 4 tokens -2.4%); a
    // smaller one (RTX 5070, 48 SMs: 1 and 2 could not be told apart, an earlier run leaned to 2) token pairs at every even launch
    if (per_dev[dev] == 3) return ct >= 2 ? 1 : 0;
    if (per_dev[dev] == 4) return ct % 2 == 0 ? 2 : 0;
    return per_dev[dev] == 2 && (ct == 4 || ct == 6) ? 2 : 0;
#endif
}
// STRATA_GR_R2 (v3 read, 5..8-token launches; default 2): 0 = the generic kernels as before, 1 / 2 / 4 = the exact-T kernels with that many down
// rows per warp (the same dots in the same order, so the same bits; fewer blocks stage the same activations less often)
static int gr_r2() {
    static const int v = [] { const char* e = std::getenv("STRATA_GR_R2"); return e != nullptr ? std::atoi(e) : 2; }();
    return v == 1 || v == 2 || v == 4 ? v : 0;
}
void launch_multi(const GrMulti& m, int variant, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    const int n_tok = m.T;
    const bool q8w = m.a[0].s_down != nullptr;   // STRATA_HC_REQ8: w_down / w_up hold int8 codes
#if STRATA_GR_FAST_BUILD
    const bool fast = gr_fast();
#endif
    if (!m.a[0].norm_done) {
#if STRATA_GR_FAST_BUILD
        // gfx906: the latency-hidden norm/up (STRATA_GR_FAST=0: off) - the same sums in the same order as the kernels
        // they replace (gr_parity checks the multi-token read against single-token calls bitwise)
        if (variant >= kHcSplit) {
            if (norm_fast_on()) gr_norm_split_fast_kernel<<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
            else gr_norm_split_kernel<<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
        } else if (fast) gr_norm_fast_kernel<<<n_tok, THREADS, 0, st>>>(m);
        else gr_norm_multi_kernel<<<n_tok, THREADS, 0, st>>>(m);
#else
        if (variant >= kHcSplit) {
            if (norm_fast_on()) gr_norm_split_fast_kernel<<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
            else gr_norm_split_kernel<<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
        } else gr_norm_multi_kernel<<<n_tok, THREADS, 0, st>>>(m);
#endif
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    // STRATA_HC_Q8: the staged down kernel reads bf16 only, so Q8 weights take split's down kernel (the plain one)
    const bool staged = variant >= kHcStaged && m.a[0].s_down == nullptr;
    int tv = N;
    const int chunk_tok = down_chunk(staged, &tv);
    // BW-MEASURE: the hyper-connection read's form: var = layout variant (0 plain, 1 split, 2 staged), type = 1 for Q8 weights, n_in = down tile,
    // n_out = tokens a down launch, ncols = tokens
    strata::dispatch::kernel(strata::dispatch::kHc, variant, m.a[0].s_down != nullptr ? 1 : 0, tv, chunk_tok, n_tok);
    const size_t per_tok = (staged ? (size_t) 2 * H_TILE : (size_t) tv) * sizeof(float);
    static const bool no_multi_gr = [] {
        const char* no = std::getenv("STRATA_NO_MULTI_GR");
        return no != nullptr && no[0] != '\0' && no[0] != '0';
    }();
    const bool exact_t = !no_multi_gr;
    for (int c0 = 0; c0 < n_tok; c0 += chunk_tok) {
        const int ct = n_tok - c0 < chunk_tok ? n_tok - c0 : chunk_tok;
        GrMulti c{};
        if (ct == n_tok) {
            c = m;
        } else {
            c.xn = m.xn + (size_t) c0 * D;
            c.T = ct;
            for (int k = 0; k < ct; ++k) c.a[k] = m.a[c0 + k];
        }
        const size_t smem = (size_t) ct * per_tok;
        // #443, STRATA_GR_DOWN_MAX4: launches of up to 4 tokens hold 4 tokens' sums per thread instead of
        // kFusedGrMaxT - the same tile, block size, accumulation order and plain/split/staged path, so the same bits
        // (decided once per device: this runs per layer when decode is not captured)
        const bool max4 = ct <= 4 && gr_down_max4();
        if (staged) {
            // #783 PR-g (stuchapin909): a launch of exactly ct <= 6 tokens is its own instantiation, the loop bounds
            // are compile-time (the same sums in the same order); STRATA_NO_MULTI_GR=1 keeps the generic kernels
            const int tg = down_tg(ct);
            if (exact_t && tg > 0 && tg < ct) {
                const dim3 grid(DOWN_BLOCKS + 1, (unsigned) (ct / tg));
                const size_t sm_g = (size_t) tg * per_tok;
                if (tg == 1) gr_down_staged_kernel<1, true><<<grid, THREADS, sm_g, st>>>(c);
                else if (tg == 2) gr_down_staged_kernel<2, true><<<grid, THREADS, sm_g, st>>>(c);
                else gr_down_staged_kernel<3, true><<<grid, THREADS, sm_g, st>>>(c);
            } else
            if (exact_t && ct == 1) gr_down_staged_kernel<1, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 2) gr_down_staged_kernel<2, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 3) gr_down_staged_kernel<3, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 4) gr_down_staged_kernel<4, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 5) gr_down_staged_kernel<5, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (exact_t && ct == 6) gr_down_staged_kernel<6, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else if (max4) gr_down_staged_kernel<4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_staged_kernel<><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
        } else if (tv == (N / 2)) {
            if (q8w) {   // STRATA_HC_REQ8
                if (max4) gr_down_multi_kernel<(N / 2), 4, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
                else gr_down_multi_kernel<(N / 2), kFusedGrMaxT, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            } else if (max4) gr_down_multi_kernel<(N / 2), 4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_multi_kernel<(N / 2)><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
        } else {
            if (q8w) {   // STRATA_HC_REQ8
                if (max4) gr_down_multi_kernel<N, 4, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
                else gr_down_multi_kernel<N, kFusedGrMaxT, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            } else if (max4) gr_down_multi_kernel<N, 4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_multi_kernel<N><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
        }
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    // 149-cuda: the wide up read (test arm; STRATA_GR_UP_WIDE=1).  The q8_1 tail of S26 needs the 16-column
    // blocks, so the wide kernel is only used when no q8_1 image is written.
    if (!q8w && m.a[0].q8_mixed == nullptr && gr_up_wide_on()) {
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up_wide_kernel<1, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 2: gr_up_wide_kernel<2, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 3: gr_up_wide_kernel<3, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 4: gr_up_wide_kernel<4, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 5: gr_up_wide_kernel<5, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            case 6: gr_up_wide_kernel<6, true><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
            default: gr_up_wide_kernel<kFusedGrMaxT, false><<<UPW_BLOCKS, THREADS, 0, st>>>(m); break;
        }
    } else
#if STRATA_GR_FAST_BUILD
    if (fast && !q8w) gr_up_fast_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
    else
#endif
    if (!q8w && m.a[0].q8_mixed != nullptr && ([] {
#if !STRATA_GR_FAST_BUILD
        return qfuse_hc_local();
#else
        static const bool e = [] { const char* v = std::getenv("STRATA_QFUSE_HC"); return v != nullptr && std::atoi(v) != 0; }();
        return e;
#endif
    })()) {
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up_q32_kernel<1, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 2: gr_up_q32_kernel<2, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 3: gr_up_q32_kernel<3, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 4: gr_up_q32_kernel<4, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 5: gr_up_q32_kernel<5, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            case 6: gr_up_q32_kernel<6, true><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
            default: gr_up_q32_kernel<kFusedGrMaxT, false><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m); break;
        }
        return;
    }
    if (q8w) {   // STRATA_HC_REQ8: the up kernel on int8 rows
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up_multi_kernel<1, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 2: gr_up_multi_kernel<2, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 3: gr_up_multi_kernel<3, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 4: gr_up_multi_kernel<4, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 5: gr_up_multi_kernel<5, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 6: gr_up_multi_kernel<6, true, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            default: gr_up_multi_kernel<kFusedGrMaxT, false, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        }
    } else if (n_tok >= 3 && up75_on()) {   // T 1-2: gr_up_multi_kernel is as fast or faster (fused_gr_bench, cold)
        switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
            case 1: gr_up75_kernel<1, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 2: gr_up75_kernel<2, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 3: gr_up75_kernel<3, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 4: gr_up75_kernel<4, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 5: gr_up75_kernel<5, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            case 6: gr_up75_kernel<6, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
            default: gr_up75_kernel<kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        }
    } else
    switch (no_multi_gr ? kFusedGrMaxT : n_tok) {
        case 1: gr_up_multi_kernel<1, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 2: gr_up_multi_kernel<2, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 3: gr_up_multi_kernel<3, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 4: gr_up_multi_kernel<4, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 5: gr_up_multi_kernel<5, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        case 6: gr_up_multi_kernel<6, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
        default: gr_up_multi_kernel<kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m); break;
    }
}

/// STRATA_HC_SPLIT: unset or 2 = the newest the check accepts (staged), 1 = at most split, 0 = the plain read
int env_variant() {
    const char* e = std::getenv("STRATA_HC_SPLIT");
    if (e == nullptr || e[0] == '\0') return kHcStaged;
    if (e[0] == '0') return kHcPlain;
    if (e[0] == '1') return kHcSplit;
    return kHcStaged;
}

// per device: the variant `fused_gr_check` chose (0 = not checked yet)
std::atomic<int> g_variant[64];


#if STRATA_GR_FAST_BUILD
// ---- AMD fast path (STRATA_GR_FAST, default 1; 0 = the old kernels): the same arithmetic per value in the same order, latency
// hidden.  gr_norm: one block per token (as before) but a thread's 10 float4 of R / bo / w_norm are loaded
// before any is used, and xn stays in registers until rs is known (was: store, then re-read the 40 KB).
// gr_up: a warp's 8 rows of w_up and their epilogue inputs are loaded before the dots (was: one row's load chain
// after another).
constexpr int NQ = D / (THREADS * 4);   // 10 float4 per thread
static_assert(D % (THREADS * 4) == 0, "whole float4 per thread");
__global__ void __launch_bounds__(THREADS) gr_norm_fast_kernel(GrMulti m) {
    __shared__ float part[WARPS][HC];
    __shared__ float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float4 r[NQ], g[NQ];
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4;
        r[k] = *reinterpret_cast<const float4*>(a.R + i);
        g[k] = *reinterpret_cast<const float4*>(a.w_norm + i);
    }
    if (a.apply) {
#pragma unroll
        for (int k = 0; k < NQ; ++k) {
            const int i = t * 4 + k * THREADS * 4, c = i / N, d = i - c * N;
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r[k].x = fmaf(b.x, gw[c], r[k].x); r[k].y = fmaf(b.y, gw[c], r[k].y);
            r[k].z = fmaf(b.z, gw[c], r[k].z); r[k].w = fmaf(b.w, gw[c], r[k].w);
        }
    }
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4, c = i / N;
        const float sq = r[k].x * r[k].x + r[k].y * r[k].y + r[k].z * r[k].z + r[k].w * r[k].w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        r[k] = make_float4(r[k].x * g[k].x, r[k].y * g[k].y, r[k].z * g[k].z, r[k].w * g[k].w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    __syncthreads();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        a.rs[t] = s_rs[t];
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4;
        const float sr = s_rs[i / N];
        *reinterpret_cast<float4*>(xn + i) = make_float4(r[k].x * sr, r[k].y * sr, r[k].z * sr, r[k].w * sr);
    }
}
// gr_up: 8 lanes per row instead of a 32-lane warp.  Lane j holds the old lanes j, j+8, j+16, j+24 (and chunk
// 32+j, the old lane j's second chunk): the xor tree's stages 16 and 8 are its own adds (a + b == b + a), stages
// 4, 2, 1 are shuffles inside the 8 - the same tree, bitwise the same sum, 3 shuffles a token instead of 5 and no
// idle lanes on the tail chunks.  A block's 64 rows are 2 passes of 32 groups, their weights loaded up front.
__device__ __forceinline__ float xor8(float v) {
#pragma unroll
#if defined(__HIPCC__)
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
#else
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
    return v;
}
__global__ void __launch_bounds__(THREADS) gr_up_fast_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float g[kFusedGrMaxT][HC][UPM_COLS];
    const int t = threadIdx.x, j = t & 7, grp = t >> 3;
    const int T = m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    static_assert(LR % 64 == 0 && LR >= 256 && LR <= 512 && HC * UPM_COLS == 64 && THREADS == 256, "geometry");
    constexpr int TM = (LR / 8 - 32) / 8;   // 8-chunk tails past the first 32 chunks: 0 (LR 256), 1 (320, Flash-Next), 2 (384), 4 (512)
    uint4 w[2][4 + TM + (TM == 0)];
    float rv[2] = {0.0f, 0.0f}, wn[2] = {0.0f, 0.0f}, rsc[2] = {0.0f, 0.0f}, bo[2] = {0.0f, 0.0f}, ip[2] = {0.0f, 0.0f};
    const bool apply = j < T && m.a[j < T ? j : 0].apply;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = grp + 32 * p, c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
#pragma unroll
        for (int q = 0; q < 4; ++q) w[p][q] = __ldg(w4 + j + 8 * q);
#pragma unroll
        for (int mm = 0; mm < TM; ++mm) w[p][4 + mm] = __ldg(w4 + 32 + j + 8 * mm);
        if (j < T) {
            const FusedGrArgs& a = m.a[j];
            rv[p] = a.R[i];
            wn[p] = a.w_norm[i];
            rsc[p] = a.rs[c];
            if (apply) { bo[p] = a.bo_prev[d0 + dd]; ip[p] = a.inj_prev[c]; }
        }
    }
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = grp + 32 * p, c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            const float* l = lo[k];
            // old lane j + 8 m: its chunk, then (when the row has a tail chunk 32 + j + 8 m) the tail's dot added to it
            float p0, p1, p2, p3;
            if constexpr (TM == 1) {   // Flash-Next: the expressions this replaced (device code unchanged)
                p0 = dot8(w[p][0], l + j * 8) + dot8(w[p][4], l + (32 + j) * 8);   // old lane j
                p1 = dot8(w[p][1], l + (j + 8) * 8);                               // old lane j + 8
                p2 = dot8(w[p][2], l + (j + 16) * 8);                              // old lane j + 16
                p3 = dot8(w[p][3], l + (j + 24) * 8);                              // old lane j + 24
            } else {
                float pq[4];
#pragma unroll
                for (int mm = 0; mm < 4; ++mm) {
                    pq[mm] = dot8(w[p][mm], l + (j + 8 * mm) * 8);
                    if (mm < TM) pq[mm] += dot8(w[p][4 + mm], l + (32 + j + 8 * mm) * 8);
                }
                p0 = pq[0]; p1 = pq[1]; p2 = pq[2]; p3 = pq[3];
            }
            const float s = xor8((p0 + p2) + (p1 + p3));   // stage 16: (j, j+16), (j+8, j+24); stage 8; then 4, 2, 1
            if (j == k) mine = s;
        }
        if (j < T) {
            float x0 = rv[p];
            if (apply) {
                x0 = fmaf(bo[p], 2.0f * sigmoidf_(ip[p] / (float) HC), x0);
                m.a[j].R_out[i] = x0;
            }
            const float x = x0 * wn[p] * rsc[p];
            g[j][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE, as gr_up_multi_kernel
}
#endif

#if defined(STRATA_HIP_GFX906)
// ---- AMD: `gr_down_multi` split along K.  The CUDA kernel is one warp per row of w_down (320 + 4 rows), 41
// blocks: on a 60-CU gfx906 that left most of the card idle and read the 6.5 MB matrix at ~100 GB/s.  Here a block
// is 8 wavefronts = 8 rows of one K-slice of 2048 (the slice of every token's xn staged in LDS once), 41 x 5
// blocks, and a second kernel adds the 5 slice sums in a fixed order and runs the epilogue.  A token's result does
// not depend on how many tokens share the window (each column is reduced on its own).
constexpr int GS_SL = 2048;                   // K per slice
constexpr int GS_S = D / GS_SL;               // 5 slices
constexpr int GS_ROWS = LR + HC;              // 324: the down rows, then the inject rows
constexpr int GS_WAVES = 8;
static_assert(D % GS_SL == 0 && GS_SL == 64 * 8 * 4, "a lane takes 4 chunks of 8 per slice");
// the slice sums: a module-scope device array is per device by construction, and needs no allocation during a
// graph capture
__device__ float g_gr_part[GS_S * kFusedGrMaxT * GS_ROWS];
__global__ void __launch_bounds__(GS_WAVES * 64) gr_down_split_kernel(GrMulti m) {
    float* part = g_gr_part;
    extern __shared__ __align__(16) float tile[];   // [T][GS_SL]
    const int t = threadIdx.x, lane = t & 63, wave = t >> 6;
    const int T = m.T, sl = blockIdx.y;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? wave : blockIdx.x * GS_WAVES + wave;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || wave >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow) + sl * (GS_SL / 8);
    uint4 wv[4];
    if (active) {
#pragma unroll
        for (int q = 0; q < 4; ++q) wv[q] = __ldg(w4 + lane + 64 * q);
    }
    const float4* src4 = reinterpret_cast<const float4*>(m.xn);
    float4* tile4 = reinterpret_cast<float4*>(tile);
    for (int i = t; i < T * (GS_SL / 4); i += GS_WAVES * 64) {
        const int k = i / (GS_SL / 4), off = i - k * (GS_SL / 4);
        tile4[i] = src4[((size_t) k * D + (size_t) sl * GS_SL) / 4 + off];
    }
    __syncthreads();
    if (!active) return;
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int j = lane + 64 * q;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k)
            if (k < T) acc[k] += dot8(wv[q], tile + k * GS_SL + j * 8);
    }
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T) break;
        float v = acc[k];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
        if (lane == 0) part[((size_t) sl * kFusedGrMaxT + k) * GS_ROWS + (inject_block ? LR + row : row)] = v;
    }
}
__global__ void gr_down_finish_kernel(GrMulti m) {
    const float* part = g_gr_part;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = i / GS_ROWS, r = i - k * GS_ROWS;
    if (k >= m.T) return;
    const bool inject = r >= LR;
    if (inject && m.a[0].w_inject == nullptr) return;
    float s = 0.0f;
#pragma unroll
    for (int sl = 0; sl < GS_S; ++sl) s += part[((size_t) sl * kFusedGrMaxT + k) * GS_ROWS + r];
    if (inject) {
        m.a[k].inject_out[r - LR] = s;
    } else {
        const float x = s / (float) HC;
        m.a[k].lo[r] = x / (1.0f + __expf(-x));
    }
}

#endif

// ================================ S23 experiment (STRATA_HC_Q8=1): the read with the GGUF's Q8_0 projections ======
// The pack holds the hyper-connection projections as BF16 (iq_pack.py --compat-bf16 rounds the GGUF's Q8_0 values to
// BF16: 1.20 GiB per verify step); this read takes the Q8_0 bytes as stored (0.65 GiB - and the GGUF's own values,
// not a rounding of them).  The layout is the stream split of the v3 read above, at 4 chunks per stream: `down` runs
// on (10 groups of 32 rows + the inject rows) x 16 chunks of 640 columns = 176 blocks, each staging its chunk of
// R' * w_norm (unscaled) for the T tokens and writing the chunk's partial dots and sums of squares; `up` sums them
// per stream in a fixed order, applies rs, SwiGLU-free silu, and runs the default epilogue.  Another summation order
// and other weights than the default read: an output-changing step (measured, quality-checked).
constexpr int Q8B = 34;                             // Q8_0 block: fp16 d + 32 int8
constexpr int Q8_RPW = 4;                           // down rows per warp
constexpr int Q8_RG = LR / (WARPS * Q8_RPW);        // 10 row groups (+1: the inject rows)
// the chunk width: the largest multiple of 128 up to 1024 that divides n_embd (Flash-Next's 2560: 640, as before; q4_lite's 2048: 1024; 3072: 1024;
// 4096: 1024: at most 16 chunks of the scratch's room), so a stream is a whole number of chunks and no column of D is left out (a fixed 640 left D % 640 columns unread at 2048/3072/4096)
constexpr int q8_chunk_cols(int n) { int best = 128; for (int k = 128; k <= 1024; k += 128) if (n % k == 0) best = k; return best; }
constexpr int Q8_KC = q8_chunk_cols(N), Q8_NKC = D / Q8_KC;      // 16 chunks, 4 per stream in Flash-Next
static_assert(N % Q8_KC == 0 && D % Q8_KC == 0, "fused_gr Q8_0 read: n_embd must be a multiple of 128 (chunks of the largest such width <= 1024)");
static_assert(LR % (WARPS * 4) == 0, "fused_gr Q8_0 read: hc_lr must be a multiple of 32");
constexpr int Q8_CPS = N / Q8_KC;                   // chunks per stream
constexpr int Q8_UPS = (LR + 127) / 128;            // steps of 128 values along an up row: 3 up to hc_lr 384 (Flash-Next 320), 4 for 512 (a fixed 3 dropped columns 384-511)
constexpr int Q8_SPB = Q8_KC / 128;                 // 5 steps of 4 Q8_0 blocks (8 lanes x 4 values each)
__device__ __forceinline__ uint32_t q8_ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ float q8_half(uint32_t h) { return __half2float(__ushort_as_half((unsigned short) h)); }
__device__ __forceinline__ float4 q8_four(uint32_t q, float d) {
    return make_float4(d * (float) (int8_t) (q & 255u), d * (float) (int8_t) ((q >> 8) & 255u),
                       d * (float) (int8_t) ((q >> 16) & 255u), d * (float) (int8_t) (q >> 24));
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_down_q8_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == Q8_RG;
    // S25: the inject rows are F32 in the GGUF with BF16-exact values, so by default they are read as the pack's BF16
    // (exact); a Q8_0 copy (STRATA_HC_Q8_INJECT=1) is the other option
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : Q8_RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * Q8_RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;       // lanes 8b..8b+7: one Q8_0 block, 4 values each
    uint32_t q[Q8_RPW][Q8_SPB];
    float dq[Q8_RPW][Q8_SPB];
#pragma unroll
    for (int r = 0; r < Q8_RPW; ++r) {
        if (r >= nrows || inj_bf16) break;
        const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            dq[r][s] = q8_half(q8_ld16(blk));
            q[r][s] = q8_ld16(blk + 2 + 4 * sub) | q8_ld16(blk + 4 + 4 * sub) << 16;
        }
    }
    float ssp[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        ssp[k] = 0.0f;
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        for (int i = t; i < Q8_KC / 4; i += THREADS) {
            const int col = kc * Q8_KC + 4 * i;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(a.w_norm + col);
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            *reinterpret_cast<float4*>(&xs[k][4 * i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float v = warp_sum(ssp[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll
    for (int r = 0; r < Q8_RPW; ++r) {
        if (r >= nrows) break;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(q[r][s], dq[r][s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * Q8_NKC + kc) * PR + prow] = v;
        }
    }
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_q8_kernel(GrMulti m, const float* __restrict__ part,
                                                           const float* __restrict__ ssg) {
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || m.a[k].w_inject == nullptr)) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
    constexpr int RPW8 = HC * UPM_COLS / WARPS;     // 8 rows per warp
#pragma unroll 1
    for (int qq = 0; qq < RPW8; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
        float4 w[Q8_UPS];
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {   // lane: values 4 lane + 128 s (the third step: lanes 0-15)
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const uint8_t* blk = row + (v >> 5) * Q8B;
                w[s] = q8_four(q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16, q8_half(q8_ld16(blk)));
            } else {
                w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc = fmaf(w[s].x, x.x, acc); acc = fmaf(w[s].y, x.y, acc);
                    acc = fmaf(w[s].z, x.z, acc); acc = fmaf(w[s].w, x.w, acc);
                }
            }
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[lane][c];
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}


// STRATA_HC_Q8 on HIP gfx12: gr_up_q8_kernel with 32 columns / 512 threads a block, so a block owns a whole q8_1 group
// (STRATA_QFUSE_HC: no counter, no fence; the same arithmetic per value as gr_up_q8_kernel)
template <int T, int G = 1>
__global__ void __launch_bounds__(Q32_THREADS) gr_up_q8_q32_kernel(GrMulti m, const float* __restrict__ part,
                                                           const float* __restrict__ ssg) {
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][Q32_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * Q32_COLS;
    constexpr int RPW8 = HC * Q32_COLS / Q32_WARPS;     // 8 rows per warp
    constexpr int NG = RPW8 / G;
    constexpr int NB = 1;
    float4 w[NB][G][Q8_UPS];
    float rvA[NB][G], wnA[NB][G], boA[NB][G], ipA[NB][G];
    bool applyA[NB][G];
    // G rows a warp are loaded together (weights, R, w_norm, bo, inj) before the first of them is computed and stored: the in-place
    // R_out store of one row otherwise ends the loads the compiler could issue for the next (G = 1 is the plain one-row loop).  (A
    // pipelined variant, STRATA_GR_Q32_PL, was removed in 0.2.13: no gain over G = 2.)
    // Every row's arithmetic is unchanged, so the outputs are bitwise the same.
    auto load_grp = [&](int qq0, int bf) {
#pragma unroll
        for (int gg = 0; gg < G; ++gg) {
            const int r = warp + (qq0 + gg) * Q32_WARPS;
            const int c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
            const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {   // lane: values 4 lane + 128 s (the third step: lanes 0-15)
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const uint8_t* blk = row + (v >> 5) * Q8B;
                    w[bf][gg][s] = q8_four(q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16, q8_half(q8_ld16(blk)));
                } else {
                    w[bf][gg][s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            rvA[bf][gg] = 0.0f; wnA[bf][gg] = 0.0f; boA[bf][gg] = 0.0f; ipA[bf][gg] = 0.0f;
            applyA[bf][gg] = false;
            if (lane < T) {
                const FusedGrArgs& a = m.a[lane];
                rvA[bf][gg] = a.R[i];
                wnA[bf][gg] = a.w_norm[i];
                applyA[bf][gg] = a.apply;
                if (applyA[bf][gg]) { boA[bf][gg] = a.bo_prev[d0 + dd]; ipA[bf][gg] = a.inj_prev[c]; }
            }
        }
    };
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += Q32_THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || m.a[k].w_inject == nullptr)) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
#pragma unroll
    for (int sg = 0; sg < NG; ++sg) {
        const int bf = 0;
        load_grp(sg * G, 0);
#pragma unroll
        for (int gg = 0; gg < G; ++gg) {
            const int r = warp + (sg * G + gg) * Q32_WARPS;
            const int c = r / Q32_COLS, dd = r - c * Q32_COLS, i = c * N + d0 + dd;
            float rv = rvA[bf][gg];
            float mine = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float acc = 0.0f;
#pragma unroll
                for (int s = 0; s < Q8_UPS; ++s) {
                    const int v = 4 * lane + 128 * s;
                    if (v < LR) {
                        const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                        acc = fmaf(w[bf][gg][s].x, x.x, acc); acc = fmaf(w[bf][gg][s].y, x.y, acc);
                        acc = fmaf(w[bf][gg][s].z, x.z, acc); acc = fmaf(w[bf][gg][s].w, x.w, acc);
                    }
                }
                acc = warp_sum(acc);
                if (lane == k) mine = acc;
            }
            if (lane < T) {
                if (applyA[bf][gg]) {
                    rv = fmaf(boA[bf][gg], 2.0f * sigmoidf_(ipA[bf][gg] / (float) HC), rv);
                    m.a[lane].R_out[i] = rv;
                }
                const float x = rv * wnA[bf][gg] * rsS[lane][c];
                g[lane][c][dd] = x * sigmoidf_(mine);
            }
        }
    }
    __syncthreads();
    for (int i = t; i < T * Q32_COLS; i += Q32_THREADS) {
        const int k = i / Q32_COLS, col = i - k * Q32_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    __syncthreads();
    // the block owns the whole q8_1 group (32 columns): quantize it here (gr_up_q32_kernel's tail), no counter, no fence
    if (m.a[0].q8_mixed != nullptr && warp < T) {
        const float xi = m.a[warp].mixed[d0 + lane];
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + d0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}



// S26 STRATA_TSUM=1: gr_down_q8_kernel / gr_up_q8_kernel with each row's T per-token warp sums (and the sums of
// squares) as one transposed butterfly (s26_tsum.cuh): bitwise the same values (S26 ws4 harness, every output equal,
// T 1-4: 1.00 / 1.03 / 1.03 / 1.15x per read). PF (all rows' weights in registers before the part / lo phase) was
// slower (0.92-1.03x) and is off.
using s26ts::tsum;
using s26ts::tsum_token;
using s26ts::tsum_lane;
using s26ts::pow2_ceil;
// gr_down_q8_kernel / gr_up_q8_kernel with every per-token warp sum done as one transposed butterfly per row (tsum)
template <int T, int RPW = Q8_RPW, bool PFS = false>
__global__ void __launch_bounds__(THREADS) gr_down_q8_fast_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    uint32_t q[RPW][Q8_SPB];
    float dq[RPW][Q8_SPB];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows || inj_bf16) break;
        const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            dq[r][s] = q8_half(q8_ld16(blk));
            q[r][s] = q8_ld16(blk + 2 + 4 * sub) | q8_ld16(blk + 4 + 4 * sub) << 16;
        }
    }
    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    if constexpr (PFS) {
        // the staging loads of all T tokens issued together (Q8_KC / 4 = 160 <= THREADS, so each thread has at most one chunk a token):
        // the plain loop below ends every token's loads with a store to shared memory and waits a memory latency a token.  The same
        // values in the same operation order.
        static_assert(Q8_KC / 4 <= THREADS, "one staging chunk a thread");
        if (t < Q8_KC / 4) {
            const int col = kc * Q8_KC + 4 * t;
            float4 rr[T], bb[T], gn[T];
            float gwk[T];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const FusedGrArgs& a = m.a[k];
                rr[k] = *reinterpret_cast<const float4*>(a.R + col);
                gn[k] = *reinterpret_cast<const float4*>(a.w_norm + col);
                gwk[k] = 0.0f;
                if (a.apply) {
                    bb[k] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                    gwk[k] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float4 r = rr[k];
                if (m.a[k].apply) {
                    const float4 b = bb[k];
                    r.x = fmaf(b.x, gwk[k], r.x); r.y = fmaf(b.y, gwk[k], r.y);
                    r.z = fmaf(b.z, gwk[k], r.z); r.w = fmaf(b.w, gwk[k], r.w);
                }
                const float4 g = gn[k];
                ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            }
        }
    } else {
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
        for (int i = t; i < Q8_KC / 4; i += THREADS) {
            const int col = kc * Q8_KC + 4 * i;
            float4 r = *reinterpret_cast<const float4*>(a.R + col);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            const float4 g = *reinterpret_cast<const float4*>(a.w_norm + col);
            ssp[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
            *reinterpret_cast<float4*>(&xs[k][4 * i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
    }
    }
    {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else {
                w = q8_four(q[r][s], dq[r][s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
}

template <int T, bool PF = false>
__global__ void __launch_bounds__(THREADS) gr_up_q8_fast_kernel(GrMulti m, const float* __restrict__ part,
                                                                const float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RPW8 = HC * UPM_COLS / WARPS;
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    // PF: every row's weights in registers before the part / lo phase (its latency hides the weight read)
    uint32_t pq[PF ? RPW8 : 1][Q8_UPS];
    float pd[PF ? RPW8 : 1][Q8_UPS];
    if constexpr (PF) {
#pragma unroll
        for (int qq = 0; qq < RPW8; ++qq) {
            const int r = warp + qq * WARPS;
            const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
            const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const uint8_t* blk = row + (v >> 5) * Q8B;
                    pq[qq][s] = q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16;
                    pd[qq][s] = q8_half(q8_ld16(blk));
                } else {
                    pq[qq][s] = 0u; pd[qq][s] = 0.0f;
                }
            }
        }
    }
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || m.a[k].w_inject == nullptr)) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
#pragma unroll(PF ? RPW8 : 2)
    for (int qq = 0; qq < RPW8; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint8_t* row = m.a[0].q8_up + (size_t) i * (LR / 32) * Q8B;
        float4 w[Q8_UPS];
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (PF) {
                w[s] = v < LR ? q8_four(pq[PF ? qq : 0][s], pd[PF ? qq : 0][s]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else if (v < LR) {
                const uint8_t* blk = row + (v >> 5) * Q8B;
                w[s] = q8_four(q8_ld16(blk + 2 + (v & 31)) | q8_ld16(blk + 4 + (v & 31)) << 16, q8_half(q8_ld16(blk)));
            } else {
                w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (owner) {
            const FusedGrArgs& a = m.a[tk];
            rv = a.R[i];
            wn = a.w_norm[i];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                    acc[k] = fmaf(w[s].x, x.x, acc[k]); acc[k] = fmaf(w[s].y, x.y, acc[k]);
                    acc[k] = fmaf(w[s].z, x.z, acc[k]); acc[k] = fmaf(w[s].w, x.w, acc[k]);
                }
            }
        }
        const float mine = tsum<P>(acc, lane);
        if (owner) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[tk].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[tk][c];
            g[tk][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
}


// In-place packed Q8_0 registry for hc_q8: 0 MiB extra VRAM ([int8 qs[nb*32], half d[nb]]).
constexpr size_t kHcQ8MapCap = 4096;
std::mutex g_hc_q8_mu;
std::vector<const void*> g_hc_q8_list;
std::atomic<uintptr_t> g_hc_q8_map[kHcQ8MapCap]{};
std::atomic<size_t> g_hc_q8_count{0};
int g_hc_q8_packed_force = -1;
std::vector<const void*> g_hc_q8_up_list;
std::atomic<uintptr_t> g_hc_q8_up_map[kHcQ8MapCap]{};
std::atomic<size_t> g_hc_q8_up_count{0};

bool hc_q8_up_tile_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_Q8_UP_TILE"); return !(v != nullptr && v[0] == '0'); }();
    return on;
#endif
}

bool hc_q8_packed_on() {
#if defined(__HIPCC__)
    return false;
#else
    if (g_hc_q8_packed_force >= 0) return g_hc_q8_packed_force != 0;
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_Q8_PACKED"); return !(v != nullptr && v[0] == '0'); }();
    return on;
#endif
}

inline size_t hc_q8_hash(uintptr_t key) {
    return (size_t) (((key >> 6) * 11400714819323198485ull) & (kHcQ8MapCap - 1));
}

bool hc_q8_is_packed_ptr(const void* p) {
    if (!p || g_hc_q8_count.load(std::memory_order_acquire) == 0) return false;
    const uintptr_t key = reinterpret_cast<uintptr_t>(p);
    size_t idx = hc_q8_hash(key);
    for (size_t probe = 0; probe < kHcQ8MapCap; ++probe) {
        const uintptr_t cur = g_hc_q8_map[idx].load(std::memory_order_acquire);
        if (cur == key) return true;
        if (cur == 0u) return false;
        idx = (idx + 1) & (kHcQ8MapCap - 1);
    }
    return false;
}

void hc_q8_rebuild_map_locked() {
    for (size_t i = 0; i < kHcQ8MapCap; ++i) g_hc_q8_map[i].store(0u, std::memory_order_relaxed);
    for (const void* ptr : g_hc_q8_list) {
        const uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
        size_t idx = hc_q8_hash(key);
        while (g_hc_q8_map[idx].load(std::memory_order_relaxed) != 0u) idx = (idx + 1) & (kHcQ8MapCap - 1);
        g_hc_q8_map[idx].store(key, std::memory_order_relaxed);
    }
    std::atomic_thread_fence(std::memory_order_release);
    g_hc_q8_count.store(g_hc_q8_list.size(), std::memory_order_release);
}

void hc_q8_register(const void* p) {
    if (!p) return;
    std::lock_guard<std::mutex> lock(g_hc_q8_mu);
    if (std::find(g_hc_q8_list.begin(), g_hc_q8_list.end(), p) != g_hc_q8_list.end()) return;
    if (g_hc_q8_list.size() * 2 + 16 >= kHcQ8MapCap) {
        std::fprintf(stderr, "fused_gr: packed hc_q8 registry full\n");
        std::exit(1);
    }
    g_hc_q8_list.push_back(p);
    hc_q8_rebuild_map_locked();
}

bool hc_q8_is_up_tiled_ptr(const void* p) {
    if (!p || g_hc_q8_up_count.load(std::memory_order_acquire) == 0) return false;
    const uintptr_t key = reinterpret_cast<uintptr_t>(p);
    size_t idx = hc_q8_hash(key);
    for (size_t probe = 0; probe < kHcQ8MapCap; ++probe) {
        const uintptr_t cur = g_hc_q8_up_map[idx].load(std::memory_order_acquire);
        if (cur == key) return true;
        if (cur == 0u) return false;
        idx = (idx + 1) & (kHcQ8MapCap - 1);
    }
    return false;
}

void hc_q8_up_rebuild_map_locked() {
    for (size_t i = 0; i < kHcQ8MapCap; ++i) g_hc_q8_up_map[i].store(0u, std::memory_order_relaxed);
    for (const void* ptr : g_hc_q8_up_list) {
        const uintptr_t key = reinterpret_cast<uintptr_t>(ptr);
        size_t idx = hc_q8_hash(key);
        while (g_hc_q8_up_map[idx].load(std::memory_order_relaxed) != 0u) idx = (idx + 1) & (kHcQ8MapCap - 1);
        g_hc_q8_up_map[idx].store(key, std::memory_order_relaxed);
    }
    std::atomic_thread_fence(std::memory_order_release);
    g_hc_q8_up_count.store(g_hc_q8_up_list.size(), std::memory_order_release);
}

void hc_q8_up_register(const void* p) {
    if (!p) return;
    std::lock_guard<std::mutex> lock(g_hc_q8_mu);
    if (std::find(g_hc_q8_up_list.begin(), g_hc_q8_up_list.end(), p) != g_hc_q8_up_list.end()) return;
    if (g_hc_q8_up_list.size() * 2 + 16 >= kHcQ8MapCap) {
        std::fprintf(stderr, "fused_gr: up-tiled hc_q8 registry full\n");
        std::exit(1);
    }
    g_hc_q8_up_list.push_back(p);
    hc_q8_up_rebuild_map_locked();
}

void hc_q8_unregister(const void* p) {
    if (!p) return;
    std::lock_guard<std::mutex> lock(g_hc_q8_mu);
    if (g_hc_q8_count.load(std::memory_order_acquire) != 0) {
        auto it = std::find(g_hc_q8_list.begin(), g_hc_q8_list.end(), p);
        if (it != g_hc_q8_list.end()) {
            g_hc_q8_list.erase(it);
            hc_q8_rebuild_map_locked();
        }
    }
    if (g_hc_q8_up_count.load(std::memory_order_acquire) != 0) {
        auto it = std::find(g_hc_q8_up_list.begin(), g_hc_q8_up_list.end(), p);
        if (it != g_hc_q8_up_list.end()) {
            g_hc_q8_up_list.erase(it);
            hc_q8_up_rebuild_map_locked();
        }
    }
}

__device__ __forceinline__ int gr_dp4a(int a, int b, int c) {
#if !defined(__HIPCC__)
    return __dp4a(a, b, c);
#else
    int s = c;
    for (int i = 0; i < 4; ++i) s += int(int8_t(a >> (8 * i))) * int(int8_t(b >> (8 * i)));
    return s;
#endif
}

__device__ __forceinline__ float gr_ldcg_f32(const float* p) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile float*>(p);
#endif
}

constexpr int PKC = 512;
constexpr int PNKC = D / PKC;
constexpr int PCPS = N / PKC;
constexpr int PRPW = 4;
constexpr int PRG = LR / (WARPS * PRPW);
static_assert(N % PKC == 0 && D % PKC == 0, "packed hc_q8 requires n_embd divisible by 512");

template <int T, int RPW = PRPW>
__global__ void __launch_bounds__(THREADS) gr_down_q8_packed_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    static_assert((size_t) PNKC * (PR + 1) <= (size_t) D, "packed part+ssg fits in xn_scratch");
    __shared__ __align__(16) float4 xs[T][4][34];
    __shared__ float red[4][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / PCPS;
    const int row0 = (rg * WARPS + warp) * RPW;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    uint4 q4[RPW];
    float dq[RPW];
    {
        const int8_t* wb_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_down);
        const uint16_t* wb_ds = reinterpret_cast<const uint16_t*>(wb_qs + (size_t) LR * D);
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int rr = row0 + r;
            const uint4* qptr = reinterpret_cast<const uint4*>(wb_qs + (size_t) rr * D + (size_t) kc * PKC);
            q4[r] = __ldg(qptr + lane);
            const uint32_t* dptr = reinterpret_cast<const uint32_t*>(wb_ds + (size_t) rr * (D / 32) + (size_t) kc * (PKC / 32));
            const uint32_t sd = (lane < 8) ? __ldg(dptr + lane) : 0u;
            const uint32_t pair = __shfl_sync(0xffffffffu, sd, lane >> 2);
            dq[r] = __half2float(__ushort_as_half((unsigned short) ((lane & 2) ? (pair >> 16) : (pair & 0xffffu))));
        }
    }

    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    static_assert(PKC / 4 == 128 && THREADS >= 128, "128 staging chunks for 512 cols");
    if (t < PKC / 4) {
        const int col = kc * PKC + 4 * t;
        const int lw = t >> 2, ww = t & 3;
        const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k0 = 0; k0 < T; k0 += 2) {
            const int k1 = k0 + 1;
            const FusedGrArgs& a0 = m.a[k0];
            float4 r0 = __ldg(reinterpret_cast<const float4*>(a0.R + col));
            float4 b0{};
            float gw0 = 0.0f;
            if (a0.apply) {
                b0 = __ldg(reinterpret_cast<const float4*>(a0.bo_prev + (col - c * N)));
                gw0 = 2.0f * sigmoidf_(__ldg(a0.inj_prev + c) / (float) HC);
            }
            float4 r1{}, b1{};
            float gw1 = 0.0f;
            if (k1 < T) {
                const FusedGrArgs& a1 = m.a[k1];
                r1 = __ldg(reinterpret_cast<const float4*>(a1.R + col));
                if (a1.apply) {
                    b1 = __ldg(reinterpret_cast<const float4*>(a1.bo_prev + (col - c * N)));
                    gw1 = 2.0f * sigmoidf_(__ldg(a1.inj_prev + c) / (float) HC);
                }
            }
            if (a0.apply) {
                r0.x = fmaf(b0.x, gw0, r0.x); r0.y = fmaf(b0.y, gw0, r0.y);
                r0.z = fmaf(b0.z, gw0, r0.z); r0.w = fmaf(b0.w, gw0, r0.w);
            }
            ssp[k0] = r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w;
            xs[k0][ww][lw] = make_float4(r0.x * gn.x, r0.y * gn.y, r0.z * gn.z, r0.w * gn.w);
            if (k1 < T) {
                if (m.a[k1].apply) {
                    r1.x = fmaf(b1.x, gw1, r1.x); r1.y = fmaf(b1.y, gw1, r1.y);
                    r1.z = fmaf(b1.z, gw1, r1.z); r1.w = fmaf(b1.w, gw1, r1.w);
                }
                ssp[k1] = r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w;
                xs[k1][ww][lw] = make_float4(r1.x * gn.x, r1.y * gn.y, r1.z * gn.z, r1.w * gn.w);
            }
        }
    }
    if (warp < 4) {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) s += red[w][t];
        ssg[t * PNKC + kc] = s;
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
        const float d = dq[r];
        const uint32_t qs[4] = {q4[r].x, q4[r].y, q4[r].z, q4[r].w};
#pragma unroll
        for (int m0 = 0; m0 < 4; ++m0) {
            const float4 wf = q8_four(qs[m0], d);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = xs[k][m0][lane];
                acc[k] = fmaf(wf.x, x.x, acc[k]); acc[k] = fmaf(wf.y, x.y, acc[k]);
                acc[k] = fmaf(wf.z, x.z, acc[k]); acc[k] = fmaf(wf.w, x.w, acc[k]);
            }
        }
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * PNKC + kc) * PR + (row0 + r)] = v;
    }
    if (rg == 0 && warp < HC && (m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr)) {
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
        if (m.a[0].q8_inject == nullptr) {
            const uint4* wi4 = reinterpret_cast<const uint4*>(m.a[0].w_inject + (size_t) warp * D + (size_t) kc * PKC);
            const uint4 wi0 = __ldg(wi4 + 2 * lane), wi1 = __ldg(wi4 + 2 * lane + 1);
            const float4 w0 = make_float4(__uint_as_float(wi0.x << 16), __uint_as_float(wi0.x & 0xffff0000u),
                                          __uint_as_float(wi0.y << 16), __uint_as_float(wi0.y & 0xffff0000u));
            const float4 w1 = make_float4(__uint_as_float(wi0.z << 16), __uint_as_float(wi0.z & 0xffff0000u),
                                          __uint_as_float(wi0.w << 16), __uint_as_float(wi0.w & 0xffff0000u));
            const float4 w2 = make_float4(__uint_as_float(wi1.x << 16), __uint_as_float(wi1.x & 0xffff0000u),
                                          __uint_as_float(wi1.y << 16), __uint_as_float(wi1.y & 0xffff0000u));
            const float4 w3 = make_float4(__uint_as_float(wi1.z << 16), __uint_as_float(wi1.z & 0xffff0000u),
                                          __uint_as_float(wi1.w << 16), __uint_as_float(wi1.w & 0xffff0000u));
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x0 = xs[k][0][lane], x1 = xs[k][1][lane], x2 = xs[k][2][lane], x3 = xs[k][3][lane];
                acc[k] = fmaf(w0.x, x0.x, acc[k]); acc[k] = fmaf(w0.y, x0.y, acc[k]);
                acc[k] = fmaf(w0.z, x0.z, acc[k]); acc[k] = fmaf(w0.w, x0.w, acc[k]);
                acc[k] = fmaf(w1.x, x1.x, acc[k]); acc[k] = fmaf(w1.y, x1.y, acc[k]);
                acc[k] = fmaf(w1.z, x1.z, acc[k]); acc[k] = fmaf(w1.w, x1.w, acc[k]);
                acc[k] = fmaf(w2.x, x2.x, acc[k]); acc[k] = fmaf(w2.y, x2.y, acc[k]);
                acc[k] = fmaf(w2.z, x2.z, acc[k]); acc[k] = fmaf(w2.w, x2.w, acc[k]);
                acc[k] = fmaf(w3.x, x3.x, acc[k]); acc[k] = fmaf(w3.y, x3.y, acc[k]);
                acc[k] = fmaf(w3.z, x3.z, acc[k]); acc[k] = fmaf(w3.w, x3.w, acc[k]);
            }
        } else {
            const int8_t* wb_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_inject);
            const uint16_t* wb_ds = reinterpret_cast<const uint16_t*>(wb_qs + (size_t) HC * D);
            const uint4* qptr = reinterpret_cast<const uint4*>(wb_qs + (size_t) warp * D + (size_t) kc * PKC);
            const uint4 iq = __ldg(qptr + lane);
            const uint32_t* dptr = reinterpret_cast<const uint32_t*>(wb_ds + (size_t) warp * (D / 32) + (size_t) kc * (PKC / 32));
            const uint32_t sd = (lane < 8) ? __ldg(dptr + lane) : 0u;
            const uint32_t pair = __shfl_sync(0xffffffffu, sd, lane >> 2);
            const float d = __half2float(__ushort_as_half((unsigned short) ((lane & 2) ? (pair >> 16) : (pair & 0xffffu))));
            const uint32_t qs[4] = {iq.x, iq.y, iq.z, iq.w};
#pragma unroll
            for (int m0 = 0; m0 < 4; ++m0) {
                const float4 wf = q8_four(qs[m0], d);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = xs[k][m0][lane];
                    acc[k] = fmaf(wf.x, x.x, acc[k]); acc[k] = fmaf(wf.y, x.y, acc[k]);
                    acc[k] = fmaf(wf.z, x.z, acc[k]); acc[k] = fmaf(wf.w, x.w, acc[k]);
                }
            }
        }
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * PNKC + kc) * PR + (LR + warp)] = v;
    }
}

__device__ __forceinline__ int gr_lo_idx(int col) { return col + ((col >> 5) << 2); }

template <int T>
__global__ void __launch_bounds__(THREADS, 3) gr_up_q8_packed_kernel(GrMulti m, const float* __restrict__ part,
                                                                     const float* __restrict__ ssg) {
    static_assert(LR == 320 && HC == 4 && UPM_COLS == 16 && THREADS == 256, "packed gr_up geometry");
    __shared__ __align__(16) float lo[T][360];
    __shared__ float rsS[T][HC];
    __shared__ float g_out[T][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int j = lane & 7, row_g = lane >> 3;
    const int d0 = blockIdx.x * UPM_COLS;

    const int8_t* up_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_up);
    const uint16_t* up_ds = reinterpret_cast<const uint16_t*>(up_qs + (size_t) D * LR);

    uint4 w0[2], w1[2];
    uint2 w2[2];
    float d0w[2], d1w[2], d2w[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = warp * 8 + p * 4 + row_g;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const int8_t* qs_row = up_qs + (size_t) i * LR;
        w0[p] = __ldg(reinterpret_cast<const uint4*>(qs_row) + j);
        w1[p] = __ldg(reinterpret_cast<const uint4*>(qs_row + 128) + j);
        w2[p] = __ldg(reinterpret_cast<const uint2*>(qs_row + 256) + j);
        const uint32_t* ds32 = reinterpret_cast<const uint32_t*>(up_ds + (size_t) i * (LR / 32));
        const uint32_t s_raw = (j < 5) ? __ldg(ds32 + j) : 0u;
        const uint32_t p0 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + (j >> 2));
        const uint32_t p1 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 2 + (j >> 2));
        const uint32_t p2 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 4);
        d0w[p] = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p0 >> 16) : (p0 & 0xffffu))));
        d1w[p] = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p1 >> 16) : (p1 & 0xffffu))));
        d2w[p] = __half2float(__ushort_as_half((unsigned short) ((j & 4) ? (p2 >> 16) : (p2 & 0xffffu))));
    }

    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < PCPS; ++q) ss += ssg[k * PNKC + c * PCPS + q];
        const float rs = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = rs;
        if (blockIdx.x == 0) m.a[k].rs[c] = rs;
    }
    __syncthreads();

    for (int idx = t; idx < T * LR; idx += THREADS) {
        const int k = idx / LR, r = idx - k * LR;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float psum = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS; ++q) psum += part[((size_t) k * PNKC + c * PCPS + q) * PR + r];
            sum = fmaf(rsS[k][c], psum, sum);
        }
        const float x = sum / (float) HC;
        lo[k][gr_lo_idx(r)] = x / (1.0f + __expf(-x));
    }
    if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
        const int k = t / HC, rr = t - k * HC;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float psum = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS; ++q) psum += part[((size_t) k * PNKC + c * PCPS + q) * PR + (LR + rr)];
            sum = fmaf(rsS[k][c], psum, sum);
        }
        m.a[k].inject_out[rr] = sum;
    }
    __syncthreads();

    const bool apply = j < T && m.a[j < T ? j : 0].apply;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = warp * 8 + p * 4 + row_g;
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
        {
            const float d = d0w[p];
            const uint32_t qw[4] = {w0[p].x, w0[p].y, w0[p].z, w0[p].w};
            const int lbase0 = gr_lo_idx(16 * j);
#pragma unroll
            for (int m0 = 0; m0 < 4; ++m0) {
                const float4 wf = q8_four(qw[m0], d);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][lbase0 + 4 * m0]);
                    acc[k] = fmaf(wf.x, x.x, acc[k]); acc[k] = fmaf(wf.y, x.y, acc[k]);
                    acc[k] = fmaf(wf.z, x.z, acc[k]); acc[k] = fmaf(wf.w, x.w, acc[k]);
                }
            }
        }
        {
            const float d = d1w[p];
            const uint32_t qw[4] = {w1[p].x, w1[p].y, w1[p].z, w1[p].w};
            const int lbase1 = gr_lo_idx(128 + 16 * j);
#pragma unroll
            for (int m0 = 0; m0 < 4; ++m0) {
                const float4 wf = q8_four(qw[m0], d);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][lbase1 + 4 * m0]);
                    acc[k] = fmaf(wf.x, x.x, acc[k]); acc[k] = fmaf(wf.y, x.y, acc[k]);
                    acc[k] = fmaf(wf.z, x.z, acc[k]); acc[k] = fmaf(wf.w, x.w, acc[k]);
                }
            }
        }
        {
            const float d = d2w[p];
            const uint32_t qw[2] = {w2[p].x, w2[p].y};
            const int lbase2 = gr_lo_idx(256 + 8 * j);
#pragma unroll
            for (int m0 = 0; m0 < 2; ++m0) {
                const float4 wf = q8_four(qw[m0], d);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&lo[k][lbase2 + 4 * m0]);
                    acc[k] = fmaf(wf.x, x.x, acc[k]); acc[k] = fmaf(wf.y, x.y, acc[k]);
                    acc[k] = fmaf(wf.z, x.z, acc[k]); acc[k] = fmaf(wf.w, x.w, acc[k]);
                }
            }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float s = xor8(acc[k]);
            if (j == k) mine = s;
        }
        if (j < T) {
            const FusedGrArgs& a = m.a[j];
            float x0 = __ldg(a.R + i);
            if (apply) {
                x0 = fmaf(__ldg(a.bo_prev + d0 + dd), 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC), x0);
                a.R_out[i] = x0;
            }
            const float x = x0 * __ldg(a.w_norm + i) * rsS[j][c];
            g_out[j][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g_out[k][c][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);
}

// 3-kernel option (STRATA_HC_Q8_3K=1): compute rs + lo + inject ONCE in 10 blocks, eliminating 160x redundant L2 reads and __expf!
template <int T>
__global__ void __launch_bounds__(256) gr_mid_q8_kernel(GrMulti m, const float* __restrict__ part,
                                                        const float* __restrict__ ssg) {
    __shared__ float rsS[T][HC];
    const int t = threadIdx.x;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < PCPS; ++q) ss += ssg[k * PNKC + c * PCPS + q];
        const float rs = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = rs;
        if (blockIdx.x == 0) m.a[k].rs[c] = rs;
    }
    __syncthreads();
    const int r0 = blockIdx.x * 32;
    if (t < T * 32) {
        const int k = t >> 5, r = r0 + (t & 31);
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float psum = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS; ++q) psum += part[((size_t) k * PNKC + c * PCPS + q) * PR + r];
            sum = fmaf(rsS[k][c], psum, sum);
        }
        const float x = sum / (float) HC;
        m.a[k].lo[r] = x / (1.0f + __expf(-x));
    }
    if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
        const int k = t / HC, rr = t - k * HC;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float psum = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS; ++q) psum += part[((size_t) k * PNKC + c * PCPS + q) * PR + (LR + rr)];
            sum = fmaf(rsS[k][c], psum, sum);
        }
        m.a[k].inject_out[rr] = sum;
    }
}

template <int T>
__global__ void __launch_bounds__(256) gr_up_q8_only_kernel(GrMulti m) {
    constexpr int U_COLS = 8;
    static_assert(LR == 320 && HC == 4 && N % U_COLS == 0, "gr_up_q8_only geometry");
    __shared__ __align__(16) float lo[T][360];
    __shared__ float g_out[T][HC][U_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int j = lane & 7, row_g = lane >> 3;
    const int d0 = blockIdx.x * U_COLS;

    const int8_t* up_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_up);
    const uint16_t* up_ds = reinterpret_cast<const uint16_t*>(up_qs + (size_t) D * LR);

    const int r = warp * 4 + row_g;
    const int c = r / U_COLS, dd = r - c * U_COLS, i = c * N + d0 + dd;
    const int8_t* qs_row = up_qs + (size_t) i * LR;
    const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(qs_row) + j);
    const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(qs_row + 128) + j);
    const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(qs_row + 256) + j);
    const uint32_t* ds32 = reinterpret_cast<const uint32_t*>(up_ds + (size_t) i * (LR / 32));
    const uint32_t s_raw = (j < 5) ? __ldg(ds32 + j) : 0u;
    const uint32_t p0 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + (j >> 2));
    const uint32_t p1 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 2 + (j >> 2));
    const uint32_t p2 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 4);
    const float d0w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p0 >> 16) : (p0 & 0xffffu))));
    const float d1w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p1 >> 16) : (p1 & 0xffffu))));
    const float d2w = __half2float(__ushort_as_half((unsigned short) ((j & 4) ? (p2 >> 16) : (p2 & 0xffffu))));

    for (int idx = t; idx < T * LR; idx += 256) {
        const int k = idx / LR, rr = idx - k * LR;
        lo[k][gr_lo_idx(rr)] = m.a[k].lo[rr];
    }
    __syncthreads();

    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;
    {
        const uint32_t qw[4] = {w0.x, w0.y, w0.z, w0.w};
        const int lbase0 = gr_lo_idx(16 * j);
#pragma unroll
        for (int m0 = 0; m0 < 4; ++m0) {
            const float4 wf = q8_four(qw[m0], d0w);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&lo[k][lbase0 + 4 * m0]);
                acc[k] = fmaf(wf.x, x.x, acc[k]); acc[k] = fmaf(wf.y, x.y, acc[k]);
                acc[k] = fmaf(wf.z, x.z, acc[k]); acc[k] = fmaf(wf.w, x.w, acc[k]);
            }
        }
    }
    {
        const uint32_t qw[4] = {w1.x, w1.y, w1.z, w1.w};
        const int lbase1 = gr_lo_idx(128 + 16 * j);
#pragma unroll
        for (int m0 = 0; m0 < 4; ++m0) {
            const float4 wf = q8_four(qw[m0], d1w);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&lo[k][lbase1 + 4 * m0]);
                acc[k] = fmaf(wf.x, x.x, acc[k]); acc[k] = fmaf(wf.y, x.y, acc[k]);
                acc[k] = fmaf(wf.z, x.z, acc[k]); acc[k] = fmaf(wf.w, x.w, acc[k]);
            }
        }
    }
    {
        const uint32_t qw[2] = {w2.x, w2.y};
        const int lbase2 = gr_lo_idx(256 + 8 * j);
#pragma unroll
        for (int m0 = 0; m0 < 2; ++m0) {
            const float4 wf = q8_four(qw[m0], d2w);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&lo[k][lbase2 + 4 * m0]);
                acc[k] = fmaf(wf.x, x.x, acc[k]); acc[k] = fmaf(wf.y, x.y, acc[k]);
                acc[k] = fmaf(wf.z, x.z, acc[k]); acc[k] = fmaf(wf.w, x.w, acc[k]);
            }
        }
    }
    float mine = 0.0f;
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float s = xor8(acc[k]);
        if (j == k) mine = s;
    }
    if (j < T) {
        const FusedGrArgs& a = m.a[j];
        float x0 = __ldg(a.R + i);
        if (a.apply) {
            x0 = fmaf(__ldg(a.bo_prev + d0 + dd), 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC), x0);
            a.R_out[i] = x0;
        }
        const float x = x0 * __ldg(a.w_norm + i) * a.rs[c];
        g_out[j][c][dd] = x * sigmoidf_(mine);
    }
    __syncthreads();
    for (int idx = t; idx < T * U_COLS; idx += 256) {
        const int k = idx / U_COLS, col = idx - k * U_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) sum += g_out[k][cc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) {
        __shared__ int last;
        __threadfence();
        __syncthreads();
        if (t == 0) {
            unsigned* cnt = m.a[0].q8_cnt + d0 / 32;
            last = atomicAdd(cnt, 1u) == 3u;
            if (last) atomicExch(cnt, 0u);
        }
        __syncthreads();
        if (!last) return;
        if (warp >= T) return;
        const int c0 = (d0 / 32) * 32;
        const float xi = gr_ldcg_f32(m.a[warp].mixed + c0 + lane);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

template <int T, int RPW = PRPW>
__global__ void __launch_bounds__(THREADS) gr_down_q8_dp4a_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    static_assert(LR % (WARPS * RPW) == 0, "RPW must divide LR / WARPS");
    constexpr int P = pow2_ceil(T);
    __shared__ __align__(16) int32_t xq[T][16][8];
    __shared__ float xd[T][16];
    __shared__ float red[8][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / PCPS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    const int row0 = (rg * WARPS + warp) * RPW;
    uint4 q4[RPW];
    float dq[RPW];
    {
        const int8_t* wb_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_down);
        const uint16_t* wb_ds = reinterpret_cast<const uint16_t*>(wb_qs + (size_t) LR * D);
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int rr = row0 + r;
            const uint4* qptr = reinterpret_cast<const uint4*>(wb_qs + (size_t) rr * D + (size_t) kc * PKC);
            q4[r] = __ldg(qptr + lane);
            const uint32_t* dptr = reinterpret_cast<const uint32_t*>(wb_ds + (size_t) rr * (D / 32) + (size_t) kc * (PKC / 32));
            const uint32_t sd = (lane < 8) ? __ldg(dptr + lane) : 0u;
            const uint32_t pair = __shfl_sync(0xffffffffu, sd, lane >> 2);
            dq[r] = __half2float(__ushort_as_half((unsigned short) ((lane & 2) ? (pair >> 16) : (pair & 0xffffu))));
        }
    }

    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    static_assert(PKC / 4 == 128 && THREADS >= 128, "128 float4 chunks for 512 cols");
    if (t < PKC / 4) {
        const int col = kc * PKC + 4 * t;
        const int blk_id = t >> 3, sub8 = t & 7;
        const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            float4 r0 = __ldg(reinterpret_cast<const float4*>(a.R + col));
            if (a.apply) {
                const float4 b0 = __ldg(reinterpret_cast<const float4*>(a.bo_prev + (col - c * N)));
                const float gw = 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC);
                r0.x = fmaf(b0.x, gw, r0.x); r0.y = fmaf(b0.y, gw, r0.y);
                r0.z = fmaf(b0.z, gw, r0.z); r0.w = fmaf(b0.w, gw, r0.w);
            }
            ssp[k] += r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w;
            const float x0 = r0.x * gn.x, x1 = r0.y * gn.y, x2 = r0.z * gn.z, x3 = r0.w * gn.w;
            float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            auto qclip = [&](float xv) -> uint32_t {
                int q = __float2int_rn(xv * inv);
                q = q > 127 ? 127 : (q < -127 ? -127 : q);
                return (uint32_t) (uint8_t) q;
            };
            const uint32_t packed = qclip(x0) | (qclip(x1) << 8) | (qclip(x2) << 16) | (qclip(x3) << 24);
            xq[k][blk_id][sub8] = (int32_t) packed;
            if (sub8 == 0) xd[k][blk_id] = d;
        }
    }
    if (warp < 4) {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) s += red[w][t];
        ssg[t * PNKC + kc] = s;
    }

    const int blk_idx = lane >> 1;
    const int half_off = (lane & 1) * 4;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
        const float dw = dq[r];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const int4 xv = *reinterpret_cast<const int4*>(&xq[k][blk_idx][half_off]);
            int s = gr_dp4a((int) q4[r].x, xv.x, 0);
            s = gr_dp4a((int) q4[r].y, xv.y, s);
            s = gr_dp4a((int) q4[r].z, xv.z, s);
            s = gr_dp4a((int) q4[r].w, xv.w, s);
            acc[k] = (dw * xd[k][blk_idx]) * (float) s;
        }
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * PNKC + kc) * PR + (row0 + r)] = v;
    }

    if (rg == 0 && warp < HC && (m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr)) {
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
        if (m.a[0].q8_inject == nullptr) {
            const uint4* wi4 = reinterpret_cast<const uint4*>(m.a[0].w_inject + (size_t) warp * D + (size_t) kc * PKC);
            const uint4 wi0 = __ldg(wi4 + 2 * lane), wi1 = __ldg(wi4 + 2 * lane + 1);
            const float4 w0 = make_float4(__uint_as_float(wi0.x << 16), __uint_as_float(wi0.x & 0xffff0000u),
                                          __uint_as_float(wi0.y << 16), __uint_as_float(wi0.y & 0xffff0000u));
            const float4 w1 = make_float4(__uint_as_float(wi0.z << 16), __uint_as_float(wi0.z & 0xffff0000u),
                                          __uint_as_float(wi0.w << 16), __uint_as_float(wi0.w & 0xffff0000u));
            const float4 w2 = make_float4(__uint_as_float(wi1.x << 16), __uint_as_float(wi1.x & 0xffff0000u),
                                          __uint_as_float(wi1.y << 16), __uint_as_float(wi1.y & 0xffff0000u));
            const float4 w3 = make_float4(__uint_as_float(wi1.z << 16), __uint_as_float(wi1.z & 0xffff0000u),
                                          __uint_as_float(wi1.w << 16), __uint_as_float(wi1.w & 0xffff0000u));
            const int col4 = kc * PKC + 16 * lane;
            const float4* wn4 = reinterpret_cast<const float4*>(m.a[0].w_norm + col4);
            const float4 gn0 = __ldg(wn4), gn1 = __ldg(wn4 + 1), gn2 = __ldg(wn4 + 2), gn3 = __ldg(wn4 + 3);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const FusedGrArgs& a = m.a[k];
                const float4* r4p = reinterpret_cast<const float4*>(a.R + col4);
                float4 rx0 = __ldg(r4p), rx1 = __ldg(r4p + 1), rx2 = __ldg(r4p + 2), rx3 = __ldg(r4p + 3);
                if (a.apply) {
                    const float gw = 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC);
                    const float4* b4p = reinterpret_cast<const float4*>(a.bo_prev + (col4 - c * N));
                    const float4 bx0 = __ldg(b4p), bx1 = __ldg(b4p + 1), bx2 = __ldg(b4p + 2), bx3 = __ldg(b4p + 3);
                    rx0.x = fmaf(bx0.x, gw, rx0.x); rx0.y = fmaf(bx0.y, gw, rx0.y); rx0.z = fmaf(bx0.z, gw, rx0.z); rx0.w = fmaf(bx0.w, gw, rx0.w);
                    rx1.x = fmaf(bx1.x, gw, rx1.x); rx1.y = fmaf(bx1.y, gw, rx1.y); rx1.z = fmaf(bx1.z, gw, rx1.z); rx1.w = fmaf(bx1.w, gw, rx1.w);
                    rx2.x = fmaf(bx2.x, gw, rx2.x); rx2.y = fmaf(bx2.y, gw, rx2.y); rx2.z = fmaf(bx2.z, gw, rx2.z); rx2.w = fmaf(bx2.w, gw, rx2.w);
                    rx3.x = fmaf(bx3.x, gw, rx3.x); rx3.y = fmaf(bx3.y, gw, rx3.y); rx3.z = fmaf(bx3.z, gw, rx3.z); rx3.w = fmaf(bx3.w, gw, rx3.w);
                }
                acc[k] = fmaf(w0.x, rx0.x * gn0.x, acc[k]); acc[k] = fmaf(w0.y, rx0.y * gn0.y, acc[k]);
                acc[k] = fmaf(w0.z, rx0.z * gn0.z, acc[k]); acc[k] = fmaf(w0.w, rx0.w * gn0.w, acc[k]);
                acc[k] = fmaf(w1.x, rx1.x * gn1.x, acc[k]); acc[k] = fmaf(w1.y, rx1.y * gn1.y, acc[k]);
                acc[k] = fmaf(w1.z, rx1.z * gn1.z, acc[k]); acc[k] = fmaf(w1.w, rx1.w * gn1.w, acc[k]);
                acc[k] = fmaf(w2.x, rx2.x * gn2.x, acc[k]); acc[k] = fmaf(w2.y, rx2.y * gn2.y, acc[k]);
                acc[k] = fmaf(w2.z, rx2.z * gn2.z, acc[k]); acc[k] = fmaf(w2.w, rx2.w * gn2.w, acc[k]);
                acc[k] = fmaf(w3.x, rx3.x * gn3.x, acc[k]); acc[k] = fmaf(w3.y, rx3.y * gn3.y, acc[k]);
                acc[k] = fmaf(w3.z, rx3.z * gn3.z, acc[k]); acc[k] = fmaf(w3.w, rx3.w * gn3.w, acc[k]);
            }
        } else {
            const int8_t* wb_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_inject);
            const uint16_t* wb_ds = reinterpret_cast<const uint16_t*>(wb_qs + (size_t) HC * D);
            const uint4* qptr = reinterpret_cast<const uint4*>(wb_qs + (size_t) warp * D + (size_t) kc * PKC);
            const uint4 iq = __ldg(qptr + lane);
            const uint32_t* dptr = reinterpret_cast<const uint32_t*>(wb_ds + (size_t) warp * (D / 32) + (size_t) kc * (PKC / 32));
            const uint32_t sd = (lane < 8) ? __ldg(dptr + lane) : 0u;
            const uint32_t pair = __shfl_sync(0xffffffffu, sd, lane >> 2);
            const float d = __half2float(__ushort_as_half((unsigned short) ((lane & 2) ? (pair >> 16) : (pair & 0xffffu))));
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const int4 xv = *reinterpret_cast<const int4*>(&xq[k][blk_idx][half_off]);
                int s = gr_dp4a((int) iq.x, xv.x, 0);
                s = gr_dp4a((int) iq.y, xv.y, s);
                s = gr_dp4a((int) iq.z, xv.z, s);
                s = gr_dp4a((int) iq.w, xv.w, s);
                acc[k] = (d * xd[k][blk_idx]) * (float) s;
            }
        }
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * PNKC + kc) * PR + (LR + warp)] = v;
    }
}

template <int T, int RPW = PRPW>
__global__ void __launch_bounds__(128) gr_down_q8_dp4a_128_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int D_THREADS = 128;
    constexpr int D_WARPS = 4;
    static_assert(LR % (D_WARPS * RPW) == 0, "RPW must divide LR / 4");
    constexpr int P = pow2_ceil(T);
    __shared__ __align__(16) int32_t xq[T][16][8];
    __shared__ float xd[T][16];
    __shared__ float red[D_WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / PCPS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    const int row0 = (rg * D_WARPS + warp) * RPW;
    uint4 q4[RPW];
    float dq[RPW];
    {
        const int8_t* wb_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_down);
        const uint16_t* wb_ds = reinterpret_cast<const uint16_t*>(wb_qs + (size_t) LR * D);
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const int rr = row0 + r;
            const uint4* qptr = reinterpret_cast<const uint4*>(wb_qs + (size_t) rr * D + (size_t) kc * PKC);
            q4[r] = __ldg(qptr + lane);
            const uint32_t* dptr = reinterpret_cast<const uint32_t*>(wb_ds + (size_t) rr * (D / 32) + (size_t) kc * (PKC / 32));
            const uint32_t sd = (lane < 8) ? __ldg(dptr + lane) : 0u;
            const uint32_t pair = __shfl_sync(0xffffffffu, sd, lane >> 2);
            dq[r] = __half2float(__ushort_as_half((unsigned short) ((lane & 2) ? (pair >> 16) : (pair & 0xffffu))));
        }
    }

    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    static_assert(PKC / 4 == D_THREADS, "128 float4 chunks for 512 cols");
    {
        const int col = kc * PKC + 4 * t;
        const int blk_id = t >> 3, sub8 = t & 7;
        const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            float4 r0 = __ldg(reinterpret_cast<const float4*>(a.R + col));
            if (a.apply) {
                const float4 b0 = __ldg(reinterpret_cast<const float4*>(a.bo_prev + (col - c * N)));
                const float gw = 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC);
                r0.x = fmaf(b0.x, gw, r0.x); r0.y = fmaf(b0.y, gw, r0.y);
                r0.z = fmaf(b0.z, gw, r0.z); r0.w = fmaf(b0.w, gw, r0.w);
            }
            ssp[k] += r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w;
            const float x0 = r0.x * gn.x, x1 = r0.y * gn.y, x2 = r0.z * gn.z, x3 = r0.w * gn.w;
            float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
            const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
            auto qclip = [&](float xv) -> uint32_t {
                int q = __float2int_rn(xv * inv);
                q = q > 127 ? 127 : (q < -127 ? -127 : q);
                return (uint32_t) (uint8_t) q;
            };
            const uint32_t packed = qclip(x0) | (qclip(x1) << 8) | (qclip(x2) << 16) | (qclip(x3) << 24);
            xq[k][blk_id][sub8] = (int32_t) packed;
            if (sub8 == 0) xd[k][blk_id] = d;
        }
    }
    {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < D_WARPS; ++w) s += red[w][t];
        ssg[t * PNKC + kc] = s;
    }

    const int blk_idx = lane >> 1;
    const int half_off = (lane & 1) * 4;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
        const float dw = dq[r];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const int4 xv = *reinterpret_cast<const int4*>(&xq[k][blk_idx][half_off]);
            int s = gr_dp4a((int) q4[r].x, xv.x, 0);
            s = gr_dp4a((int) q4[r].y, xv.y, s);
            s = gr_dp4a((int) q4[r].z, xv.z, s);
            s = gr_dp4a((int) q4[r].w, xv.w, s);
            acc[k] = (dw * xd[k][blk_idx]) * (float) s;
        }
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * PNKC + kc) * PR + (row0 + r)] = v;
    }

    if (rg == 0 && (m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr)) {
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
        if (m.a[0].q8_inject == nullptr) {
            const uint4* wi4 = reinterpret_cast<const uint4*>(m.a[0].w_inject + (size_t) warp * D + (size_t) kc * PKC);
            const uint4 wi0 = __ldg(wi4 + 2 * lane), wi1 = __ldg(wi4 + 2 * lane + 1);
            const float4 w0 = make_float4(__uint_as_float(wi0.x << 16), __uint_as_float(wi0.x & 0xffff0000u),
                                          __uint_as_float(wi0.y << 16), __uint_as_float(wi0.y & 0xffff0000u));
            const float4 w1 = make_float4(__uint_as_float(wi0.z << 16), __uint_as_float(wi0.z & 0xffff0000u),
                                          __uint_as_float(wi0.w << 16), __uint_as_float(wi0.w & 0xffff0000u));
            const float4 w2 = make_float4(__uint_as_float(wi1.x << 16), __uint_as_float(wi1.x & 0xffff0000u),
                                          __uint_as_float(wi1.y << 16), __uint_as_float(wi1.y & 0xffff0000u));
            const float4 w3 = make_float4(__uint_as_float(wi1.z << 16), __uint_as_float(wi1.z & 0xffff0000u),
                                          __uint_as_float(wi1.w << 16), __uint_as_float(wi1.w & 0xffff0000u));
            const int col4 = kc * PKC + 16 * lane;
            const float4* wn4 = reinterpret_cast<const float4*>(m.a[0].w_norm + col4);
            const float4 gn0 = __ldg(wn4), gn1 = __ldg(wn4 + 1), gn2 = __ldg(wn4 + 2), gn3 = __ldg(wn4 + 3);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const FusedGrArgs& a = m.a[k];
                const float4* r4p = reinterpret_cast<const float4*>(a.R + col4);
                float4 rx0 = __ldg(r4p), rx1 = __ldg(r4p + 1), rx2 = __ldg(r4p + 2), rx3 = __ldg(r4p + 3);
                if (a.apply) {
                    const float gw = 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC);
                    const float4* b4p = reinterpret_cast<const float4*>(a.bo_prev + (col4 - c * N));
                    const float4 bx0 = __ldg(b4p), bx1 = __ldg(b4p + 1), bx2 = __ldg(b4p + 2), bx3 = __ldg(b4p + 3);
                    rx0.x = fmaf(bx0.x, gw, rx0.x); rx0.y = fmaf(bx0.y, gw, rx0.y); rx0.z = fmaf(bx0.z, gw, rx0.z); rx0.w = fmaf(bx0.w, gw, rx0.w);
                    rx1.x = fmaf(bx1.x, gw, rx1.x); rx1.y = fmaf(bx1.y, gw, rx1.y); rx1.z = fmaf(bx1.z, gw, rx1.z); rx1.w = fmaf(bx1.w, gw, rx1.w);
                    rx2.x = fmaf(bx2.x, gw, rx2.x); rx2.y = fmaf(bx2.y, gw, rx2.y); rx2.z = fmaf(bx2.z, gw, rx2.z); rx2.w = fmaf(bx2.w, gw, rx2.w);
                    rx3.x = fmaf(bx3.x, gw, rx3.x); rx3.y = fmaf(bx3.y, gw, rx3.y); rx3.z = fmaf(bx3.z, gw, rx3.z); rx3.w = fmaf(bx3.w, gw, rx3.w);
                }
                acc[k] = fmaf(w0.x, rx0.x * gn0.x, acc[k]); acc[k] = fmaf(w0.y, rx0.y * gn0.y, acc[k]);
                acc[k] = fmaf(w0.z, rx0.z * gn0.z, acc[k]); acc[k] = fmaf(w0.w, rx0.w * gn0.w, acc[k]);
                acc[k] = fmaf(w1.x, rx1.x * gn1.x, acc[k]); acc[k] = fmaf(w1.y, rx1.y * gn1.y, acc[k]);
                acc[k] = fmaf(w1.z, rx1.z * gn1.z, acc[k]); acc[k] = fmaf(w1.w, rx1.w * gn1.w, acc[k]);
                acc[k] = fmaf(w2.x, rx2.x * gn2.x, acc[k]); acc[k] = fmaf(w2.y, rx2.y * gn2.y, acc[k]);
                acc[k] = fmaf(w2.z, rx2.z * gn2.z, acc[k]); acc[k] = fmaf(w2.w, rx2.w * gn2.w, acc[k]);
                acc[k] = fmaf(w3.x, rx3.x * gn3.x, acc[k]); acc[k] = fmaf(w3.y, rx3.y * gn3.y, acc[k]);
                acc[k] = fmaf(w3.z, rx3.z * gn3.z, acc[k]); acc[k] = fmaf(w3.w, rx3.w * gn3.w, acc[k]);
            }
        } else {
            const int8_t* wb_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_inject);
            const uint16_t* wb_ds = reinterpret_cast<const uint16_t*>(wb_qs + (size_t) HC * D);
            const uint4* qptr = reinterpret_cast<const uint4*>(wb_qs + (size_t) warp * D + (size_t) kc * PKC);
            const uint4 iq = __ldg(qptr + lane);
            const uint32_t* dptr = reinterpret_cast<const uint32_t*>(wb_ds + (size_t) warp * (D / 32) + (size_t) kc * (PKC / 32));
            const uint32_t sd = (lane < 8) ? __ldg(dptr + lane) : 0u;
            const uint32_t pair = __shfl_sync(0xffffffffu, sd, lane >> 2);
            const float d = __half2float(__ushort_as_half((unsigned short) ((lane & 2) ? (pair >> 16) : (pair & 0xffffu))));
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const int4 xv = *reinterpret_cast<const int4*>(&xq[k][blk_idx][half_off]);
                int s = gr_dp4a((int) iq.x, xv.x, 0);
                s = gr_dp4a((int) iq.y, xv.y, s);
                s = gr_dp4a((int) iq.z, xv.z, s);
                s = gr_dp4a((int) iq.w, xv.w, s);
                acc[k] = (d * xd[k][blk_idx]) * (float) s;
            }
        }
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * PNKC + kc) * PR + (LR + warp)] = v;
    }
}

template <int T>
__global__ void __launch_bounds__(256) gr_mid_q8_dp4a_kernel(GrMulti m, const float* __restrict__ part,
                                                             const float* __restrict__ ssg,
                                                             int8_t* __restrict__ lo_qs, float* __restrict__ lo_d) {
    __shared__ float rsS[T][HC];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < PCPS; ++q) ss += ssg[k * PNKC + c * PCPS + q];
        const float rs = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = rs;
        if (blockIdx.x == 0) m.a[k].rs[c] = rs;
    }
    __syncthreads();
    const int r0 = blockIdx.x * 32;
    if (warp < T) {
        const int r = r0 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float psum = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS; ++q) psum += part[((size_t) warp * PNKC + c * PCPS + q) * PR + r];
            sum = fmaf(rsS[warp][c], psum, sum);
        }
        const float x = sum / (float) HC;
        const float lv = x / (1.0f + __expf(-x));
        m.a[warp].lo[r] = lv;
        float amax = fabsf(lv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(lv * inv);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        lo_qs[(size_t) warp * LR + r] = (int8_t) q;
        if (lane == 0) lo_d[warp * 10 + blockIdx.x] = d;
    }
    if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
        const int k = t / HC, rr = t - k * HC;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float psum = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS; ++q) psum += part[((size_t) k * PNKC + c * PCPS + q) * PR + (LR + rr)];
            sum = fmaf(rsS[k][c], psum, sum);
        }
        m.a[k].inject_out[rr] = sum;
    }
}

template <int T>
__global__ void __launch_bounds__(256) gr_up_q8_dp4a_kernel(GrMulti m, const int8_t* __restrict__ lo_qs,
                                                            const float* __restrict__ lo_d) {
    constexpr int U_COLS = 8;
    __shared__ __align__(16) int32_t loq[T][80];
    __shared__ float lod[T][10];
    __shared__ float g_out[T][HC][U_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int j = lane & 7, row_g = lane >> 3;
    const int d0 = blockIdx.x * U_COLS;

    const int8_t* up_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_up);
    const uint16_t* up_ds = reinterpret_cast<const uint16_t*>(up_qs + (size_t) D * LR);

    const int r = warp * 4 + row_g;
    const int c = r / U_COLS, dd = r - c * U_COLS, i = c * N + d0 + dd;
    const int8_t* qs_row = up_qs + (size_t) i * LR;
    const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(qs_row) + j);
    const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(qs_row + 128) + j);
    const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(qs_row + 256) + j);
    const uint32_t* ds32 = reinterpret_cast<const uint32_t*>(up_ds + (size_t) i * (LR / 32));
    const uint32_t s_raw = (j < 5) ? __ldg(ds32 + j) : 0u;
    const uint32_t p0 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + (j >> 2));
    const uint32_t p1 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 2 + (j >> 2));
    const uint32_t p2 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 4);
    const float d0w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p0 >> 16) : (p0 & 0xffffu))));
    const float d1w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p1 >> 16) : (p1 & 0xffffu))));
    const float d2w = __half2float(__ushort_as_half((unsigned short) ((j & 4) ? (p2 >> 16) : (p2 & 0xffffu))));

    const int32_t* lqs32 = reinterpret_cast<const int32_t*>(lo_qs);
    for (int idx = t; idx < T * 80; idx += 256) {
        const int k = idx / 80, col = idx - k * 80;
        loq[k][col] = lqs32[idx];
    }
    for (int idx = t; idx < T * 10; idx += 256) {
        const int k = idx / 10, b = idx - k * 10;
        lod[k][b] = lo_d[idx];
    }
    __syncthreads();

    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const int4 lv0 = *reinterpret_cast<const int4*>(&loq[k][4 * j]);
        const int4 lv1 = *reinterpret_cast<const int4*>(&loq[k][32 + 4 * j]);
        const int2 lv2 = *reinterpret_cast<const int2*>(&loq[k][64 + 2 * j]);
        int s0 = gr_dp4a((int) w0.x, lv0.x, 0);
        s0 = gr_dp4a((int) w0.y, lv0.y, s0);
        s0 = gr_dp4a((int) w0.z, lv0.z, s0);
        s0 = gr_dp4a((int) w0.w, lv0.w, s0);
        int s1 = gr_dp4a((int) w1.x, lv1.x, 0);
        s1 = gr_dp4a((int) w1.y, lv1.y, s1);
        s1 = gr_dp4a((int) w1.z, lv1.z, s1);
        s1 = gr_dp4a((int) w1.w, lv1.w, s1);
        int s2 = gr_dp4a((int) w2.x, lv2.x, 0);
        s2 = gr_dp4a((int) w2.y, lv2.y, s2);
        const float f0 = (d0w * lod[k][j >> 1]) * (float) s0;
        const float f1 = (d1w * lod[k][4 + (j >> 1)]) * (float) s1;
        const float f2 = (d2w * lod[k][8 + (j >> 2)]) * (float) s2;
        acc[k] = f0 + f1 + f2;
    }

    float mine = 0.0f;
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float s = xor8(acc[k]);
        if (j == k) mine = s;
    }
    if (j < T) {
        const FusedGrArgs& a = m.a[j];
        float x0 = __ldg(a.R + i);
        if (a.apply) {
            x0 = fmaf(__ldg(a.bo_prev + d0 + dd), 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC), x0);
            a.R_out[i] = x0;
        }
        const float x = x0 * __ldg(a.w_norm + i) * a.rs[c];
        g_out[j][c][dd] = x * sigmoidf_(mine);
    }
    __syncthreads();
    for (int idx = t; idx < T * U_COLS; idx += 256) {
        const int k = idx / U_COLS, col = idx - k * U_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) sum += g_out[k][cc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) {
        __shared__ int last;
        __threadfence();
        __syncthreads();
        if (t == 0) {
            unsigned* cnt = m.a[0].q8_cnt + d0 / 32;
            last = atomicAdd(cnt, 1u) == 3u;
            if (last) atomicExch(cnt, 0u);
        }
        __syncthreads();
        if (!last) return;
        if (warp >= T) return;
        const int c0 = (d0 / 32) * 32;
        const float xi = gr_ldcg_f32(m.a[warp].mixed + c0 + lane);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

template <int T>
__global__ void __launch_bounds__(128) gr_mid_q8_dp4a_fast_kernel(GrMulti m, const float* __restrict__ part,
                                                                  const float* __restrict__ ssg,
                                                                  int8_t* __restrict__ lo_qs, float* __restrict__ lo_d) {
    static_assert(HC == 4, "gr_mid_q8_dp4a_fast assumes HC == 4");
    __shared__ float rsS[HC];
    __shared__ float ch_p[HC][32];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int k = (int) blockIdx.y;
    const int bx = (int) blockIdx.x;
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < PCPS; ++q) ss += ssg[k * PNKC + t * PCPS + q];
        const float rs = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[t] = rs;
        if (bx == 0) m.a[k].rs[t] = rs;
    }
    __syncthreads();
    const int r = bx * 32 + lane;
    {
        float psum = 0.0f;
#pragma unroll
        for (int q = 0; q < PCPS; ++q) psum += part[((size_t) k * PNKC + warp * PCPS + q) * PR + r];
        ch_p[warp][lane] = psum;
    }
    __syncthreads();
    if (warp == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum = fmaf(rsS[c], ch_p[c][lane], sum);
        const float x = sum / (float) HC;
        const float lv = x / (1.0f + __expf(-x));
        m.a[k].lo[r] = lv;
        float amax = fabsf(lv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(lv * inv);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        lo_qs[(size_t) k * LR + r] = (int8_t) q;
        if (lane == 0) lo_d[k * 10 + bx] = d;
    }
    if (bx == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && warp == 1 && lane < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float psum = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS; ++q) psum += part[((size_t) k * PNKC + c * PCPS + q) * PR + (LR + lane)];
            sum = fmaf(rsS[c], psum, sum);
        }
        m.a[k].inject_out[lane] = sum;
    }
}

template <int T, int U_TH>
__global__ void __launch_bounds__(U_TH) gr_up_q8_dp4a_q32_kernel(GrMulti m, const int8_t* __restrict__ lo_qs,
                                                                 const float* __restrict__ lo_d) {
    static_assert(HC == 4 && LR == 320 && (U_TH == 256 || U_TH == 512), "gr_up_q8_dp4a_q32 geometry");
    constexpr int U_COLS = 32;
    __shared__ __align__(16) int32_t loq[T][80];
    __shared__ float lod[T][10];
    __shared__ float smix_raw[U_TH == 512 ? T * HC * 32 : T * 32];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int j = lane & 7, row_g = lane >> 3;
    const int d0 = (int) blockIdx.x * U_COLS;

    const int32_t* lqs32 = reinterpret_cast<const int32_t*>(lo_qs);
    for (int idx = t; idx < T * 80; idx += U_TH) {
        const int k = idx / 80, col = idx - k * 80;
        loq[k][col] = lqs32[idx];
    }
    for (int idx = t; idx < T * 10; idx += U_TH) {
        const int k = idx / 10, b = idx - k * 10;
        lod[k][b] = lo_d[idx];
    }
    __syncthreads();

    const int8_t* up_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_up);
    const uint16_t* up_ds = reinterpret_cast<const uint16_t*>(up_qs + (size_t) D * LR);

    if constexpr (U_TH == 256) {
        float (*smix)[32] = reinterpret_cast<float (*)[32]>(smix_raw);
        const int col = warp * 4 + row_g;
        float mix_sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const int i = c * N + d0 + col;
            const int8_t* qs_row = up_qs + (size_t) i * LR;
            const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(qs_row) + j);
            const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(qs_row + 128) + j);
            const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(qs_row + 256) + j);
            const uint32_t* ds32 = reinterpret_cast<const uint32_t*>(up_ds + (size_t) i * (LR / 32));
            const uint32_t s_raw = (j < 5) ? __ldg(ds32 + j) : 0u;
            const uint32_t p0 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + (j >> 2));
            const uint32_t p1 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 2 + (j >> 2));
            const uint32_t p2 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 4);
            const float d0w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p0 >> 16) : (p0 & 0xffffu))));
            const float d1w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p1 >> 16) : (p1 & 0xffffu))));
            const float d2w = __half2float(__ushort_as_half((unsigned short) ((j & 4) ? (p2 >> 16) : (p2 & 0xffffu))));

            float acc[T];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const int4 lv0 = *reinterpret_cast<const int4*>(&loq[k][4 * j]);
                const int4 lv1 = *reinterpret_cast<const int4*>(&loq[k][32 + 4 * j]);
                const int2 lv2 = *reinterpret_cast<const int2*>(&loq[k][64 + 2 * j]);
                int s0 = gr_dp4a((int) w0.x, lv0.x, 0);
                s0 = gr_dp4a((int) w0.y, lv0.y, s0);
                s0 = gr_dp4a((int) w0.z, lv0.z, s0);
                s0 = gr_dp4a((int) w0.w, lv0.w, s0);
                int s1 = gr_dp4a((int) w1.x, lv1.x, 0);
                s1 = gr_dp4a((int) w1.y, lv1.y, s1);
                s1 = gr_dp4a((int) w1.z, lv1.z, s1);
                s1 = gr_dp4a((int) w1.w, lv1.w, s1);
                int s2 = gr_dp4a((int) w2.x, lv2.x, 0);
                s2 = gr_dp4a((int) w2.y, lv2.y, s2);
                const float f0 = (d0w * lod[k][j >> 1]) * (float) s0;
                const float f1 = (d1w * lod[k][4 + (j >> 1)]) * (float) s1;
                const float f2 = (d2w * lod[k][8 + (j >> 2)]) * (float) s2;
                acc[k] = f0 + f1 + f2;
            }
            float mine = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float s = xor8(acc[k]);
                if (j == k) mine = s;
            }
            if (j < T) {
                const FusedGrArgs& a = m.a[j];
                float x0 = __ldg(a.R + i);
                if (a.apply) {
                    x0 = fmaf(__ldg(a.bo_prev + d0 + col), 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC), x0);
                    a.R_out[i] = x0;
                }
                const float x = x0 * __ldg(a.w_norm + i) * a.rs[c];
                mix_sum += x * sigmoidf_(mine);
            }
        }
        if (j < T) {
            const float mv = mix_sum / (float) HC;
            m.a[j].mixed[d0 + col] = mv;
            if (m.a[0].q8_mixed != nullptr) smix[j][col] = mv;
        }
        if (m.a[0].q8_mixed != nullptr) {
            __syncthreads();
            if (warp < T) {
                const float xi = smix[warp][lane];
                float amax = fabsf(xi), sum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(xi, d, amax);
                GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + (d0 / 32);
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, sum);
            }
        }
    } else {
        float (*g_out)[HC][32] = reinterpret_cast<float (*)[HC][32]>(smix_raw);
        const int c_off = warp >> 3;
        const int col = (warp & 7) * 4 + row_g;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int c = pass * 2 + c_off;
            const int i = c * N + d0 + col;
            const int8_t* qs_row = up_qs + (size_t) i * LR;
            const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(qs_row) + j);
            const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(qs_row + 128) + j);
            const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(qs_row + 256) + j);
            const uint32_t* ds32 = reinterpret_cast<const uint32_t*>(up_ds + (size_t) i * (LR / 32));
            const uint32_t s_raw = (j < 5) ? __ldg(ds32 + j) : 0u;
            const uint32_t p0 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + (j >> 2));
            const uint32_t p1 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 2 + (j >> 2));
            const uint32_t p2 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 4);
            const float d0w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p0 >> 16) : (p0 & 0xffffu))));
            const float d1w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p1 >> 16) : (p1 & 0xffffu))));
            const float d2w = __half2float(__ushort_as_half((unsigned short) ((j & 4) ? (p2 >> 16) : (p2 & 0xffffu))));

            float acc[T];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const int4 lv0 = *reinterpret_cast<const int4*>(&loq[k][4 * j]);
                const int4 lv1 = *reinterpret_cast<const int4*>(&loq[k][32 + 4 * j]);
                const int2 lv2 = *reinterpret_cast<const int2*>(&loq[k][64 + 2 * j]);
                int s0 = gr_dp4a((int) w0.x, lv0.x, 0);
                s0 = gr_dp4a((int) w0.y, lv0.y, s0);
                s0 = gr_dp4a((int) w0.z, lv0.z, s0);
                s0 = gr_dp4a((int) w0.w, lv0.w, s0);
                int s1 = gr_dp4a((int) w1.x, lv1.x, 0);
                s1 = gr_dp4a((int) w1.y, lv1.y, s1);
                s1 = gr_dp4a((int) w1.z, lv1.z, s1);
                s1 = gr_dp4a((int) w1.w, lv1.w, s1);
                int s2 = gr_dp4a((int) w2.x, lv2.x, 0);
                s2 = gr_dp4a((int) w2.y, lv2.y, s2);
                const float f0 = (d0w * lod[k][j >> 1]) * (float) s0;
                const float f1 = (d1w * lod[k][4 + (j >> 1)]) * (float) s1;
                const float f2 = (d2w * lod[k][8 + (j >> 2)]) * (float) s2;
                acc[k] = f0 + f1 + f2;
            }
            float mine = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float s = xor8(acc[k]);
                if (j == k) mine = s;
            }
            if (j < T) {
                const FusedGrArgs& a = m.a[j];
                float x0 = __ldg(a.R + i);
                if (a.apply) {
                    x0 = fmaf(__ldg(a.bo_prev + d0 + col), 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC), x0);
                    a.R_out[i] = x0;
                }
                const float x = x0 * __ldg(a.w_norm + i) * a.rs[c];
                g_out[j][c][col] = x * sigmoidf_(mine);
            }
        }
        __syncthreads();
        if (warp < T) {
            float sum = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) sum += g_out[warp][cc][lane];
            const float mv = sum / (float) HC;
            m.a[warp].mixed[d0 + lane] = mv;
            if (m.a[0].q8_mixed != nullptr) {
                float amax = fabsf(mv), s = mv;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(mv, d, amax);
                GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + (d0 / 32);
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, s);
            }
        }
    }
}

template <int T>
__global__ void __launch_bounds__(256) gr_up_q8_dp4a_q16_kernel(GrMulti m, const int8_t* __restrict__ lo_qs,
                                                                const float* __restrict__ lo_d) {
    constexpr int U_COLS = 16;
    __shared__ __align__(16) int32_t loq[T][80];
    __shared__ float lod[T][10];
    __shared__ float g_out[T][HC][U_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int j = lane & 7, row_g = lane >> 3;
    const int d0 = blockIdx.x * U_COLS;

    const int8_t* up_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_up);
    const uint16_t* up_ds = reinterpret_cast<const uint16_t*>(up_qs + (size_t) D * LR);

    const int32_t* lqs32 = reinterpret_cast<const int32_t*>(lo_qs);
    for (int idx = t; idx < T * 80; idx += 256) {
        const int k = idx / 80, col = idx - k * 80;
        loq[k][col] = lqs32[idx];
    }
    if (t < T * 10) {
        const int k = t / 10, b = t - k * 10;
        lod[k][b] = lo_d[t];
    }
    __syncthreads();

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = (warp + p * 8) * 4 + row_g;
        const int c = r / U_COLS, dd = r - c * U_COLS, i = c * N + d0 + dd;
        const int8_t* qs_row = up_qs + (size_t) i * LR;
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(qs_row) + j);
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(qs_row + 128) + j);
        const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(qs_row + 256) + j);
        const uint32_t* ds32 = reinterpret_cast<const uint32_t*>(up_ds + (size_t) i * (LR / 32));
        const uint32_t s_raw = (j < 5) ? __ldg(ds32 + j) : 0u;
        const uint32_t p0 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + (j >> 2));
        const uint32_t p1 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 2 + (j >> 2));
        const uint32_t p2 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 4);
        const float d0w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p0 >> 16) : (p0 & 0xffffu))));
        const float d1w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p1 >> 16) : (p1 & 0xffffu))));
        const float d2w = __half2float(__ushort_as_half((unsigned short) ((j & 4) ? (p2 >> 16) : (p2 & 0xffffu))));

        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const int4 lv0 = *reinterpret_cast<const int4*>(&loq[k][4 * j]);
            const int4 lv1 = *reinterpret_cast<const int4*>(&loq[k][32 + 4 * j]);
            const int2 lv2 = *reinterpret_cast<const int2*>(&loq[k][64 + 2 * j]);
            int s0 = gr_dp4a((int) w0.x, lv0.x, 0);
            s0 = gr_dp4a((int) w0.y, lv0.y, s0);
            s0 = gr_dp4a((int) w0.z, lv0.z, s0);
            s0 = gr_dp4a((int) w0.w, lv0.w, s0);
            int s1 = gr_dp4a((int) w1.x, lv1.x, 0);
            s1 = gr_dp4a((int) w1.y, lv1.y, s1);
            s1 = gr_dp4a((int) w1.z, lv1.z, s1);
            s1 = gr_dp4a((int) w1.w, lv1.w, s1);
            int s2 = gr_dp4a((int) w2.x, lv2.x, 0);
            s2 = gr_dp4a((int) w2.y, lv2.y, s2);
            const float f0 = (d0w * lod[k][j >> 1]) * (float) s0;
            const float f1 = (d1w * lod[k][4 + (j >> 1)]) * (float) s1;
            const float f2 = (d2w * lod[k][8 + (j >> 2)]) * (float) s2;
            acc[k] = f0 + f1 + f2;
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float s = xor8(acc[k]);
            if (j == k) mine = s;
        }
        if (j < T) {
            const FusedGrArgs& a = m.a[j];
            float x0 = __ldg(a.R + i);
            if (a.apply) {
                x0 = fmaf(__ldg(a.bo_prev + d0 + dd), 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC), x0);
                a.R_out[i] = x0;
            }
            const float x = x0 * __ldg(a.w_norm + i) * a.rs[c];
            g_out[j][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int idx = t; idx < T * U_COLS; idx += 256) {
        const int k = idx / U_COLS, col = idx - k * U_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) sum += g_out[k][cc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) {
        __shared__ int last;
        __threadfence();
        __syncthreads();
        if (t == 0) {
            unsigned* cnt = m.a[0].q8_cnt + d0 / 32;
            last = atomicAdd(cnt, 1u) == 1u;
            if (last) atomicExch(cnt, 0u);
        }
        __syncthreads();
        if (!last) return;
        for (int w = warp; w < T; w += 8) {
            const int c0 = (d0 / 32) * 32;
            const float xi = gr_ldcg_f32(m.a[w].mixed + c0 + lane);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[w].q8_mixed) + c0 / 32;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

template <int T>
__global__ void __launch_bounds__(128) gr_up_q8_dp4a128_kernel(GrMulti m, const int8_t* __restrict__ lo_qs,
                                                               const float* __restrict__ lo_d) {
    constexpr int U_COLS = 8;
    __shared__ __align__(16) int32_t loq[T][80];
    __shared__ float lod[T][10];
    __shared__ float g_out[T][HC][U_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int j = lane & 7, row_g = lane >> 3;
    const int d0 = blockIdx.x * U_COLS;

    const int8_t* up_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_up);
    const uint16_t* up_ds = reinterpret_cast<const uint16_t*>(up_qs + (size_t) D * LR);

    const int32_t* lqs32 = reinterpret_cast<const int32_t*>(lo_qs);
    for (int idx = t; idx < T * 80; idx += 128) {
        const int k = idx / 80, col = idx - k * 80;
        loq[k][col] = lqs32[idx];
    }
    if (t < T * 10) {
        const int k = t / 10, b = t - k * 10;
        lod[k][b] = lo_d[t];
    }
    __syncthreads();

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = (warp + p * 4) * 4 + row_g;
        const int c = r / U_COLS, dd = r - c * U_COLS, i = c * N + d0 + dd;
        const int8_t* qs_row = up_qs + (size_t) i * LR;
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(qs_row) + j);
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(qs_row + 128) + j);
        const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(qs_row + 256) + j);
        const uint32_t* ds32 = reinterpret_cast<const uint32_t*>(up_ds + (size_t) i * (LR / 32));
        const uint32_t s_raw = (j < 5) ? __ldg(ds32 + j) : 0u;
        const uint32_t p0 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + (j >> 2));
        const uint32_t p1 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 2 + (j >> 2));
        const uint32_t p2 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 4);
        const float d0w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p0 >> 16) : (p0 & 0xffffu))));
        const float d1w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p1 >> 16) : (p1 & 0xffffu))));
        const float d2w = __half2float(__ushort_as_half((unsigned short) ((j & 4) ? (p2 >> 16) : (p2 & 0xffffu))));

        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const int4 lv0 = *reinterpret_cast<const int4*>(&loq[k][4 * j]);
            const int4 lv1 = *reinterpret_cast<const int4*>(&loq[k][32 + 4 * j]);
            const int2 lv2 = *reinterpret_cast<const int2*>(&loq[k][64 + 2 * j]);
            int s0 = gr_dp4a((int) w0.x, lv0.x, 0);
            s0 = gr_dp4a((int) w0.y, lv0.y, s0);
            s0 = gr_dp4a((int) w0.z, lv0.z, s0);
            s0 = gr_dp4a((int) w0.w, lv0.w, s0);
            int s1 = gr_dp4a((int) w1.x, lv1.x, 0);
            s1 = gr_dp4a((int) w1.y, lv1.y, s1);
            s1 = gr_dp4a((int) w1.z, lv1.z, s1);
            s1 = gr_dp4a((int) w1.w, lv1.w, s1);
            int s2 = gr_dp4a((int) w2.x, lv2.x, 0);
            s2 = gr_dp4a((int) w2.y, lv2.y, s2);
            const float f0 = (d0w * lod[k][j >> 1]) * (float) s0;
            const float f1 = (d1w * lod[k][4 + (j >> 1)]) * (float) s1;
            const float f2 = (d2w * lod[k][8 + (j >> 2)]) * (float) s2;
            acc[k] = f0 + f1 + f2;
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float s = xor8(acc[k]);
            if (j == k) mine = s;
        }
        if (j < T) {
            const FusedGrArgs& a = m.a[j];
            float x0 = __ldg(a.R + i);
            if (a.apply) {
                x0 = fmaf(__ldg(a.bo_prev + d0 + dd), 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC), x0);
                a.R_out[i] = x0;
            }
            const float x = x0 * __ldg(a.w_norm + i) * a.rs[c];
            g_out[j][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int idx = t; idx < T * U_COLS; idx += 128) {
        const int k = idx / U_COLS, col = idx - k * U_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) sum += g_out[k][cc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) {
        __shared__ int last;
        __threadfence();
        __syncthreads();
        if (t == 0) {
            unsigned* cnt = m.a[0].q8_cnt + d0 / 32;
            last = atomicAdd(cnt, 1u) == 3u;
            if (last) atomicExch(cnt, 0u);
        }
        __syncthreads();
        if (!last) return;
        for (int w = warp; w < T; w += 4) {
            const int c0 = (d0 / 32) * 32;
            const float xi = gr_ldcg_f32(m.a[w].mixed + c0 + lane);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[w].q8_mixed) + c0 / 32;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}


template <int T, int U_TH>
__global__ void __launch_bounds__(U_TH) gr_mid_up_q8_dp4a_kernel(GrMulti m, const float* __restrict__ part,
                                                                 const float* __restrict__ ssg) {
    constexpr int U_COLS = 8;
    constexpr int WARPS = U_TH >> 5;
    __shared__ float rsS[T][HC];
    __shared__ __align__(16) int32_t loq[T][80];
    __shared__ float lod[T][10];
    __shared__ float g_out[T][HC][U_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int j = lane & 7, row_g = lane >> 3;
    const int d0 = blockIdx.x * U_COLS;

    const int8_t* up_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_up);
    const uint16_t* up_ds = reinterpret_cast<const uint16_t*>(up_qs + (size_t) D * LR);

    // Preload weights before mid reduction so DRAM latency overlaps mid work (U_TH=256 only; U_TH=128 loads inside p loop)
    uint4 w0_256, w1_256;
    uint2 w2_256;
    float d0_256 = 0.0f, d1_256 = 0.0f, d2_256 = 0.0f;
    int c_256 = 0, dd_256 = 0, i_256 = 0;
    if constexpr (U_TH == 256) {
        const int r = warp * 4 + row_g;
        c_256 = r / U_COLS;
        dd_256 = r - c_256 * U_COLS;
        i_256 = c_256 * N + d0 + dd_256;
        const int8_t* qs_row = up_qs + (size_t) i_256 * LR;
        w0_256 = __ldg(reinterpret_cast<const uint4*>(qs_row) + j);
        w1_256 = __ldg(reinterpret_cast<const uint4*>(qs_row + 128) + j);
        w2_256 = __ldg(reinterpret_cast<const uint2*>(qs_row + 256) + j);
        const uint32_t* ds32 = reinterpret_cast<const uint32_t*>(up_ds + (size_t) i_256 * (LR / 32));
        const uint32_t s_raw = (j < 5) ? __ldg(ds32 + j) : 0u;
        const uint32_t p0 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + (j >> 2));
        const uint32_t p1 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 2 + (j >> 2));
        const uint32_t p2 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 4);
        d0_256 = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p0 >> 16) : (p0 & 0xffffu))));
        d1_256 = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p1 >> 16) : (p1 & 0xffffu))));
        d2_256 = __half2float(__ushort_as_half((unsigned short) ((j & 4) ? (p2 >> 16) : (p2 & 0xffffu))));
    }

    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < PCPS; ++q) ss += ssg[k * PNKC + c * PCPS + q];
        const float rs = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = rs;
        if (blockIdx.x == 0) m.a[k].rs[c] = rs;
    }
    __syncthreads();

    if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
        const int k = t / HC, rr = t - k * HC;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float psum = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS; ++q) psum += part[((size_t) k * PNKC + c * PCPS + q) * PR + (LR + rr)];
            sum = fmaf(rsS[k][c], psum, sum);
        }
        m.a[k].inject_out[rr] = sum;
    }

    for (int blk = warp; blk < T * 10; blk += WARPS) {
        const int k = blk / 10, b10 = blk - k * 10, r32 = b10 * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float psum = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS; ++q) psum += part[((size_t) k * PNKC + c * PCPS + q) * PR + r32];
            sum = fmaf(rsS[k][c], psum, sum);
        }
        const float x = sum / (float) HC;
        const float lv = x / (1.0f + __expf(-x));
        if (blockIdx.x == 0) m.a[k].lo[r32] = lv;
        float amax = fabsf(lv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(lv * inv);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        const unsigned u0 = (unsigned) (uint8_t) (int8_t) q;
        const unsigned u1 = __shfl_down_sync(0xffffffffu, u0, 1);
        const unsigned u2 = __shfl_down_sync(0xffffffffu, u0, 2);
        const unsigned u3 = __shfl_down_sync(0xffffffffu, u0, 3);
        if ((lane & 3) == 0) loq[k][b10 * 8 + (lane >> 2)] = (int32_t) (u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
        if (lane == 0) lod[k][b10] = d;
    }
    __syncthreads();

    if constexpr (U_TH == 256) {
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const int4 lv0 = *reinterpret_cast<const int4*>(&loq[k][4 * j]);
            const int4 lv1 = *reinterpret_cast<const int4*>(&loq[k][32 + 4 * j]);
            const int2 lv2 = *reinterpret_cast<const int2*>(&loq[k][64 + 2 * j]);
            int s0 = gr_dp4a((int) w0_256.x, lv0.x, 0);
            s0 = gr_dp4a((int) w0_256.y, lv0.y, s0);
            s0 = gr_dp4a((int) w0_256.z, lv0.z, s0);
            s0 = gr_dp4a((int) w0_256.w, lv0.w, s0);
            int s1 = gr_dp4a((int) w1_256.x, lv1.x, 0);
            s1 = gr_dp4a((int) w1_256.y, lv1.y, s1);
            s1 = gr_dp4a((int) w1_256.z, lv1.z, s1);
            s1 = gr_dp4a((int) w1_256.w, lv1.w, s1);
            int s2 = gr_dp4a((int) w2_256.x, lv2.x, 0);
            s2 = gr_dp4a((int) w2_256.y, lv2.y, s2);
            const float f0 = (d0_256 * lod[k][j >> 1]) * (float) s0;
            const float f1 = (d1_256 * lod[k][4 + (j >> 1)]) * (float) s1;
            const float f2 = (d2_256 * lod[k][8 + (j >> 2)]) * (float) s2;
            acc[k] = f0 + f1 + f2;
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float s = xor8(acc[k]);
            if (j == k) mine = s;
        }
        if (j < T) {
            const FusedGrArgs& a = m.a[j];
            float x0 = __ldg(a.R + i_256);
            if (a.apply) {
                x0 = fmaf(__ldg(a.bo_prev + d0 + dd_256), 2.0f * sigmoidf_(__ldg(a.inj_prev + c_256) / (float) HC), x0);
                a.R_out[i_256] = x0;
            }
            const float x = x0 * __ldg(a.w_norm + i_256) * rsS[j][c_256];
            g_out[j][c_256][dd_256] = x * sigmoidf_(mine);
        }
    } else {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = (warp + p * 4) * 4 + row_g;
            const int c = r / U_COLS, dd = r - c * U_COLS, i = c * N + d0 + dd;
            const int8_t* qs_row = up_qs + (size_t) i * LR;
            const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(qs_row) + j);
            const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(qs_row + 128) + j);
            const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(qs_row + 256) + j);
            const uint32_t* ds32 = reinterpret_cast<const uint32_t*>(up_ds + (size_t) i * (LR / 32));
            const uint32_t s_raw = (j < 5) ? __ldg(ds32 + j) : 0u;
            const uint32_t p0 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + (j >> 2));
            const uint32_t p1 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 2 + (j >> 2));
            const uint32_t p2 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 4);
            const float d0w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p0 >> 16) : (p0 & 0xffffu))));
            const float d1w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p1 >> 16) : (p1 & 0xffffu))));
            const float d2w = __half2float(__ushort_as_half((unsigned short) ((j & 4) ? (p2 >> 16) : (p2 & 0xffffu))));
            float acc[T];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const int4 lv0 = *reinterpret_cast<const int4*>(&loq[k][4 * j]);
                const int4 lv1 = *reinterpret_cast<const int4*>(&loq[k][32 + 4 * j]);
                const int2 lv2 = *reinterpret_cast<const int2*>(&loq[k][64 + 2 * j]);
                int s0 = gr_dp4a((int) w0.x, lv0.x, 0);
                s0 = gr_dp4a((int) w0.y, lv0.y, s0);
                s0 = gr_dp4a((int) w0.z, lv0.z, s0);
                s0 = gr_dp4a((int) w0.w, lv0.w, s0);
                int s1 = gr_dp4a((int) w1.x, lv1.x, 0);
                s1 = gr_dp4a((int) w1.y, lv1.y, s1);
                s1 = gr_dp4a((int) w1.z, lv1.z, s1);
                s1 = gr_dp4a((int) w1.w, lv1.w, s1);
                int s2 = gr_dp4a((int) w2.x, lv2.x, 0);
                s2 = gr_dp4a((int) w2.y, lv2.y, s2);
                const float f0 = (d0w * lod[k][j >> 1]) * (float) s0;
                const float f1 = (d1w * lod[k][4 + (j >> 1)]) * (float) s1;
                const float f2 = (d2w * lod[k][8 + (j >> 2)]) * (float) s2;
                acc[k] = f0 + f1 + f2;
            }
            float mine = 0.0f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float s = xor8(acc[k]);
                if (j == k) mine = s;
            }
            if (j < T) {
                const FusedGrArgs& a = m.a[j];
                float x0 = __ldg(a.R + i);
                if (a.apply) {
                    x0 = fmaf(__ldg(a.bo_prev + d0 + dd), 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC), x0);
                    a.R_out[i] = x0;
                }
                const float x = x0 * __ldg(a.w_norm + i) * rsS[j][c];
                g_out[j][c][dd] = x * sigmoidf_(mine);
            }
        }
    }
    __syncthreads();
    for (int idx = t; idx < T * U_COLS; idx += U_TH) {
        const int k = idx / U_COLS, col = idx - k * U_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) sum += g_out[k][cc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) {
        __shared__ int last;
        __threadfence();
        __syncthreads();
        if (t == 0) {
            unsigned* cnt = m.a[0].q8_cnt + d0 / 32;
            last = atomicAdd(cnt, 1u) == 3u;
            if (last) atomicExch(cnt, 0u);
        }
        __syncthreads();
        if (!last) return;
        for (int w = warp; w < T; w += WARPS) {
            const int c0 = (d0 / 32) * 32;
            const float xi = gr_ldcg_f32(m.a[w].mixed + c0 + lane);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[w].q8_mixed) + c0 / 32;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

template <int T>
__global__ void __launch_bounds__(256) gr_mid_up_q8_dp4a_q16_kernel(GrMulti m, const float* __restrict__ part,
                                                                     const float* __restrict__ ssg) {
    constexpr int U_COLS = 16;
    __shared__ float rsS[T][HC];
    __shared__ __align__(16) int32_t loq[T][80];
    __shared__ float lod[T][10];
    __shared__ float g_out[T][HC][U_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int j = lane & 7, row_g = lane >> 3;
    const int d0 = blockIdx.x * U_COLS;

    const int8_t* up_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_up);
    const uint16_t* up_ds = reinterpret_cast<const uint16_t*>(up_qs + (size_t) D * LR);

    // Preload pass p=0 weights while mid work hits L2-cached part/ssg
    uint4 w0_p0, w1_p0;
    uint2 w2_p0;
    float d0_p0, d1_p0, d2_p0;
    int c_p0, dd_p0, i_p0;
    {
        const int r = warp * 4 + row_g;
        c_p0 = r / U_COLS;
        dd_p0 = r - c_p0 * U_COLS;
        i_p0 = c_p0 * N + d0 + dd_p0;
        const int8_t* qs_row = up_qs + (size_t) i_p0 * LR;
        w0_p0 = __ldg(reinterpret_cast<const uint4*>(qs_row) + j);
        w1_p0 = __ldg(reinterpret_cast<const uint4*>(qs_row + 128) + j);
        w2_p0 = __ldg(reinterpret_cast<const uint2*>(qs_row + 256) + j);
        const uint32_t* ds32 = reinterpret_cast<const uint32_t*>(up_ds + (size_t) i_p0 * (LR / 32));
        const uint32_t s_raw = (j < 5) ? __ldg(ds32 + j) : 0u;
        const uint32_t p0 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + (j >> 2));
        const uint32_t p1 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 2 + (j >> 2));
        const uint32_t p2 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 4);
        d0_p0 = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p0 >> 16) : (p0 & 0xffffu))));
        d1_p0 = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p1 >> 16) : (p1 & 0xffffu))));
        d2_p0 = __half2float(__ushort_as_half((unsigned short) ((j & 4) ? (p2 >> 16) : (p2 & 0xffffu))));
    }

    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < PCPS; ++q) ss += ssg[k * PNKC + c * PCPS + q];
        const float rs = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = rs;
        if (blockIdx.x == 0) m.a[k].rs[c] = rs;
    }
    __syncthreads();

    if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
        const int k = t / HC, rr = t - k * HC;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float psum = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS; ++q) psum += part[((size_t) k * PNKC + c * PCPS + q) * PR + (LR + rr)];
            sum = fmaf(rsS[k][c], psum, sum);
        }
        m.a[k].inject_out[rr] = sum;
    }

    for (int blk = warp; blk < T * 10; blk += WARPS) {
        const int k = blk / 10, b10 = blk - k * 10, r32 = b10 * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float psum = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS; ++q) psum += part[((size_t) k * PNKC + c * PCPS + q) * PR + r32];
            sum = fmaf(rsS[k][c], psum, sum);
        }
        const float x = sum / (float) HC;
        const float lv = x / (1.0f + __expf(-x));
        if (blockIdx.x == 0) m.a[k].lo[r32] = lv;
        float amax = fabsf(lv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(lv * inv);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        const unsigned u0 = (unsigned) (uint8_t) (int8_t) q;
        const unsigned u1 = __shfl_down_sync(0xffffffffu, u0, 1);
        const unsigned u2 = __shfl_down_sync(0xffffffffu, u0, 2);
        const unsigned u3 = __shfl_down_sync(0xffffffffu, u0, 3);
        if ((lane & 3) == 0) loq[k][b10 * 8 + (lane >> 2)] = (int32_t) (u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
        if (lane == 0) lod[k][b10] = d;
    }
    __syncthreads();

    auto finish_pass = [&](uint4 w0, uint4 w1, uint2 w2, float d0w, float d1w, float d2w, int c, int dd, int i) {
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const int4 lv0 = *reinterpret_cast<const int4*>(&loq[k][4 * j]);
            const int4 lv1 = *reinterpret_cast<const int4*>(&loq[k][32 + 4 * j]);
            const int2 lv2 = *reinterpret_cast<const int2*>(&loq[k][64 + 2 * j]);
            int s0 = gr_dp4a((int) w0.x, lv0.x, 0);
            s0 = gr_dp4a((int) w0.y, lv0.y, s0);
            s0 = gr_dp4a((int) w0.z, lv0.z, s0);
            s0 = gr_dp4a((int) w0.w, lv0.w, s0);
            int s1 = gr_dp4a((int) w1.x, lv1.x, 0);
            s1 = gr_dp4a((int) w1.y, lv1.y, s1);
            s1 = gr_dp4a((int) w1.z, lv1.z, s1);
            s1 = gr_dp4a((int) w1.w, lv1.w, s1);
            int s2 = gr_dp4a((int) w2.x, lv2.x, 0);
            s2 = gr_dp4a((int) w2.y, lv2.y, s2);
            const float f0 = (d0w * lod[k][j >> 1]) * (float) s0;
            const float f1 = (d1w * lod[k][4 + (j >> 1)]) * (float) s1;
            const float f2 = (d2w * lod[k][8 + (j >> 2)]) * (float) s2;
            acc[k] = f0 + f1 + f2;
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float s = xor8(acc[k]);
            if (j == k) mine = s;
        }
        if (j < T) {
            const FusedGrArgs& a = m.a[j];
            float x0 = __ldg(a.R + i);
            if (a.apply) {
                x0 = fmaf(__ldg(a.bo_prev + d0 + dd), 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC), x0);
                a.R_out[i] = x0;
            }
            const float x = x0 * __ldg(a.w_norm + i) * rsS[j][c];
            g_out[j][c][dd] = x * sigmoidf_(mine);
        }
    };

    finish_pass(w0_p0, w1_p0, w2_p0, d0_p0, d1_p0, d2_p0, c_p0, dd_p0, i_p0);
    {
        const int r = (warp + 8) * 4 + row_g;
        const int c = r / U_COLS, dd = r - c * U_COLS, i = c * N + d0 + dd;
        const int8_t* qs_row = up_qs + (size_t) i * LR;
        const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(qs_row) + j);
        const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(qs_row + 128) + j);
        const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(qs_row + 256) + j);
        const uint32_t* ds32 = reinterpret_cast<const uint32_t*>(up_ds + (size_t) i * (LR / 32));
        const uint32_t s_raw = (j < 5) ? __ldg(ds32 + j) : 0u;
        const uint32_t p0 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + (j >> 2));
        const uint32_t p1 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 2 + (j >> 2));
        const uint32_t p2 = __shfl_sync(0xffffffffu, s_raw, row_g * 8 + 4);
        const float d0w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p0 >> 16) : (p0 & 0xffffu))));
        const float d1w = __half2float(__ushort_as_half((unsigned short) ((j & 2) ? (p1 >> 16) : (p1 & 0xffffu))));
        const float d2w = __half2float(__ushort_as_half((unsigned short) ((j & 4) ? (p2 >> 16) : (p2 & 0xffffu))));
        finish_pass(w0, w1, w2, d0w, d1w, d2w, c, dd, i);
    }

    __syncthreads();
    for (int idx = t; idx < T * U_COLS; idx += 256) {
        const int k = idx / U_COLS, col = idx - k * U_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) sum += g_out[k][cc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) {
        __shared__ int last;
        __threadfence();
        __syncthreads();
        if (t == 0) {
            unsigned* cnt = m.a[0].q8_cnt + d0 / 32;
            last = atomicAdd(cnt, 1u) == 1u;
            if (last) atomicExch(cnt, 0u);
        }
        __syncthreads();
        if (!last) return;
        for (int w = warp; w < T; w += 8) {
            const int c0 = (d0 / 32) * 32;
            const float xi = gr_ldcg_f32(m.a[w].mixed + c0 + lane);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[w].q8_mixed) + c0 / 32;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}


// ================================ Fast OPT=1 (2K PKC=640, TPR=4 zero-smem mixed) ================================
constexpr int PKC640 = 640;
constexpr int PNKC640 = D / PKC640;   // 16
constexpr int PCPS640 = N / PKC640;   // 4

template <int T>
__global__ void __launch_bounds__(160) gr_down_q8_640_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    static_assert(HC == 4 && N == 2560 && LR == 320, "gr_down_q8_640 geometry");
    static_assert((size_t) PNKC640 * (PR + 1) <= (size_t) D, "part+ssg640 fits in xn_scratch");
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int row_g = lane >> 2, l4 = lane & 3;
    const int row_blk = (int) blockIdx.x;
    const int kc = (int) blockIdx.y;
    const int c = kc >> 2, kc_sub = kc & 3;
    const int d_off = kc_sub * PKC640;
    const int col_base = c * N + d_off;
    const int r = row_blk * 40 + warp * 8 + row_g;   // 8 blocks * 40 = 320

    __shared__ __align__(16) int32_t xq[T][20][8];
    __shared__ __align__(16) float xs_inj[T][640];
    __shared__ float xd[T][20];
    __shared__ float warp_ss[T][5];

    const uint16_t* w_inj_bf = m.a[0].w_inject;
    const void* w_inj_q8 = m.a[0].q8_inject;
    const bool need_inj = (row_blk == 0) && (w_inj_bf != nullptr || w_inj_q8 != nullptr);
    float inj_vals[T];
    float4 xn_reg[T];

#pragma unroll
    for (int k = 0; k < T; ++k) {
        const FusedGrArgs& a = m.a[k];
        float4 r4 = __ldg(reinterpret_cast<const float4*>(a.R + col_base + 4 * tid));
        if (a.apply) {
            const float4 b4 = __ldg(reinterpret_cast<const float4*>(a.bo_prev + d_off + 4 * tid));
            const float gw = 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC);
            r4.x = fmaf(b4.x, gw, r4.x);
            r4.y = fmaf(b4.y, gw, r4.y);
            r4.z = fmaf(b4.z, gw, r4.z);
            r4.w = fmaf(b4.w, gw, r4.w);
        }
        const float sq = r4.x * r4.x + r4.y * r4.y + r4.z * r4.z + r4.w * r4.w;
        const float w_ss = warp_sum(sq);
        if (lane == 0) warp_ss[k][warp] = w_ss;

        const float4 g4 = __ldg(reinterpret_cast<const float4*>(a.w_norm + col_base + 4 * tid));
        const float x0 = r4.x * g4.x, x1 = r4.y * g4.y, x2 = r4.z * g4.z, x3 = r4.w * g4.w;
        if (need_inj && w_inj_q8 == nullptr) xn_reg[k] = make_float4(x0, x1, x2, x3);

        float am = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2, 8));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1, 8));
        const float d = q8_1_finite(q81_div(am, 127.0f));
        const uint32_t q0 = (uint8_t) q8_1_quant(x0, d, am);
        const uint32_t q1 = (uint8_t) q8_1_quant(x1, d, am);
        const uint32_t q2 = (uint8_t) q8_1_quant(x2, d, am);
        const uint32_t q3 = (uint8_t) q8_1_quant(x3, d, am);
        xq[k][tid >> 3][tid & 7] = (int32_t) (q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
        if ((tid & 7) == 0) xd[k][tid >> 3] = d;
    }
    __syncthreads();

    if (row_blk == 0 && tid < T) {
        float ss = 0.0f;
#pragma unroll
        for (int w = 0; w < 5; ++w) ss += warp_ss[tid][w];
        ssg[tid * PNKC640 + kc] = ss;
    }

    const int8_t* down_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_down);
    const uint16_t* down_ds = reinterpret_cast<const uint16_t*>(down_qs + (size_t) LR * D);
    const int blk_off = c * (N / 32) + kc_sub * 20;
    const int8_t* w_qs_r = down_qs + (size_t) r * D + col_base;
    const uint16_t* w_ds_r = down_ds + (size_t) r * (D / 32) + blk_off;

    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int p = 0; p < 5; ++p) {
        const int bk = p * 4 + l4;
        const int4 w0 = __ldg(reinterpret_cast<const int4*>(w_qs_r + bk * 32));
        const int4 w1 = __ldg(reinterpret_cast<const int4*>(w_qs_r + bk * 32 + 16));
        const float dw = __half2float(__ushort_as_half(__ldg(w_ds_r + bk)));
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const int4 lv0 = *reinterpret_cast<const int4*>(&xq[k][bk][0]);
            const int4 lv1 = *reinterpret_cast<const int4*>(&xq[k][bk][4]);
            int s = gr_dp4a(w0.x, lv0.x, 0);
            s = gr_dp4a(w0.y, lv0.y, s);
            s = gr_dp4a(w0.z, lv0.z, s);
            s = gr_dp4a(w0.w, lv0.w, s);
            s = gr_dp4a(w1.x, lv1.x, s);
            s = gr_dp4a(w1.y, lv1.y, s);
            s = gr_dp4a(w1.z, lv1.z, s);
            s = gr_dp4a(w1.w, lv1.w, s);
            acc[k] += (dw * xd[k][bk]) * (float) s;
        }
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float v = acc[k];
        v += __shfl_xor_sync(0xffffffffu, v, 2, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 1, 4);
        if (l4 == 0) part[((size_t) k * PNKC640 + kc) * PR + r] = v;
    }

    if (need_inj) {
        if (w_inj_q8 != nullptr) {
            if (warp < HC) {
                const int8_t* iqs = reinterpret_cast<const int8_t*>(w_inj_q8);
                const uint16_t* ids = reinterpret_cast<const uint16_t*>(iqs + (size_t) HC * D);
                const int8_t* iq_r = iqs + (size_t) warp * D + col_base;
                const uint16_t* id_r = ids + (size_t) warp * (D / 32) + blk_off;
#pragma unroll
                for (int k = 0; k < T; ++k) inj_vals[k] = 0.0f;
                if (lane < 20) {
                    const int4 w0 = __ldg(reinterpret_cast<const int4*>(iq_r + lane * 32));
                    const int4 w1 = __ldg(reinterpret_cast<const int4*>(iq_r + lane * 32 + 16));
                    const float dw = __half2float(__ushort_as_half(__ldg(id_r + lane)));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const int4 lv0 = *reinterpret_cast<const int4*>(&xq[k][lane][0]);
                        const int4 lv1 = *reinterpret_cast<const int4*>(&xq[k][lane][4]);
                        int s = gr_dp4a(w0.x, lv0.x, 0);
                        s = gr_dp4a(w0.y, lv0.y, s);
                        s = gr_dp4a(w0.z, lv0.z, s);
                        s = gr_dp4a(w0.w, lv0.w, s);
                        s = gr_dp4a(w1.x, lv1.x, s);
                        s = gr_dp4a(w1.y, lv1.y, s);
                        s = gr_dp4a(w1.z, lv1.z, s);
                        s = gr_dp4a(w1.w, lv1.w, s);
                        inj_vals[k] = (dw * xd[k][lane]) * (float) s;
                    }
                }
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float sum = warp_sum(inj_vals[k]);
                    if (lane == 0) part[((size_t) k * PNKC640 + kc) * PR + (LR + warp)] = sum;
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < T; ++k) *reinterpret_cast<float4*>(&xs_inj[k][4 * tid]) = xn_reg[k];
            __syncthreads();
            if (warp < HC) {
                const uint2* wi2 = reinterpret_cast<const uint2*>(w_inj_bf + (size_t) warp * D + col_base);
                float iacc[T];
#pragma unroll
                for (int k = 0; k < T; ++k) iacc[k] = 0.0f;
                for (int idx = lane; idx < 160; idx += 32) {
                    const uint2 wv = __ldg(wi2 + idx);
                    const float4 wf = make_float4(
                        __uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                        __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const float4 xv = *reinterpret_cast<const float4*>(&xs_inj[k][4 * idx]);
                        iacc[k] = fmaf(wf.x, xv.x, iacc[k]);
                        iacc[k] = fmaf(wf.y, xv.y, iacc[k]);
                        iacc[k] = fmaf(wf.z, xv.z, iacc[k]);
                        iacc[k] = fmaf(wf.w, xv.w, iacc[k]);
                    }
                }
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float sum = warp_sum(iacc[k]);
                    if (lane == 0) part[((size_t) k * PNKC640 + kc) * PR + (LR + warp)] = sum;
                }
            }
        }
    }
}

template <int T>
__global__ void __launch_bounds__(256) gr_mid_up_q8_640_q16_kernel(
    GrMulti m, const float* __restrict__ part, const float* __restrict__ ssg) {
    static_assert(HC == 4 && LR == 320 && T == 1, "gr_mid_up_q8_640_q16 geometry");
    constexpr int U_COLS = 16;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int row_g = lane >> 2, l4 = lane & 3;
    // Stream-contiguous warp mapping: each warp reads 8 consecutive columns of ONE stream c
    const int c = warp >> 1;
    const int dd = (warp & 1) * 8 + row_g;
    const int d0 = (int) blockIdx.x * U_COLS;
    const int i = c * N + d0 + dd;

    __shared__ float rsS[HC];
    __shared__ __align__(16) int32_t loq[80];
    __shared__ float lod[10];
    __shared__ float g_sm[HC][U_COLS];

    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < PCPS640; ++q) ss += ssg[t * PCPS640 + q];
        const float rs = rsqrtf(ss / (float) N + m.a[0].eps);
        rsS[t] = rs;
        if (blockIdx.x == 0) m.a[0].rs[t] = rs;
    }
    __syncthreads();

    if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            float psum = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS640; ++q) psum += part[((size_t) cc * PCPS640 + q) * PR + (LR + t)];
            sum = fmaf(rsS[cc], psum, sum);
        }
        m.a[0].inject_out[t] = sum;
    }

    for (int b10 = warp; b10 < 10; b10 += 8) {
        const int r32 = b10 * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            float psum = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS640; ++q) psum += part[((size_t) cc * PCPS640 + q) * PR + r32];
            sum = fmaf(rsS[cc], psum, sum);
        }
        const float x = sum / (float) HC;
        const float lv = x / (1.0f + __expf(-x));
        if (blockIdx.x == 0) m.a[0].lo[r32] = lv;
        float amax = fabsf(lv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(lv * inv);
        q = q > 127 ? 127 : (q < -127 ? -127 : q);
        const unsigned u0 = (unsigned) (uint8_t) (int8_t) q;
        const unsigned u1 = __shfl_down_sync(0xffffffffu, u0, 1);
        const unsigned u2 = __shfl_down_sync(0xffffffffu, u0, 2);
        const unsigned u3 = __shfl_down_sync(0xffffffffu, u0, 3);
        if ((lane & 3) == 0) loq[b10 * 8 + (lane >> 2)] = (int32_t) (u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
        if (lane == 0) lod[b10] = d;
    }
    __syncthreads();

    const int8_t* up_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_up);
    const uint16_t* up_ds = reinterpret_cast<const uint16_t*>(up_qs + (size_t) D * LR);
    const int4* w4 = reinterpret_cast<const int4*>(up_qs + (size_t) i * LR);
    const uint32_t* ds32 = reinterpret_cast<const uint32_t*>(up_ds + (size_t) i * (LR / 32));

    float acc = 0.0f;
#pragma unroll
    for (int p = 0; p < 5; ++p) {
        const int hb = p * 4 + l4;
        const int4 wv = __ldg(w4 + hb);
        const uint32_t dpair = __ldg(ds32 + p);
        const float dw = __half2float(__ushort_as_half((unsigned short) ((l4 & 2) ? (dpair >> 16) : (dpair & 0xffffu))));
        const int4 lv = *reinterpret_cast<const int4*>(&loq[4 * hb]);
        int s = gr_dp4a(wv.x, lv.x, 0);
        s = gr_dp4a(wv.y, lv.y, s);
        s = gr_dp4a(wv.z, lv.z, s);
        s = gr_dp4a(wv.w, lv.w, s);
        acc += (dw * lod[hb >> 1]) * (float) s;
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 2, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1, 4);
    if (l4 == 0) {
        const FusedGrArgs& a = m.a[0];
        float x0 = __ldg(a.R + i);
        if (a.apply) {
            x0 = fmaf(__ldg(a.bo_prev + d0 + dd), 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC), x0);
            a.R_out[i] = x0;
        }
        const float x = x0 * __ldg(a.w_norm + i) * rsS[c];
        g_sm[c][dd] = x * sigmoidf_(acc);
    }
    __syncthreads();
    if (t < U_COLS) {
        m.a[0].mixed[d0 + t] = (g_sm[0][t] + g_sm[1][t] + g_sm[2][t] + g_sm[3][t]) * (1.0f / (float) HC);
    }
    if (m.a[0].q8_mixed != nullptr) {
        __shared__ int last;
        __threadfence();
        __syncthreads();
        if (t == 0) {
            unsigned* cnt = m.a[0].q8_cnt + d0 / 32;
            last = atomicAdd(cnt, 1u) == 1u;
            if (last) atomicExch(cnt, 0u);
        }
        __syncthreads();
        if (!last || warp != 0) return;
        const int c0 = (d0 / 32) * 32;
        const float xi = gr_ldcg_f32(m.a[0].mixed + c0 + lane);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[0].q8_mixed) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

template <int T>
__global__ void __launch_bounds__(32) gr_mid_q8_640_kernel(
    GrMulti m, const float* __restrict__ part, const float* __restrict__ ssg,
    int8_t* __restrict__ lo_qs, float* __restrict__ lo_d) {
    static_assert(HC == 4 && LR == 320, "gr_mid_q8_640 geometry");
    const int b10 = (int) blockIdx.x, k = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    const int r32 = b10 * 32 + lane;

    float rs_c[HC];
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) {
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < PCPS640; ++q) ss += __ldg(&ssg[k * PNKC640 + cc * PCPS640 + q]);
        rs_c[cc] = rsqrtf(ss / (float) N + m.a[k].eps);
    }
    if (b10 == 0 && lane < HC) m.a[k].rs[lane] = rs_c[lane];
    if (b10 == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && lane < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            float psum = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS640; ++q) psum += part[((size_t) k * PNKC640 + cc * PCPS640 + q) * PR + (LR + lane)];
            sum = fmaf(rs_c[cc], psum, sum);
        }
        m.a[k].inject_out[lane] = sum;
    }

    float sum = 0.0f;
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) {
        float psum = 0.0f;
#pragma unroll
        for (int q = 0; q < PCPS640; ++q) psum += part[((size_t) k * PNKC640 + cc * PCPS640 + q) * PR + r32];
        sum = fmaf(rs_c[cc], psum, sum);
    }
    const float x = sum / (float) HC;
    const float lv = x / (1.0f + __expf(-x));
    m.a[k].lo[r32] = lv;
    float amax = fabsf(lv);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax > 0.0f ? (amax / 127.0f) : 0.0f;
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(lv * inv);
    q = q > 127 ? 127 : (q < -127 ? -127 : q);
    lo_qs[k * LR + r32] = (int8_t) q;
    if (lane == 0) lo_d[k * 10 + b10] = d;
}

template <int T>
__global__ void __launch_bounds__(256) gr_up_q8_640_q16_kernel(
    GrMulti m, const int8_t* __restrict__ lo_qs, const float* __restrict__ lo_d) {
    static_assert(HC == 4 && LR == 320, "gr_up_q8_640_q16 geometry");
    constexpr int U_COLS = 16;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int row_g = lane >> 2, l4 = lane & 3;
    const int c = warp >> 1;
    const int dd = (warp & 1) * 8 + row_g;
    const int d0 = (int) blockIdx.x * U_COLS;
    const int i = c * N + d0 + dd;

    __shared__ __align__(16) int32_t loq[T][80];
    __shared__ float lod[T][10];
    __shared__ float rsS[T][HC];
    __shared__ float g_sm[T][HC][U_COLS];
    const int32_t* lo_q4 = reinterpret_cast<const int32_t*>(lo_qs);
    for (int idx = t; idx < T * 80; idx += 256) {
        const int k = idx / 80, o = idx - k * 80;
        loq[k][o] = __ldg(lo_q4 + idx);
    }
    if (t < T * 10) {
        const int k = t / 10, b10 = t - k * 10;
        lod[k][b10] = __ldg(lo_d + t);
    }
    if (t < T * HC) {
        const int k = t / HC, cc = t - k * HC;
        rsS[k][cc] = __ldg(m.a[k].rs + cc);
    }
    __syncthreads();

    const int8_t* up_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_up);
    const uint16_t* up_ds = reinterpret_cast<const uint16_t*>(up_qs + (size_t) D * LR);
    const int4* w4 = reinterpret_cast<const int4*>(up_qs + (size_t) i * LR);
    const uint32_t* ds32 = reinterpret_cast<const uint32_t*>(up_ds + (size_t) i * (LR / 32));

    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int p = 0; p < 5; ++p) {
        const int hb = p * 4 + l4;
        const int4 wv = __ldg(w4 + hb);
        const uint32_t dpair = __ldg(ds32 + p);
        const float dw = __half2float(__ushort_as_half((unsigned short) ((l4 & 2) ? (dpair >> 16) : (dpair & 0xffffu))));
        const int blk_lo = hb >> 1;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const int4 lv = *reinterpret_cast<const int4*>(&loq[k][4 * hb]);
            int s = gr_dp4a(wv.x, lv.x, 0);
            s = gr_dp4a(wv.y, lv.y, s);
            s = gr_dp4a(wv.z, lv.z, s);
            s = gr_dp4a(wv.w, lv.w, s);
            acc[k] += (dw * lod[k][blk_lo]) * (float) s;
        }
    }
    float mine[T <= 4 ? 1 : 2] = {};
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float s = acc[k];
        s += __shfl_xor_sync(0xffffffffu, s, 2, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 1, 4);
        if (k < 4) { if (l4 == k) mine[0] = s; }
        else { if constexpr (T > 4) { if (l4 + 4 == k) mine[1] = s; } }
    }
#pragma unroll
    for (int rep = 0; rep < (T <= 4 ? 1 : 2); ++rep) {
        const int k = l4 + rep * 4;
        if (k < T) {
            const FusedGrArgs& a = m.a[k];
            float x0 = __ldg(a.R + i);
            if (a.apply) {
                x0 = fmaf(__ldg(a.bo_prev + d0 + dd), 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC), x0);
                a.R_out[i] = x0;
            }
            const float x = x0 * __ldg(a.w_norm + i) * rsS[k][c];
            g_sm[k][c][dd] = x * sigmoidf_(mine[rep]);
        }
    }
    __syncthreads();
    if (t < T * U_COLS) {
        const int k = t >> 4, d_sub = t & 15;
        m.a[k].mixed[d0 + d_sub] = (g_sm[k][0][d_sub] + g_sm[k][1][d_sub] + g_sm[k][2][d_sub] + g_sm[k][3][d_sub]) * (1.0f / (float) HC);
    }
    if (m.a[0].q8_mixed != nullptr) {
        __shared__ int last;
        __threadfence();
        __syncthreads();
        if (t == 0) {
            unsigned* cnt = m.a[0].q8_cnt + d0 / 32;
            last = atomicAdd(cnt, 1u) == 1u;
            if (last) atomicExch(cnt, 0u);
        }
        __syncthreads();
        if (!last) return;
        const int c0 = (d0 / 32) * 32;
        for (int k = warp; k < T; k += 8) {
            const float xi = gr_ldcg_f32(m.a[k].mixed + c0 + lane);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[k].q8_mixed) + c0 / 32;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

bool gr_q8_v4_default_on(int dev) {
#if defined(__HIPCC__)
    (void) dev;
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes (Ampere sm_86)
    if (dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = (ok && ma == 8 && mi == 6) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

#if !defined(__HIPCC__)
constexpr int PKC512 = 512;
constexpr int PNKC512 = D / PKC512;
constexpr int PCPS512 = N / PKC512;

template <int T, int WARPS_BLK>
__global__ void __launch_bounds__(WARPS_BLK * 32) gr_down_q8_512_kernel(
        GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    static_assert(HC == 4 && N == 2560 && LR == 320, "gr_down_q8_512 geometry");
    static_assert((size_t) PNKC512 * (PR + 1) + 90 <= (size_t) D, "part+ssg+lo fits in xn_scratch");
    constexpr int MAIN_RBLKS = 320 / (WARPS_BLK * 5);
    constexpr int ROWS_BLK = WARPS_BLK * 5;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row_blk = (int) blockIdx.x, kc = (int) blockIdx.y;
    const int c = kc / PCPS512, kc_sub = kc - c * PCPS512, d_off = kc_sub * PKC512, col_base = c * N + d_off;

    __shared__ __align__(16) int32_t xq[T][128];
    __shared__ __align__(16) float xd[T][16];
    __shared__ float ss_warp[T][4];

    if (row_blk == MAIN_RBLKS) {
        const uint16_t* w_inj_bf = m.a[0].w_inject;
        const void* w_inj_q8 = m.a[0].q8_inject;
        if (w_inj_bf == nullptr && w_inj_q8 == nullptr) return;
        if (w_inj_q8 != nullptr) {
            if (tid < 128) {
                const int col4 = tid * 4, col = col_base + col4, col_n = d_off + col4;
                const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
                const int blk16 = tid >> 3, l8 = tid & 7;
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const FusedGrArgs& a = m.a[k];
                    float4 r4 = __ldg(reinterpret_cast<const float4*>(a.R + col));
                    if (a.apply) {
                        const float4 b4 = __ldg(reinterpret_cast<const float4*>(a.bo_prev + col_n));
                        const float gw = 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC);
                        r4.x = fmaf(b4.x, gw, r4.x); r4.y = fmaf(b4.y, gw, r4.y);
                        r4.z = fmaf(b4.z, gw, r4.z); r4.w = fmaf(b4.w, gw, r4.w);
                    }
                    const float x0 = r4.x * gn.x, x1 = r4.y * gn.y, x2 = r4.z * gn.z, x3 = r4.w * gn.w;
                    float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
                    const float d = q8_1_finite(q81_div(amax, 127.0f));
                    const uint32_t q0 = (uint8_t) q8_1_quant(x0, d, amax);
                    const uint32_t q1 = (uint8_t) q8_1_quant(x1, d, amax);
                    const uint32_t q2 = (uint8_t) q8_1_quant(x2, d, amax);
                    const uint32_t q3 = (uint8_t) q8_1_quant(x3, d, amax);
                    xq[k][tid] = (int32_t) (q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
                    if (l8 == 0) xd[k][blk16] = d;
                }
            }
            __syncthreads();
            if (warp < HC) {
                const int8_t* iqs = reinterpret_cast<const int8_t*>(w_inj_q8);
                const uint16_t* ids = reinterpret_cast<const uint16_t*>(iqs + (size_t) HC * D);
                const int blk_q = lane >> 1, d_off_q8 = kc * (PKC512 / 32);
                const int4 wv = __ldg(reinterpret_cast<const int4*>(iqs + (size_t) warp * D + col_base) + lane);
                const float dw = __half2float(__ushort_as_half(__ldg(ids + (size_t) warp * (D / 32) + d_off_q8 + blk_q)));
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const int4 xv = *reinterpret_cast<const int4*>(&xq[k][lane * 4]);
                    int s = gr_dp4a(wv.x, xv.x, 0); s = gr_dp4a(wv.y, xv.y, s); s = gr_dp4a(wv.z, xv.z, s); s = gr_dp4a(wv.w, xv.w, s);
                    float p = warp_sum(dw * xd[k][blk_q] * (float) s);
                    if (lane == 0) part[((size_t) k * PR + (LR + warp)) * PNKC512 + kc] = p;
                }
            }
        } else if (warp < HC) {
            const uint2* wi2 = reinterpret_cast<const uint2*>(w_inj_bf + (size_t) warp * D + col_base);
            float iacc[T];
#pragma unroll
            for (int k = 0; k < T; ++k) iacc[k] = 0.0f;
            for (int idx = lane; idx < 128; idx += 32) {
                const int col = col_base + idx * 4, col_n = d_off + idx * 4;
                const uint2 wv = __ldg(wi2 + idx);
                const float4 wf = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                              __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
                const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const FusedGrArgs& a = m.a[k];
                    float4 r4 = __ldg(reinterpret_cast<const float4*>(a.R + col));
                    if (a.apply) {
                        const float4 b4 = __ldg(reinterpret_cast<const float4*>(a.bo_prev + col_n));
                        const float gw = 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC);
                        r4.x = fmaf(b4.x, gw, r4.x); r4.y = fmaf(b4.y, gw, r4.y);
                        r4.z = fmaf(b4.z, gw, r4.z); r4.w = fmaf(b4.w, gw, r4.w);
                    }
                    iacc[k] = fmaf(wf.x, r4.x * gn.x, iacc[k]);
                    iacc[k] = fmaf(wf.y, r4.y * gn.y, iacc[k]);
                    iacc[k] = fmaf(wf.z, r4.z * gn.z, iacc[k]);
                    iacc[k] = fmaf(wf.w, r4.w * gn.w, iacc[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float sum = warp_sum(iacc[k]);
                if (lane == 0) part[((size_t) k * PR + (LR + warp)) * PNKC512 + kc] = sum;
            }
        }
        return;
    }

    if (tid < 128) {
        const int col4 = tid * 4, col = col_base + col4, col_n = d_off + col4;
        const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
        const int blk16 = tid >> 3, l8 = tid & 7;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            float4 r4 = __ldg(reinterpret_cast<const float4*>(a.R + col));
            if (a.apply) {
                const float4 b4 = __ldg(reinterpret_cast<const float4*>(a.bo_prev + col_n));
                const float gw = 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC);
                r4.x = fmaf(b4.x, gw, r4.x); r4.y = fmaf(b4.y, gw, r4.y);
                r4.z = fmaf(b4.z, gw, r4.z); r4.w = fmaf(b4.w, gw, r4.w);
            }
            float ss4 = r4.x * r4.x + r4.y * r4.y + r4.z * r4.z + r4.w * r4.w;
            const float x0 = r4.x * gn.x, x1 = r4.y * gn.y, x2 = r4.z * gn.z, x3 = r4.w * gn.w;
            float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const uint32_t q0 = (uint8_t) q8_1_quant(x0, d, amax);
            const uint32_t q1 = (uint8_t) q8_1_quant(x1, d, amax);
            const uint32_t q2 = (uint8_t) q8_1_quant(x2, d, amax);
            const uint32_t q3 = (uint8_t) q8_1_quant(x3, d, amax);
            xq[k][tid] = (int32_t) (q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
            if (l8 == 0) xd[k][blk16] = d;
            ss4 = warp_sum(ss4);
            if (lane == 0) ss_warp[k][warp] = ss4;
        }
    }
    __syncthreads();
    if (row_blk == 0 && tid < T) {
        ssg[tid * PNKC512 + kc] = ss_warp[tid][0] + ss_warp[tid][1] + ss_warp[tid][2] + ss_warp[tid][3];
    }

    const int8_t* wb_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_down);
    const uint16_t* wb_ds = reinterpret_cast<const uint16_t*>(wb_qs + (size_t) LR * D);
    const int blk_q = lane >> 1, d_off_q8 = kc * (PKC512 / 32);
    int4 xv_reg[T];
    float xdv_reg[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        xv_reg[k] = *reinterpret_cast<const int4*>(&xq[k][lane * 4]);
        xdv_reg[k] = xd[k][blk_q];
    }
    for (int r = 0; r < 5; ++r) {
        const int rr = row_blk * ROWS_BLK + warp * 5 + r;
        const int4 wv = __ldg(reinterpret_cast<const int4*>(wb_qs + (size_t) rr * D + (size_t) kc * PKC512) + lane);
        const float dw = __half2float(__ushort_as_half(__ldg(wb_ds + (size_t) rr * (D / 32) + d_off_q8 + blk_q)));
#pragma unroll
        for (int k = 0; k < T; ++k) {
            int s = gr_dp4a(wv.x, xv_reg[k].x, 0); s = gr_dp4a(wv.y, xv_reg[k].y, s);
            s = gr_dp4a(wv.z, xv_reg[k].z, s); s = gr_dp4a(wv.w, xv_reg[k].w, s);
            float p = warp_sum(dw * xdv_reg[k] * (float) s);
            if (lane == 0) part[((size_t) k * PR + rr) * PNKC512 + kc] = p;
        }
    }
}

template <int T>
__global__ void __launch_bounds__(320) gr_mid_q8_512_kernel(
        GrMulti m, const float* __restrict__ part, const float* __restrict__ ssg,
        int32_t* __restrict__ lo_qs, float* __restrict__ lo_d) {
    const int k = (int) blockIdx.x, t = (int) threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float rsS[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < PCPS512; ++q) ss += __ldg(&ssg[k * PNKC512 + t * PCPS512 + q]);
        const float rs = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[t] = rs;
        m.a[k].rs[t] = rs;
    }
    __syncthreads();
    if ((m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < HC) {
        const float* pr = part + ((size_t) k * PR + (LR + t)) * PNKC512;
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            float ps = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS512; ++q) ps += __ldg(pr + cc * PCPS512 + q);
            sum = fmaf(rsS[cc], ps, sum);
        }
        m.a[k].inject_out[t] = sum;
    }
    const int r32 = warp * 32 + lane;
    const float* pr = part + ((size_t) k * PR + r32) * PNKC512;
    float sum = 0.0f;
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) {
        float ps = 0.0f;
#pragma unroll
        for (int q = 0; q < PCPS512; ++q) ps += __ldg(pr + cc * PCPS512 + q);
        sum = fmaf(rsS[cc], ps, sum);
    }
    const float x = sum / (float) HC, lv = x * sigmoidf_(x);
    m.a[k].lo[r32] = lv;
    float amax = fabsf(lv);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    const uint32_t u0 = (uint8_t) q8_1_quant(lv, d, amax);
    const uint32_t u1 = __shfl_down_sync(0xffffffffu, u0, 1);
    const uint32_t u2 = __shfl_down_sync(0xffffffffu, u0, 2);
    const uint32_t u3 = __shfl_down_sync(0xffffffffu, u0, 3);
    if ((lane & 3) == 0) lo_qs[k * 80 + warp * 8 + (lane >> 2)] = (int32_t) (u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
    if (lane == 0) lo_d[k * 10 + warp] = d;
}

template <int T, int INLINED_MID, int PREFETCH_B>
__global__ void __launch_bounds__(256) gr_up_q8_512_q32_kernel(
        GrMulti m, const float* __restrict__ part, const float* __restrict__ ssg,
        const int32_t* __restrict__ lo_qs, const float* __restrict__ lo_d) {
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = (int) blockIdx.x * 32;
    const int c = warp >> 1, t16 = (int) blockIdx.x * 2 + (warp & 1);
    const int dd_local = lane >> 1, h2 = lane & 1, col32 = (warp & 1) * 16 + dd_local;
    const int i = c * N + d0 + col32;
    const int8_t* up_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_up);
    const uint16_t* up_ds = reinterpret_cast<const uint16_t*>(up_qs + (size_t) D * LR);
    const int tile_idx = c * (N / 16) + t16;
    const int4* w4 = reinterpret_cast<const int4*>(up_qs + (size_t) tile_idx * (16 * LR));
    const uint16_t* ds_tile = up_ds + (size_t) tile_idx * 160;

    int4 pw[PREFETCH_B > 0 ? PREFETCH_B : 1];
    float pdw[PREFETCH_B > 0 ? PREFETCH_B : 1];
#pragma unroll
    for (int b = 0; b < PREFETCH_B; ++b) {
        pw[b] = __ldg(w4 + b * 32 + lane);
        pdw[b] = __half2float(__ushort_as_half(__ldg(ds_tile + b * 16 + dd_local)));
    }

    __shared__ float rsS[T][HC];
    __shared__ __align__(16) int32_t loq[T][80];
    __shared__ float lod[T][10];
    __shared__ float g_sm[T][HC][32];

    if constexpr (INLINED_MID) {
        if (t < T * HC) {
            const int k = t / HC, cc = t - k * HC;
            float ss = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS512; ++q) ss += __ldg(&ssg[k * PNKC512 + cc * PCPS512 + q]);
            const float rs = rsqrtf(ss / (float) N + m.a[k].eps);
            rsS[k][cc] = rs;
            if (blockIdx.x == 0) m.a[k].rs[cc] = rs;
        }
        __syncthreads();
        if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
            const int k = t / HC, jt = t - k * HC;
            const float* pr = part + ((size_t) k * PR + (LR + jt)) * PNKC512;
            float sum = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float ps = 0.0f;
#pragma unroll
                for (int q = 0; q < PCPS512; ++q) ps += __ldg(pr + cc * PCPS512 + q);
                sum = fmaf(rsS[k][cc], ps, sum);
            }
            m.a[k].inject_out[jt] = sum;
        }
        for (int idx = warp; idx < T * 10; idx += 8) {
            const int k = idx / 10, b10 = idx - k * 10, r32 = b10 * 32 + lane;
            const float* pr = part + ((size_t) k * PR + r32) * PNKC512;
            float sum = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float ps = 0.0f;
#pragma unroll
                for (int q = 0; q < PCPS512; ++q) ps += __ldg(pr + cc * PCPS512 + q);
                sum = fmaf(rsS[k][cc], ps, sum);
            }
            const float x = sum / (float) HC, lv = x * sigmoidf_(x);
            if (blockIdx.x == 0) m.a[k].lo[r32] = lv;
            float amax = fabsf(lv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const uint32_t u0 = (uint8_t) q8_1_quant(lv, d, amax);
            const uint32_t u1 = __shfl_down_sync(0xffffffffu, u0, 1);
            const uint32_t u2 = __shfl_down_sync(0xffffffffu, u0, 2);
            const uint32_t u3 = __shfl_down_sync(0xffffffffu, u0, 3);
            if ((lane & 3) == 0) loq[k][b10 * 8 + (lane >> 2)] = (int32_t) (u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
            if (lane == 0) lod[k][b10] = d;
        }
    } else {
        for (int idx = t; idx < T * 80; idx += 256) loq[idx / 80][idx % 80] = __ldg(lo_qs + idx);
        if (t < T * 10) lod[t / 10][t % 10] = __ldg(lo_d + t);
        if (t < T * HC) rsS[t / HC][t % HC] = __ldg(m.a[t / HC].rs + (t % HC));
    }
    __syncthreads();

    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int b = 0; b < 10; ++b) {
        const int4 wv = (b < PREFETCH_B) ? pw[b] : __ldg(w4 + b * 32 + lane);
        const float dw = (b < PREFETCH_B) ? pdw[b] : __half2float(__ushort_as_half(__ldg(ds_tile + b * 16 + dd_local)));
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const int4 lv = *reinterpret_cast<const int4*>(&loq[k][b * 8 + h2 * 4]);
            int s = gr_dp4a(wv.x, lv.x, 0); s = gr_dp4a(wv.y, lv.y, s); s = gr_dp4a(wv.z, lv.z, s); s = gr_dp4a(wv.w, lv.w, s);
            const int partner = __shfl_xor_sync(0xffffffffu, s, 1);
            if (h2 == 0) acc[k] += (dw * lod[k][b]) * (float) (s + partner);
        }
    }
    if (h2 == 0) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            float x0 = __ldg(a.R + i);
            if (a.apply) {
                x0 = fmaf(__ldg(a.bo_prev + d0 + col32), 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC), x0);
                a.R_out[i] = x0;
            }
            g_sm[k][c][col32] = (x0 * __ldg(a.w_norm + i) * rsS[k][c]) * sigmoidf_(acc[k]);
        }
    }
    __syncthreads();
    for (int idx = t; idx < T * 32; idx += 256) {
        const int k = idx >> 5, col = idx & 31;
        const float mv = (g_sm[k][0][col] + g_sm[k][1][col] + g_sm[k][2][col] + g_sm[k][3][col]) * (1.0f / (float) HC);
        m.a[k].mixed[d0 + col] = mv;
        g_sm[k][0][col] = mv;
    }
    if (m.a[0].q8_mixed != nullptr) {
        __syncthreads();
        for (int k = warp; k < T; k += 8) {
            const float xi = g_sm[k][0][lane];
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[k].q8_mixed) + d0 / 32;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

// Wave 2D (STRATA_GR_Q8_V4): 100% lossless bit-exact Ampere sm_86 speedup for launch_q8_512_t.
// 1) Pre-quantize R'*w_norm ONCE per (kc, k) (eliminating 9x/17x redundant R/bo_prev/w_norm loads + INT8 quant).
// 2) Full-D 1-wave gr_down (64+1=65 blocks on 68 SMs, 640 threads = 20 warps = 1 warp/kc, 3.4 KB smem) folds gr_mid
//    into block-local shared memory, eliminating both `part` (207 KB) and the tiny T-block gr_mid launch/barrier.
// 3) 8-col/CTA gr_up (320 blocks = 94.1% wave efficiency on 68 SMs vs 58.8% for 80 blocks, 4.0 KB smem) reads
//    m.a[k].lo/rs directly from L1/L2 and computes exact b=0..9 sequential sums; falls back to counter-free q32
//    when q8_mixed != nullptr && q8_cnt == nullptr.
template <int T>
__global__ void __launch_bounds__(128) gr_prequant_q8_512_v4_kernel(
        GrMulti m, int32_t* __restrict__ xq_g, float* __restrict__ xd_g, float* __restrict__ ssg) {
    static_assert(HC == 4 && N == 2560 && LR == 320 && PKC512 == 512, "gr_prequant_q8_512_v4 geometry");
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kc = (int) blockIdx.x, k = (int) blockIdx.y;
    const int c = kc / PCPS512, kc_sub = kc - c * PCPS512, d_off = kc_sub * PKC512, col_base = c * N + d_off;
    const int col4 = tid * 4, col = col_base + col4, col_n = d_off + col4;

    __shared__ float ss_warp[4];

    const float* R_ptr = nullptr;
    const float* bo_ptr = nullptr;
    const float* inj_ptr = nullptr;
    bool apply = false;
#pragma unroll
    for (int kk = 0; kk < T; ++kk) {
        if (kk == k) {
            R_ptr = m.a[kk].R;
            bo_ptr = m.a[kk].bo_prev;
            inj_ptr = m.a[kk].inj_prev;
            apply = m.a[kk].apply;
        }
    }

    const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
    float4 r4 = __ldg(reinterpret_cast<const float4*>(R_ptr + col));
    if (apply) {
        const float4 b4 = __ldg(reinterpret_cast<const float4*>(bo_ptr + col_n));
        const float gw = 2.0f * sigmoidf_(__ldg(inj_ptr + c) / (float) HC);
        r4.x = fmaf(b4.x, gw, r4.x);
        r4.y = fmaf(b4.y, gw, r4.y);
        r4.z = fmaf(b4.z, gw, r4.z);
        r4.w = fmaf(b4.w, gw, r4.w);
    }
    float ss4 = r4.x * r4.x + r4.y * r4.y + r4.z * r4.z + r4.w * r4.w;
    const float x0 = r4.x * gn.x, x1 = r4.y * gn.y, x2 = r4.z * gn.z, x3 = r4.w * gn.w;
    float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1, 8));
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    const uint32_t q0 = (uint8_t) q8_1_quant(x0, d, amax);
    const uint32_t q1 = (uint8_t) q8_1_quant(x1, d, amax);
    const uint32_t q2 = (uint8_t) q8_1_quant(x2, d, amax);
    const uint32_t q3 = (uint8_t) q8_1_quant(x3, d, amax);

    const size_t kc_k = (size_t) kc * T + k;
    xq_g[kc_k * 128 + tid] = (int32_t) (q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if ((tid & 7) == 0) xd_g[kc_k * 16 + (tid >> 3)] = d;

    ss4 = warp_sum(ss4);
    if (lane == 0) ss_warp[warp] = ss4;
    __syncthreads();
    if (tid == 0) {
        ssg[(size_t) k * PNKC512 + kc] = ss_warp[0] + ss_warp[1] + ss_warp[2] + ss_warp[3];
    }
}

template <int T>
__global__ void __launch_bounds__(640, 1) gr_down_q8_512_v4_kernel(
        GrMulti m, const int32_t* __restrict__ xq_g, const float* __restrict__ xd_g, const float* __restrict__ ssg) {
    static_assert(HC == 4 && N == 2560 && LR == 320 && PNKC512 == 20, "gr_down_q8_512_v4 geometry");
    constexpr int P = pow2_ceil(T);
    const int tid = (int) threadIdx.x, kc = tid >> 5, lane = tid & 31;
    const int blk_q = lane >> 1, d_off_q8 = kc * (PKC512 / 32);
    const int tk = tsum_token<P>(lane);
    const bool owner = (lane == tsum_lane<P>(tk)) && (tk < T);

    __shared__ float s_part[5][T][PNKC512 + 1];   // padded stride 21 -> 0 bank conflicts (3,360 B @ T=8)
    __shared__ float rsS[T][HC];                  // 128 B @ T=8

    if (tid < HC) {
        const int cc = tid;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float ss = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS512; ++q) ss += __ldg(&ssg[(size_t) k * PNKC512 + cc * PCPS512 + q]);
            const float rs = rsqrtf(ss / (float) N + m.a[k].eps);
            rsS[k][cc] = rs;
            if (blockIdx.x == 0) m.a[k].rs[cc] = rs;
        }
    }

    if ((int) blockIdx.x == 64) {
        const uint16_t* w_inj_bf = m.a[0].w_inject;
        const void* w_inj_q8 = m.a[0].q8_inject;
        if (w_inj_bf == nullptr && w_inj_q8 == nullptr) return;
        if (w_inj_q8 != nullptr) {
            const int4* xq_ptr = reinterpret_cast<const int4*>(xq_g + (size_t) kc * T * 128);
            const float* xd_ptr = xd_g + (size_t) kc * T * 16 + blk_q;
            int4 xv_reg[T];
            float xdv_reg[T];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                xv_reg[k] = __ldg(xq_ptr + (size_t) k * 32 + lane);
                xdv_reg[k] = __ldg(xd_ptr + (size_t) k * 16);
            }
            const int8_t* iqs = reinterpret_cast<const int8_t*>(w_inj_q8);
            const uint16_t* ids = reinterpret_cast<const uint16_t*>(iqs + (size_t) HC * D);
#pragma unroll
            for (int r = 0; r < HC; ++r) {
                const int4 wv = __ldg(reinterpret_cast<const int4*>(iqs + (size_t) r * D + (size_t) kc * PKC512) + lane);
                const float dw = __half2float(__ushort_as_half(__ldg(ids + (size_t) r * (D / 32) + d_off_q8 + blk_q)));
                float acc[P];
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    int s = gr_dp4a(wv.x, xv_reg[k].x, 0);
                    s = gr_dp4a(wv.y, xv_reg[k].y, s);
                    s = gr_dp4a(wv.z, xv_reg[k].z, s);
                    s = gr_dp4a(wv.w, xv_reg[k].w, s);
                    acc[k] = (dw * xdv_reg[k]) * (float) s;
                }
#pragma unroll
                for (int k = T; k < P; ++k) acc[k] = 0.0f;
                const float p = tsum<P>(acc, lane);
                if (owner) s_part[r][tk][kc] = p;
            }
        } else {
            const int c = kc / PCPS512, kc_sub = kc - c * PCPS512, d_off = kc_sub * PKC512, col_base = c * N + d_off;
            for (int r = 0; r < HC; ++r) {
                const uint2* wi2 = reinterpret_cast<const uint2*>(w_inj_bf + (size_t) r * D + col_base);
                float iacc[T];
#pragma unroll
                for (int k = 0; k < T; ++k) iacc[k] = 0.0f;
                for (int idx = lane; idx < 128; idx += 32) {
                    const int col = col_base + idx * 4, col_n = d_off + idx * 4;
                    const uint2 wv = __ldg(wi2 + idx);
                    const float4 wf = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                                  __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
                    const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const FusedGrArgs& a = m.a[k];
                        float4 r4 = __ldg(reinterpret_cast<const float4*>(a.R + col));
                        if (a.apply) {
                            const float4 b4 = __ldg(reinterpret_cast<const float4*>(a.bo_prev + col_n));
                            const float gw = 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC);
                            r4.x = fmaf(b4.x, gw, r4.x); r4.y = fmaf(b4.y, gw, r4.y);
                            r4.z = fmaf(b4.z, gw, r4.z); r4.w = fmaf(b4.w, gw, r4.w);
                        }
                        iacc[k] = fmaf(wf.x, r4.x * gn.x, iacc[k]);
                        iacc[k] = fmaf(wf.y, r4.y * gn.y, iacc[k]);
                        iacc[k] = fmaf(wf.z, r4.z * gn.z, iacc[k]);
                        iacc[k] = fmaf(wf.w, r4.w * gn.w, iacc[k]);
                    }
                }
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float sum = warp_sum(iacc[k]);
                    if (lane == 0) s_part[r][k][kc] = sum;
                }
            }
        }
        __syncthreads();
        if (tid < HC * T) {
            const int r = tid / T, k = tid - r * T;
            float sum = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float ps = 0.0f;
#pragma unroll
                for (int q = 0; q < PCPS512; ++q) ps += s_part[r][k][cc * PCPS512 + q];
                sum = fmaf(rsS[k][cc], ps, sum);
            }
            float* inj_out = nullptr;
#pragma unroll
            for (int kk = 0; kk < T; ++kk) {
                if (kk == k) inj_out = m.a[kk].inject_out;
            }
            inj_out[r] = sum;
        }
        return;
    }

    const int4* xq_ptr = reinterpret_cast<const int4*>(xq_g + (size_t) kc * T * 128);
    const float* xd_ptr = xd_g + (size_t) kc * T * 16 + blk_q;
    int4 xv_reg[T];
    float xdv_reg[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        xv_reg[k] = __ldg(xq_ptr + (size_t) k * 32 + lane);
        xdv_reg[k] = __ldg(xd_ptr + (size_t) k * 16);
    }

    const int8_t* wb_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_down);
    const uint16_t* wb_ds = reinterpret_cast<const uint16_t*>(wb_qs + (size_t) LR * D);
    const int row0 = (int) blockIdx.x * 5;

    int4 wv = __ldg(reinterpret_cast<const int4*>(wb_qs + (size_t) row0 * D + (size_t) kc * PKC512) + lane);
    float dw = __half2float(__ushort_as_half(__ldg(wb_ds + (size_t) row0 * (D / 32) + d_off_q8 + blk_q)));

#pragma unroll
    for (int r = 0; r < 5; ++r) {
        int4 wv_next{};
        float dw_next = 0.0f;
        if (r < 4) {
            const int rr_next = row0 + r + 1;
            wv_next = __ldg(reinterpret_cast<const int4*>(wb_qs + (size_t) rr_next * D + (size_t) kc * PKC512) + lane);
            dw_next = __half2float(__ushort_as_half(__ldg(wb_ds + (size_t) rr_next * (D / 32) + d_off_q8 + blk_q)));
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            int s = gr_dp4a(wv.x, xv_reg[k].x, 0);
            s = gr_dp4a(wv.y, xv_reg[k].y, s);
            s = gr_dp4a(wv.z, xv_reg[k].z, s);
            s = gr_dp4a(wv.w, xv_reg[k].w, s);
            acc[k] = (dw * xdv_reg[k]) * (float) s;
        }
#pragma unroll
        for (int k = T; k < P; ++k) acc[k] = 0.0f;
        const float p = tsum<P>(acc, lane);
        if (owner) s_part[r][tk][kc] = p;
        if (r < 4) {
            wv = wv_next;
            dw = dw_next;
        }
    }
    __syncthreads();

    if (tid < 5 * T) {
        const int r = tid / T, k = tid - r * T;
        float sum = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            float ps = 0.0f;
#pragma unroll
            for (int q = 0; q < PCPS512; ++q) ps += s_part[r][k][cc * PCPS512 + q];
            sum = fmaf(rsS[k][cc], ps, sum);
        }
        const float x = sum / (float) HC;
        float* lo_ptr = nullptr;
#pragma unroll
        for (int kk = 0; kk < T; ++kk) {
            if (kk == k) lo_ptr = m.a[kk].lo;
        }
        lo_ptr[row0 + r] = x * sigmoidf_(x);
    }
}

template <int T>
__global__ void __launch_bounds__(128) gr_up_q8_512_q8_v4_kernel(GrMulti m) {
    static_assert(HC == 4 && N == 2560 && LR == 320 && N % 8 == 0, "gr_up_q8_512_q8_v4 geometry");
    const int t = (int) threadIdx.x, warp = t >> 5, lane = t & 31;
    const int d0 = (int) blockIdx.x * 8;
    const int t16 = (int) blockIdx.x >> 1, half8 = (int) blockIdx.x & 1;
    const int c = warp;
    const int b_sub = lane >> 4, l16 = lane & 15, dd_local = l16 >> 1, h2 = l16 & 1;

    const int8_t* up_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_up);
    const uint16_t* up_ds = reinterpret_cast<const uint16_t*>(up_qs + (size_t) D * LR);
    const int tile_idx = c * (N / 16) + t16;
    const int4* w4 = reinterpret_cast<const int4*>(up_qs + (size_t) tile_idx * (16 * LR));
    const uint16_t* ds_tile = up_ds + (size_t) tile_idx * 160;

    // Prefetch p = 0 and p = 1 (40% of weights) before lo quantization prologue.
    const int4 pw0 = __ldg(w4 + b_sub * 32 + half8 * 16 + l16);
    const float pdw0 = __half2float(__ushort_as_half(__ldg(ds_tile + b_sub * 16 + half8 * 8 + dd_local)));
    const int4 pw1 = __ldg(w4 + (2 + b_sub) * 32 + half8 * 16 + l16);
    const float pdw1 = __half2float(__ushort_as_half(__ldg(ds_tile + (2 + b_sub) * 16 + half8 * 8 + dd_local)));

    __shared__ float rsS[T][HC];
    __shared__ __align__(16) int32_t loq[T][80];
    __shared__ float lod[T][10];
    __shared__ float g_sm[T][HC][8];

    if (t < HC) {
#pragma unroll
        for (int k = 0; k < T; ++k) rsS[k][t] = __ldg(m.a[k].rs + t);
    }
    for (int idx = warp; idx < T * 10; idx += 4) {
        const int k = idx / 10, b10 = idx - k * 10;
        const float* lo_p = nullptr;
#pragma unroll
        for (int kk = 0; kk < T; ++kk) {
            if (kk == k) lo_p = m.a[kk].lo;
        }
        const float lv = __ldg(lo_p + b10 * 32 + lane);
        float amax = fabsf(lv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const uint32_t u0 = (uint8_t) q8_1_quant(lv, d, amax);
        const uint32_t u1 = __shfl_down_sync(0xffffffffu, u0, 1);
        const uint32_t u2 = __shfl_down_sync(0xffffffffu, u0, 2);
        const uint32_t u3 = __shfl_down_sync(0xffffffffu, u0, 3);
        if ((lane & 3) == 0) loq[k][b10 * 8 + (lane >> 2)] = (int32_t) (u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
        if (lane == 0) lod[k][b10] = d;
    }
    __syncthreads();

    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int p = 0; p < 5; ++p) {
        const int b = 2 * p + b_sub;
        const int4 wv = (p == 0) ? pw0 : (p == 1 ? pw1 : __ldg(w4 + b * 32 + half8 * 16 + l16));
        const float dw = (p == 0) ? pdw0 : (p == 1 ? pdw1 : __half2float(__ushort_as_half(__ldg(ds_tile + b * 16 + half8 * 8 + dd_local))));
        const float dw_odd = __shfl_xor_sync(0xffffffffu, dw, 16);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const int4 lv = *reinterpret_cast<const int4*>(&loq[k][b * 8 + h2 * 4]);
            int s = gr_dp4a(wv.x, lv.x, 0);
            s = gr_dp4a(wv.y, lv.y, s);
            s = gr_dp4a(wv.z, lv.z, s);
            s = gr_dp4a(wv.w, lv.w, s);
            const int s_sum = s + __shfl_xor_sync(0xffffffffu, s, 1);
            const int s_odd = __shfl_xor_sync(0xffffffffu, s_sum, 16);
            if (b_sub == 0 && h2 == 0) {
                acc[k] += (dw * lod[k][2 * p]) * (float) s_sum;
                acc[k] += (dw_odd * lod[k][2 * p + 1]) * (float) s_odd;
            }
        }
    }

    const int l4 = (b_sub << 1) | h2;
    const int src_lane = dd_local << 1;
    float mine[T <= 4 ? 1 : 2] = {};
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float total = __shfl_sync(0xffffffffu, acc[k], src_lane);
        if (k < 4) {
            if (l4 == k) mine[0] = total;
        } else {
            if constexpr (T > 4) {
                if (l4 + 4 == k) mine[1] = total;
            }
        }
    }

    const int i = c * N + d0 + dd_local;
    const float wn = __ldg(m.a[0].w_norm + i);
#pragma unroll
    for (int rep = 0; rep < (T <= 4 ? 1 : 2); ++rep) {
        const int k = l4 + rep * 4;
        if (k < T) {
            const float* R_p = nullptr;
            float* Rout_p = nullptr;
            const float* bo_p = nullptr;
            const float* inj_p = nullptr;
            bool apply_k = false;
#pragma unroll
            for (int kk = 0; kk < T; ++kk) {
                if (kk == k) {
                    R_p = m.a[kk].R;
                    Rout_p = m.a[kk].R_out;
                    bo_p = m.a[kk].bo_prev;
                    inj_p = m.a[kk].inj_prev;
                    apply_k = m.a[kk].apply;
                }
            }
            float x0 = __ldg(R_p + i);
            if (apply_k) {
                x0 = fmaf(__ldg(bo_p + d0 + dd_local), 2.0f * sigmoidf_(__ldg(inj_p + c) / (float) HC), x0);
                Rout_p[i] = x0;
            }
            g_sm[k][c][dd_local] = (x0 * wn * rsS[k][c]) * sigmoidf_(mine[rep]);
        }
    }
    __syncthreads();

    if (t < T * 8) {
        const int k = t >> 3, col = t & 7;
        const float mv = (g_sm[k][0][col] + g_sm[k][1][col] + g_sm[k][2][col] + g_sm[k][3][col]) * (1.0f / (float) HC);
        float* mix_p = nullptr;
#pragma unroll
        for (int kk = 0; kk < T; ++kk) {
            if (kk == k) mix_p = m.a[kk].mixed;
        }
        mix_p[d0 + col] = mv;
    }
    if (m.a[0].q8_mixed != nullptr) {
        __shared__ int last;
        __threadfence();
        __syncthreads();
        if (t == 0) {
            unsigned* cnt = m.a[0].q8_cnt + (d0 >> 5);
            last = atomicAdd(cnt, 1u) == 3u;
            if (last) atomicExch(cnt, 0u);
        }
        __syncthreads();
        if (!last) return;
        const int c0 = (d0 >> 5) << 5;
        for (int k = warp; k < T; k += 4) {
            const float* mix_p = nullptr;
            uint8_t* q8m_p = nullptr;
#pragma unroll
            for (int kk = 0; kk < T; ++kk) {
                if (kk == k) {
                    mix_p = m.a[kk].mixed;
                    q8m_p = m.a[kk].q8_mixed;
                }
            }
            const float xi = gr_ldcg_f32(mix_p + c0 + lane);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(q8m_p) + (c0 >> 5);
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

// Counter-free fallback for V4 when q8_mixed != nullptr && q8_cnt == nullptr.
template <int T>
__global__ void __launch_bounds__(256) gr_up_q8_512_q32_v4_kernel(GrMulti m) {
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = (int) blockIdx.x * 32;
    const int c = warp >> 1, t16 = (int) blockIdx.x * 2 + (warp & 1);
    const int dd_local = lane >> 1, h2 = lane & 1, col32 = (warp & 1) * 16 + dd_local;
    const int i = c * N + d0 + col32;
    const int8_t* up_qs = reinterpret_cast<const int8_t*>(m.a[0].q8_up);
    const uint16_t* up_ds = reinterpret_cast<const uint16_t*>(up_qs + (size_t) D * LR);
    const int tile_idx = c * (N / 16) + t16;
    const int4* w4 = reinterpret_cast<const int4*>(up_qs + (size_t) tile_idx * (16 * LR));
    const uint16_t* ds_tile = up_ds + (size_t) tile_idx * 160;

    int4 pw[2];
    float pdw[2];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        pw[b] = __ldg(w4 + b * 32 + lane);
        pdw[b] = __half2float(__ushort_as_half(__ldg(ds_tile + b * 16 + dd_local)));
    }

    __shared__ float rsS[T][HC];
    __shared__ __align__(16) int32_t loq[T][80];
    __shared__ float lod[T][10];
    __shared__ float g_sm[T][HC][32];

    if (t < HC) {
#pragma unroll
        for (int k = 0; k < T; ++k) rsS[k][t] = __ldg(m.a[k].rs + t);
    }
    for (int idx = warp; idx < T * 10; idx += 8) {
        const int k = idx / 10, b10 = idx - k * 10;
        const float* lo_p = nullptr;
#pragma unroll
        for (int kk = 0; kk < T; ++kk) {
            if (kk == k) lo_p = m.a[kk].lo;
        }
        const float lv = __ldg(lo_p + b10 * 32 + lane);
        float amax = fabsf(lv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const uint32_t u0 = (uint8_t) q8_1_quant(lv, d, amax);
        const uint32_t u1 = __shfl_down_sync(0xffffffffu, u0, 1);
        const uint32_t u2 = __shfl_down_sync(0xffffffffu, u0, 2);
        const uint32_t u3 = __shfl_down_sync(0xffffffffu, u0, 3);
        if ((lane & 3) == 0) loq[k][b10 * 8 + (lane >> 2)] = (int32_t) (u0 | (u1 << 8) | (u2 << 16) | (u3 << 24));
        if (lane == 0) lod[k][b10] = d;
    }
    __syncthreads();

    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int b = 0; b < 10; ++b) {
        const int4 wv = (b < 2) ? pw[b] : __ldg(w4 + b * 32 + lane);
        const float dw = (b < 2) ? pdw[b] : __half2float(__ushort_as_half(__ldg(ds_tile + b * 16 + dd_local)));
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const int4 lv = *reinterpret_cast<const int4*>(&loq[k][b * 8 + h2 * 4]);
            int s = gr_dp4a(wv.x, lv.x, 0); s = gr_dp4a(wv.y, lv.y, s); s = gr_dp4a(wv.z, lv.z, s); s = gr_dp4a(wv.w, lv.w, s);
            const int partner = __shfl_xor_sync(0xffffffffu, s, 1);
            if (h2 == 0) acc[k] += (dw * lod[k][b]) * (float) (s + partner);
        }
    }
    if (h2 == 0) {
        const float wn = __ldg(m.a[0].w_norm + i);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            float x0 = __ldg(a.R + i);
            if (a.apply) {
                x0 = fmaf(__ldg(a.bo_prev + d0 + col32), 2.0f * sigmoidf_(__ldg(a.inj_prev + c) / (float) HC), x0);
                a.R_out[i] = x0;
            }
            g_sm[k][c][col32] = (x0 * wn * rsS[k][c]) * sigmoidf_(acc[k]);
        }
    }
    __syncthreads();
    for (int idx = t; idx < T * 32; idx += 256) {
        const int k = idx >> 5, col = idx & 31;
        const float mv = (g_sm[k][0][col] + g_sm[k][1][col] + g_sm[k][2][col] + g_sm[k][3][col]) * (1.0f / (float) HC);
        float* mix_p = nullptr;
#pragma unroll
        for (int kk = 0; kk < T; ++kk) {
            if (kk == k) mix_p = m.a[kk].mixed;
        }
        mix_p[d0 + col] = mv;
        g_sm[k][0][col] = mv;
    }
    if (m.a[0].q8_mixed != nullptr) {
        __syncthreads();
        for (int k = warp; k < T; k += 8) {
            const float xi = g_sm[k][0][lane];
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            uint8_t* q8m_p = nullptr;
#pragma unroll
            for (int kk = 0; kk < T; ++kk) {
                if (kk == k) q8m_p = m.a[kk].q8_mixed;
            }
            GrQ81* y = reinterpret_cast<GrQ81*>(q8m_p) + d0 / 32;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

bool gr_q8_v4_on(int T) {
    // Opt-in only (default OFF): measured +1.06 ms/win on Dual RTX 3080 20GB sm_86 vs launch_q8_512_t.
    static const int env = [] {
        const char* v = std::getenv("STRATA_GR_Q8_V4");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    if (env <= 0) return false;
    if (env >= 2) return true;
    return T >= 2;
}

template <int T>
void launch_q8_512_v4_t(const GrMulti& m, float* scratch, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    // Workspace inside xn_scratch (T * D = T * 10240 floats, 16B aligned):
    //   xq_g    : T * PNKC512 * 128 = T * 2560 int32s (10,240 * T bytes, offset 0)
    //   xd_g    : T * PNKC512 * 16  = T * 320  floats ( 1,280 * T bytes, offset T*2560)
    //   ssg_512 : T * PNKC512       = T * 20   floats (    80 * T bytes, offset T*2880)
    // Total: T * 2900 floats (28.3% of T * 10240 floats).
    static_assert((size_t) PNKC512 * (PKC512 / 4 + PKC512 / 32 + 1) <= (size_t) D,
                  "gr_q8_512_v4 workspace fits in xn_scratch");
    int32_t* xq_g = reinterpret_cast<int32_t*>(scratch);
    float* xd_g = scratch + (size_t) T * PNKC512 * 128;
    float* ssg_512 = xd_g + (size_t) T * PNKC512 * 16;
    const bool need_inj = (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr);
    const bool can_sub32 = (m.a[0].q8_mixed == nullptr || m.a[0].q8_cnt != nullptr);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    gr_prequant_q8_512_v4_kernel<T><<<dim3(PNKC512, T), 128, 0, st>>>(m, xq_g, xd_g, ssg_512);
    gr_down_q8_512_v4_kernel<T><<<need_inj ? 65 : 64, 640, 0, st>>>(m, xq_g, xd_g, ssg_512);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    if (can_sub32) {
        gr_up_q8_512_q8_v4_kernel<T><<<N / 8, 128, 0, st>>>(m);
    } else {
        gr_up_q8_512_q32_v4_kernel<T><<<N / 32, 256, 0, st>>>(m);
    }
}

template <int T>
void launch_q8_512_t(const GrMulti& m, float* part, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    if (gr_q8_v4_on(T)) {
        launch_q8_512_v4_t<T>(m, part, st, stamp_buf, stamp_i0);
        return;
    }
    float* ssg_512 = part + (size_t) T * PNKC512 * PR;
    const bool need_inj = (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    if constexpr (T == 1 || T == 5) {
        gr_down_q8_512_kernel<T, 4><<<dim3(need_inj ? 17 : 16, PNKC512), 128, 0, st>>>(m, part, ssg_512);
    } else {
        gr_down_q8_512_kernel<T, 8><<<dim3(need_inj ? 9 : 8, PNKC512), 256, 0, st>>>(m, part, ssg_512);
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    if constexpr (T <= 2) {
        gr_up_q8_512_q32_kernel<T, 1, 2><<<N / 32, 256, 0, st>>>(m, part, ssg_512, nullptr, nullptr);
    } else {
        float* lo_d = ssg_512 + (size_t) T * PNKC512;
        int32_t* lo_qs = reinterpret_cast<int32_t*>(lo_d + (size_t) T * 10);
        gr_mid_q8_512_kernel<T><<<T, 320, 0, st>>>(m, part, ssg_512, lo_qs, lo_d);
        gr_up_q8_512_q32_kernel<T, 0, 2><<<N / 32, 256, 0, st>>>(m, part, ssg_512, lo_qs, lo_d);
    }
}
#endif

template <int T> void launch_q8_t(const GrMulti& m, float* part, float* ssg, cudaStream_t st, unsigned long long* stamp_buf,
                                  int stamp_i0) {
#if !defined(__HIPCC__)
    if (hc_q8_packed_on() && hc_q8_up_tile_on() && N == 2560 && LR == 320 && HC == 4 &&
        hc_q8_is_packed_ptr(m.a[0].q8_down) && hc_q8_is_up_tiled_ptr(m.a[0].q8_up) &&
        (m.a[0].q8_inject == nullptr || hc_q8_is_packed_ptr(m.a[0].q8_inject))) {
        launch_q8_512_t<T>(m, part, st, stamp_buf, stamp_i0);
        return;
    }
#endif
    if (hc_q8_packed_on() && hc_q8_is_packed_ptr(m.a[0].q8_down) && hc_q8_is_packed_ptr(m.a[0].q8_up) &&
        (m.a[0].q8_inject == nullptr || hc_q8_is_packed_ptr(m.a[0].q8_inject)) && LR == 320 && HC == 4) {
        static const int hc_opt = [] { const char* v = std::getenv("STRATA_HC_Q8_OPT"); return v ? std::atoi(v) : 1; }();
        const bool opt_qcnt_ok = (m.a[0].q8_mixed == nullptr || m.a[0].q8_cnt != nullptr);
        if (hc_opt > 0 && opt_qcnt_ok && (T != 2 || hc_opt >= 2)) {
            float* ssg_640 = (float*) part + (size_t) T * PNKC640 * PR;
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            gr_down_q8_640_kernel<T><<<dim3(8, PNKC640), 160, 0, st>>>(m, part, ssg_640);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if constexpr (T == 1) {
                gr_mid_up_q8_640_q16_kernel<1><<<N / 16, 256, 0, st>>>(m, part, ssg_640);
            } else {
                float* lo_d = ssg_640 + (size_t) T * PNKC640;
                int8_t* lo_qs = reinterpret_cast<int8_t*>(lo_d + (size_t) T * 10);
                gr_mid_q8_640_kernel<T><<<dim3(10, T), 32, 0, st>>>(m, part, ssg_640, lo_qs, lo_d);
                gr_up_q8_640_q16_kernel<T><<<N / 16, 256, 0, st>>>(m, lo_qs, lo_d);
            }
            return;
        }
        float* ssg_p = (float*) part + (size_t) T * PNKC * PR;
        static const int dp4a_mode = [] { const char* v = std::getenv("STRATA_HC_Q8_DP4A"); return v ? std::atoi(v) : 2; }();
        static const int up_th = [] { const char* v = std::getenv("STRATA_HC_UP_TH"); return (v && std::atoi(v) == 128) ? 128 : 256; }();
        static const bool use_2k = [] { const char* v = std::getenv("STRATA_HC_Q8_2K"); return !(v != nullptr && v[0] == '0'); }();
        static const bool use_3k = [] { const char* v = std::getenv("STRATA_HC_Q8_3K"); return !(v != nullptr && v[0] == '0'); }();
        static const int down_rpw = [] { const char* v = std::getenv("STRATA_HC_DOWN_RPW"); return v ? std::atoi(v) : 0; }();
        static const int down_th_env = [] { const char* v = std::getenv("STRATA_HC_DOWN_TH"); return v ? std::atoi(v) : -1; }();
        const int down_th = down_th_env > 0 ? down_th_env : (T == 1 ? 128 : 256);
        static const int mid_fast = [] { const char* v = std::getenv("STRATA_HC_MID_FAST"); return v ? std::atoi(v) : 1; }();
        static const int up_q32 = [] { const char* v = std::getenv("STRATA_HC_UP_Q32"); return v ? std::atoi(v) : 16; }();
        static const int midup_q16_env = [] { const char* v = std::getenv("STRATA_HC_MIDUP_Q16"); return v ? std::atoi(v) : -1; }();
        const int midup_q16 = midup_q16_env >= 0 ? midup_q16_env : (T == 1 ? 1 : 0);
        const bool can_sub32 = (m.a[0].q8_mixed == nullptr || m.a[0].q8_cnt != nullptr);
        auto launch_down_fn = [&]() {
            if (dp4a_mode >= 2) {
                const int rpw = down_rpw > 0 ? down_rpw : ((T == 1 || T == 3) ? 8 : 4);
                if (down_th == 128) {
                    if (rpw == 8) gr_down_q8_dp4a_128_kernel<T, 8><<<dim3(LR / (4 * 8), PNKC), 128, 0, st>>>(m, part, ssg_p);
                    else gr_down_q8_dp4a_128_kernel<T, 4><<<dim3(LR / (4 * 4), PNKC), 128, 0, st>>>(m, part, ssg_p);
                } else {
                    if (rpw == 8) gr_down_q8_dp4a_kernel<T, 8><<<dim3(LR / (WARPS * 8), PNKC), THREADS, 0, st>>>(m, part, ssg_p);
                    else gr_down_q8_dp4a_kernel<T, 4><<<dim3(PRG, PNKC), THREADS, 0, st>>>(m, part, ssg_p);
                }
            } else if (down_rpw == 2) {
                gr_down_q8_packed_kernel<T, 2><<<dim3(LR / (WARPS * 2), PNKC), THREADS, 0, st>>>(m, part, ssg_p);
            } else {
                gr_down_q8_packed_kernel<T><<<dim3(PRG, PNKC), THREADS, 0, st>>>(m, part, ssg_p);
            }
        };
        if (dp4a_mode > 0 && midup_q16 > 0 && T <= midup_q16 && use_3k && can_sub32) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            launch_down_fn();
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            gr_mid_up_q8_dp4a_q16_kernel<T><<<N / 16, 256, 0, st>>>(m, part, ssg_p);
            return;
        }
        if (dp4a_mode > 0 && use_2k && T == 1 && use_3k && (up_q32 == 0 || up_q32 == 16) && can_sub32) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            launch_down_fn();
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if (up_th == 128)
                gr_mid_up_q8_dp4a_kernel<T, 128><<<N / 8, 128, 0, st>>>(m, part, ssg_p);
            else
                gr_mid_up_q8_dp4a_kernel<T, 256><<<N / 8, 256, 0, st>>>(m, part, ssg_p);
            return;
        }
        if (dp4a_mode > 0 && use_3k) {
            float* lo_d = ssg_p + (size_t) T * PNKC;
            int8_t* lo_qs = reinterpret_cast<int8_t*>(lo_d + (size_t) T * 10);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            launch_down_fn();
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if (mid_fast)
                gr_mid_q8_dp4a_fast_kernel<T><<<dim3(10, T), 128, 0, st>>>(m, part, ssg_p, lo_qs, lo_d);
            else
                gr_mid_q8_dp4a_kernel<T><<<10, 256, 0, st>>>(m, part, ssg_p, lo_qs, lo_d);
            if (up_q32 == 16 && can_sub32)
                gr_up_q8_dp4a_q16_kernel<T><<<N / 16, 256, 0, st>>>(m, lo_qs, lo_d);
            else if (up_q32 == 256)
                gr_up_q8_dp4a_q32_kernel<T, 256><<<N / 32, 256, 0, st>>>(m, lo_qs, lo_d);
            else if (up_q32 == 512 || up_q32 == 16 || !can_sub32)
                gr_up_q8_dp4a_q32_kernel<T, 512><<<N / 32, 512, 0, st>>>(m, lo_qs, lo_d);
            else if (up_th == 128)
                gr_up_q8_dp4a128_kernel<T><<<N / 8, 128, 0, st>>>(m, lo_qs, lo_d);
            else
                gr_up_q8_dp4a_kernel<T><<<N / 8, 256, 0, st>>>(m, lo_qs, lo_d);
            return;
        }
        if (!can_sub32) {
            // Fall through to counter-free q32 path below when q8_mixed is requested without q8_cnt.
        } else {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            gr_down_q8_packed_kernel<T><<<dim3(PRG, PNKC), THREADS, 0, st>>>(m, part, ssg_p);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if (use_3k) {
                gr_mid_q8_kernel<T><<<10, 256, 0, st>>>(m, part, ssg_p);
                gr_up_q8_only_kernel<T><<<N / 8, 256, 0, st>>>(m);
            } else {
                gr_up_q8_packed_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg_p);
            }
            return;
        }
    }
    static const bool ts = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    static const bool pfs = [] { const char* v = std::getenv("STRATA_GR_Q8_PFS"); return v != nullptr && std::atoi(v) != 0; }();
    static const int rpw_env = [] {
        const char* v = std::getenv("STRATA_GR_DOWN_RPW");
        if (v == nullptr || v[0] == '\0') return 0;
        const int r = std::atoi(v);
        return (r == 1 || r == 2 || r == 4) ? r : 0;
    }();
    const int rpw = rpw_env > 0 ? rpw_env : (T == 1 ? 1 : 4);
    if (ts) {
        if (pfs) {
            if (rpw == 1) gr_down_q8_fast_kernel<T, 1, true><<<dim3(LR / (WARPS * 1) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            else if (rpw == 2) gr_down_q8_fast_kernel<T, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            else gr_down_q8_fast_kernel<T, 4, true><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        } else {
            if (rpw == 1) gr_down_q8_fast_kernel<T, 1, false><<<dim3(LR / (WARPS * 1) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            else if (rpw == 2) gr_down_q8_fast_kernel<T, 2, false><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
            else gr_down_q8_fast_kernel<T, 4, false><<<dim3(LR / (WARPS * 4) + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
        }
    } else {
        gr_down_q8_kernel<T><<<dim3(Q8_RG + 1, Q8_NKC), THREADS, 0, st>>>(m, part, ssg);
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    static const bool qfuse_hc_env = [] { const char* v = std::getenv("STRATA_QFUSE_HC"); return v != nullptr && std::atoi(v) != 0; }();
#if !STRATA_GR_FAST_BUILD
    const bool use_q32 = m.a[0].q8_mixed != nullptr && qfuse_hc_local();
#else
    const bool use_q32 = m.a[0].q8_mixed != nullptr && qfuse_hc_env;
#endif
    if (use_q32) {   // the block owns a q8_1 group (no atomic counter / fence)
        static const int upg = [] { const char* v = std::getenv("STRATA_GR_Q32_G"); const int g = v ? std::atoi(v) : 1; return g == 2 || g == 4 || g == 8 ? g : 1; }();
        if (upg == 2) gr_up_q8_q32_kernel<T, 2><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else if (upg == 4) gr_up_q8_q32_kernel<T, 4><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else if (upg == 8) gr_up_q8_q32_kernel<T, 8><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        else gr_up_q8_q32_kernel<T, 1><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m, part, ssg);
        return;
    }
    if (ts) gr_up_q8_fast_kernel<T, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
    else gr_up_q8_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
}
void launch_q8(const GrMulti& m, float* scratch, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    float* part = scratch;
    float* ssg = scratch + (size_t) m.T * Q8_NKC * PR;
    switch (m.T) {
        case 1: launch_q8_t<1>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 2: launch_q8_t<2>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 3: launch_q8_t<3>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 4: launch_q8_t<4>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 5: launch_q8_t<5>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 6: launch_q8_t<6>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 7: launch_q8_t<7>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        default: launch_q8_t<8>(m, part, ssg, st, stamp_buf, stamp_i0); break;
    }
}

}  // namespace

#if STRATA_GR_FAST_BUILD
int g_gr_fast = -1;   // fused_gr_set_fast (the bench); -1 = STRATA_GR_FAST, else the card's default
static bool gr_fast() {
    static const int env = [] { const char* v = std::getenv("STRATA_GR_FAST"); return v ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (g_gr_fast >= 0) return g_gr_fast != 0;
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    return true;
#else
    { const char* v = std::getenv("STRATA_SM70_TABLE"); return cur_dev_volta() && v != nullptr && std::atoi(v) != 0; }   // PR 1401: opt-in   // CUDA: on Volta (V100-SXM2: 50.9 -> 46.7 us a read at T 1, bitwise); elsewhere opt-in
#endif
}
#else
int g_gr_fast = -1;
#endif
void fused_gr_set_fast(int on) { g_gr_fast = on; }

// STRATA_GR_V3: the stream-split hyper-connection read (gr_down_v3_kernel / gr_up_v3_kernel).  Another summation order than the default
// read (~1e-7; a greedy tie can flip, so the answers are not byte-identical to 0.2.6's).  0.2.7: ON by default on a compute capability 12.0
// card (RTX 50 / RTX PRO Blackwell: sm120_series.hpp, STRATA_SM120_PERF=0 turns the set off) with more than 13 GiB of memory, discrete;
// measured on the RTX PRO 5000 72 GB with every expert resident: code decode 245.1 -> 248.1 tok/s (+1.2%, identical tokens), a story prompt
// +6.4% (tokens changed, not a claim), held-out document prompt +4.3%, with STRATA_PROMPT_ATTN_IMMA=1 +1.5% decode / +1.6-1.8% prompt together,
// 5 pairs.  NOT a default elsewhere: it measured -3.0% / -5.9% on 2x RTX A4000 (sm_86) and +1.0% / -3.4% on an RTX 3060 (sm_86), and a 12 GB
// sm_120 card (RTX 5070: streams most experts, the read is a small share of its window) is unmeasured.  STRATA_GR_V3=0 / 1 forces it off / on
// on any card; never in a HIP build (gfx12 reports compute capability 12.0 too).  Decided per card, first asked in fused_gr_check (before any
// graph capture).
static bool gr_v3_default_on(int dev) {
#if defined(__HIPCC__)
    (void) dev;
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && strata::gr_v3_default(false, p.major, p.minor, p.integrated != 0, (double) p.totalGlobalMem, strata::qwen_defaults_026()) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}


// BW-DENSE STRATA_GR_V3_PF: the v3 read's load-ordering variants, bitwise the kernels without them (gr_v3_screen: 0 differing, T 1-8).
// Bits 0-1 gr_down (1 = the staging's loads of every token in flight together, 2 = weight prefetch), bits 2-3 gr_up (1 = partial sums and
// per-row inputs loaded before use, 2 = weight prefetch), bits 4-5 gr_down rows a warp 2 / 4 (T <= 4).  Measured on the RTX PRO 5000 (cold
// weights, 16 sets, read = down + up): 5 (= down 1, up 1) is 4-8% faster at T 1-8 (T4 26.45 -> 24.90 us); weight prefetch and 2 / 4 rows a
// warp are slower (2 = +17% at T4) and stay off.  Default: 5 on a compute capability 12.0 card, 0 elsewhere (unmeasured there);
// STRATA_GR_V3_PF=0 restores the plain kernels, any value forces that mask.
static int v3_pf_mask() {
    static const int env = [] { const char* e = std::getenv("STRATA_GR_V3_PF"); return e != nullptr ? std::atoi(e) : -1; }();
    if (env >= 0) return env;
#if defined(__HIPCC__)
    return 0;
#else
    static int per_dev[64];   // 0 unknown, else mask + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok ? strata::gr_v3_pf_default(ma, mi) : 0);
    }
    return per_dev[dev] - 1;
#endif
}
static int g_v3_pf_force = -1;   // fused_gr_v3_pf (tests, benchmarks): the mask for every read; -1 = STRATA_GR_V3_PF
// A kernel's dynamic shared memory opt-in (and its carveout) belongs to the DEVICE it is set on, not to the process: a layer split or a tensor-parallel run launches the
// same kernel on several cards, and a process-wide `static const bool once` set it on the first card that got there only.  The second card then launched past the
// 48 KB default and failed ("invalid argument", reported inside a graph capture as "operation failed due to a previous error during capture", 0 tokens).
// `done` is one flag per device; the first launch on each device sets the attributes (under a mutex: two cards' threads may arrive together).
template <class F>
static void set_attr_once_per_device(bool (&done)[64], F&& set) {
    static std::mutex mu;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); set(); return; }
    std::lock_guard<std::mutex> lk(mu);
    if (!done[dev]) {
        set();
        done[dev] = true;
    }
}
template <int K, int PF>
static void gr_down_pf_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    static bool done[64] = {};
    set_attr_once_per_device(done, [] {
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, 1, PF>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, 1, PF>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    gr_down_v3_kernel<1, K, true, 1, PF><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
template <int PF>
static bool gr_down_pf_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_pf_launch<1, PF>(m, part, ssg, st); return true;
    case 2: gr_down_pf_launch<2, PF>(m, part, ssg, st); return true;
    case 3: gr_down_pf_launch<3, PF>(m, part, ssg, st); return true;
    case 4: gr_down_pf_launch<4, PF>(m, part, ssg, st); return true;
    case 5: gr_down_pf_launch<5, PF>(m, part, ssg, st); return true;
    case 6: gr_down_pf_launch<6, PF>(m, part, ssg, st); return true;
    case 7: if (kFusedGrMaxT >= 7) { gr_down_pf_launch<7, PF>(m, part, ssg, st); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_down_pf_launch<8, PF>(m, part, ssg, st); return true; } return false;
    default: return false;
    }
}
// the exact-T down kernels of 1..4 tokens with R2V rows a warp (2 or 4: half / a quarter of the blocks, each staging the stream's
// activations once for R2V times the rows; the same dots)
template <int K, int R2V>
static void gr_down_r2_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    gr_down_v3_kernel<1, K, true, R2V><<<dim3(LR / (WARPS * R2V) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
// the same with the register-blocked dot phase (RB, STRATA_GR_V3_PF bit 7): its shared memory opt-in is set on first use
template <int K, int R2V>
static void gr_down_rb_launch(const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    constexpr size_t sm = (size_t) K * N * sizeof(float);
    static bool done[64] = {};
    set_attr_once_per_device(done, [] {
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, R2V, 0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
        cudaFuncSetAttribute(gr_down_v3_kernel<1, K, true, R2V, 0, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    gr_down_v3_kernel<1, K, true, R2V, 0, true><<<dim3(LR / (WARPS * R2V) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
}
template <int R2V>
static bool gr_down_rb_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_rb_launch<1, R2V>(m, part, ssg, st); return true;
    case 2: gr_down_rb_launch<2, R2V>(m, part, ssg, st); return true;
    case 3: gr_down_rb_launch<3, R2V>(m, part, ssg, st); return true;
    case 4: gr_down_rb_launch<4, R2V>(m, part, ssg, st); return true;
    case 5: gr_down_rb_launch<5, R2V>(m, part, ssg, st); return true;
    case 6: gr_down_rb_launch<6, R2V>(m, part, ssg, st); return true;
    case 7: if (kFusedGrMaxT >= 7) { gr_down_rb_launch<7, R2V>(m, part, ssg, st); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_down_rb_launch<8, R2V>(m, part, ssg, st); return true; } return false;
    default: return false;
    }
}
template <int R2V>
static bool gr_down_r2_dispatch_k(int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (n_tok) {
    case 1: gr_down_r2_launch<1, R2V>(m, part, ssg, st); return true;
    case 2: gr_down_r2_launch<2, R2V>(m, part, ssg, st); return true;
    case 3: gr_down_r2_launch<3, R2V>(m, part, ssg, st); return true;
    case 4: gr_down_r2_launch<4, R2V>(m, part, ssg, st); return true;
    default: return false;
    }
}
static bool gr_down_pf_dispatch(int pf, int n_tok, const GrMulti& m, float* part, float* ssg, cudaStream_t st) {
    switch (pf & 3) {
    case 1: return gr_down_pf_dispatch_k<1>(n_tok, m, part, ssg, st);
    case 2: return gr_down_pf_dispatch_k<2>(n_tok, m, part, ssg, st);
    case 3: return gr_down_pf_dispatch_k<3>(n_tok, m, part, ssg, st);
    default: return false;
    }
}
template <int PF>
static bool gr_up_pf_dispatch_k(int n_tok, const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
#define GR_UP_PF(K) case K: gr_up_v3_kernel<1, K, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true;
    switch (n_tok) {
    GR_UP_PF(1) GR_UP_PF(2) GR_UP_PF(3) GR_UP_PF(4) GR_UP_PF(5) GR_UP_PF(6)
    case 7: if (kFusedGrMaxT >= 7) { gr_up_v3_kernel<1, 7, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true; } return false;
    case 8: if (kFusedGrMaxT >= 8) { gr_up_v3_kernel<1, 8, true, PF><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg); return true; } return false;
    default: return false;
    }
#undef GR_UP_PF
}
static bool gr_up_pf_dispatch(int pf, int n_tok, const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
    switch (pf & 3) {
    case 1: return gr_up_pf_dispatch_k<1>(n_tok, m, part, ssg, st);
    case 2: return gr_up_pf_dispatch_k<2>(n_tok, m, part, ssg, st);
    case 3: return gr_up_pf_dispatch_k<3>(n_tok, m, part, ssg, st);
    default: return false;
    }
}

// ================================ SM80+ Native BF16 Tensor Core Hyper-Connection Read v3 (STRATA_HC_BF16TC) ================
// Keeps 100% native BF16 weights (w_down, w_up, w_inject) with ZERO weight quantization while saturating sm_80+ HBM:
//   1. gr_down_bf16_tc_native_kernel: fuses norm + down + inject with 64 rows/CTA -> (LR/64 + 1) x (D/512) CTAs
//      + software-pipelined 128-bit uint4 loads into bank-conflict-free 36-dword-strided smem + mma.m16n8k16.
//   2. gr_part_reduce_bf16_kernel: T-block epilogue reducing part[] ONCE (eliminates UPM_BLOCKS redundant part reads).
//   3. gr_up_bf16_tc_native_kernel: UPM_BLOCKS CTAs reading lo_bf + software-pipelined 128-bit uint4 w_up -> mma.m16n8k16 +
//      fused R-apply + sigmoid + stream mean + gr_q8_tail (STRATA_QFUSE=1, when q8_cnt is provided).
// Strictly opt-in via STRATA_HC_BF16TC=1 (default OFF to preserve 100% bitwise default parity).
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_GR_BF16_TC_SM80 1
#else
#define STRATA_GR_BF16_TC_SM80 0
#endif

#if STRATA_GR_BF16_TC_SM80
static __device__ __forceinline__ void gr_mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                            uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

constexpr int BF_KC = (N % 512 == 0) ? 512 : Q8_KC;
constexpr int BF_NB = BF_KC / 32;
constexpr int BF_CPS = N / BF_KC;
constexpr int BF_NKC = D / BF_KC;
constexpr int BF_RG64 = LR / 64;
constexpr int BF_SW_STRIDE = 36;   // 32 uint32s (64 BF16) + 4 pad -> 16B aligned & gcd(36,32)=4 => 0 bank conflicts

template <int T>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_native_kernel(GrMulti m, float* __restrict__ part,
                                                                         float* __restrict__ ssg) {
#if STRATA_GR_BF16_TC_SM80
    __shared__ alignas(16) uint16_t xs_bf[8][BF_KC];
    __shared__ float red_b[8][BF_NB];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float p_acc[WARPS][8][16];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const FusedGrArgs& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) red_b[k][b] = ss_blk;
        const float xv = r * a.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < BF_NB; ++b) s += red_b[t][b];
        ssg[(size_t) t * BF_NKC + kc] = s;
    }

    if (inj) {
        if (m.a[0].w_inject == nullptr || warp >= HC) return;
        const int r = warp;
        const uint16_t* wr = m.a[0].w_inject + (size_t) r * D + (size_t) kc * BF_KC;
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = 0.0f;
        for (int b = 0; b < BF_NB; ++b) {
            const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                acc[k] = fmaf(wv, xv, acc[k]);
            }
        }
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float v = warp_sum(acc[k]);
            if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
        }
        return;
    }

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;   // 0..3
    const int ld_v = lane & 7;    // 0..7 (8 uint4 = 128 B = 64 BF16)
    constexpr int K_PER_WARP = BF_KC / WARPS;   // 64 BF16 per warp
    const int k_start = warp * K_PER_WARP;
    const uint16_t* w_kc = m.a[0].w_down + (size_t) kc * BF_KC + k_start;

    // Prologue: issue first 16-row tile uint4 loads
    uint4 pref[4];
    {
        const int r_base = rg * 64;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int r_base = rg * 64 + tile * 16;
        // Commit prefetched tile into bank-conflict-free s_w[warp]
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();

        // Software-pipeline next tile uint4 DRAM loads while MMA computes current tile
        if (tile < 3) {
            const int next_base = r_base + 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ko = 0; ko < K_PER_WARP; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 2 * tig]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 8 + 2 * tig]) : 0u;
            gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
        if (t0 < T) { p_acc[warp][t0][g] = acc[0]; p_acc[warp][t0][8 + g] = acc[2]; }
        if (t1 < T) { p_acc[warp][t1][g] = acc[1]; p_acc[warp][t1][8 + g] = acc[3]; }
        __syncthreads();

        for (int idx = t; idx < T * 16; idx += THREADS) {
            const int tk = idx >> 4;
            const int lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += p_acc[w][tk][lr];
            part[((size_t) tk * BF_NKC + kc) * PR + r_base + lr] = sum;
        }
        if (tile < 3) __syncthreads();
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_part_reduce_bf16_kernel(GrMulti m, const float* __restrict__ part,
                                                                      const float* __restrict__ ssg) {
    const int k = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float rs_s[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) ss += ssg[(size_t) k * BF_NKC + t * BF_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rs_s[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();

    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && m.a[k].w_inject == nullptr) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float pv = 0.0f;
#pragma unroll
            for (int j = 0; j < BF_CPS; ++j) pv += part[((size_t) k * BF_NKC + c * BF_CPS + j) * PR + r];
            sum = fmaf(rs_s[c], pv, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_bf16_tc_native_kernel(GrMulti m) {
#if STRATA_GR_BF16_TC_SM80
    __shared__ alignas(16) uint16_t lo_bf[8][LR];
    __shared__ float rsS[T][HC];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float g_out[T][HC][UPM_COLS];
    __shared__ float p1[HC][8][UPM_COLS];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;

    const int c = warp & 3;
    const int kh = warp >> 2;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    const int r_base = c * N + d0;
    const int r0 = r_base + g;
    const int r1 = r0 + 8;

    // Split LR into two 64-BF16-aligned warp chunks (e.g. 192+128 for LR=320, 128+128 for LR=256)
    constexpr int K_W0 = ((LR / 64 + 1) / 2) * 64;
    constexpr int K_W1 = LR - K_W0;
    const int k_warp = kh == 0 ? 0 : K_W0;
    const int k_len = kh == 0 ? K_W0 : K_W1;

    // Issue stage-0 weight DRAM loads BEFORE loading lo_bf into smem so DRAM & L2 overlap!
    uint4 pref[4];
    {
        const uint16_t* w_stg0 = m.a[0].w_up + (size_t) r_base * LR + k_warp;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_stg0 + (size_t) (ri * 4 + ld_r) * LR);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

    if (t < T * HC) {
        const int k = t / HC, sc = t - k * HC;
        rsS[k][sc] = m.a[k].rs[sc];
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
    }
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int stg = 0; stg < k_len; stg += 64) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (stg + 64 < k_len) {
            const uint16_t* w_next = m.a[0].w_up + (size_t) r_base * LR + (k_warp + stg + 64);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_next + (size_t) (ri * 4 + ld_r) * LR);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
#pragma unroll
        for (int ko = 0; ko < 64; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const int k = k_warp + stg + ko;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 2 * tig]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 8 + 2 * tig]) : 0u;
            gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
    }

    if (kh == 1) {
        if (t0 < T) { p1[c][t0][g] = acc[0]; p1[c][t0][8 + g] = acc[2]; }
        if (t1 < T) { p1[c][t1][g] = acc[1]; p1[c][t1][8 + g] = acc[3]; }
    }
    __syncthreads();

    if (kh == 0) {
        const int ts[2] = {t0, t1};
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int tk = ts[s];
            if (tk >= T) continue;
            const FusedGrArgs& a = m.a[tk];
            const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
            const float rs = rsS[tk][c];
            float rv0 = a.R[r0];
            if (a.apply) {
                rv0 = fmaf(a.bo_prev[d0 + g], gw, rv0);
                a.R_out[r0] = rv0;
            }
            g_out[tk][c][g] = (rv0 * a.w_norm[r0] * rs) * sigmoidf_(acc[s] + p1[c][tk][g]);

            float rv1 = a.R[r1];
            if (a.apply) {
                rv1 = fmaf(a.bo_prev[d0 + 8 + g], gw, rv1);
                a.R_out[r1] = rv1;
            }
            g_out[tk][c][8 + g] = (rv1 * a.w_norm[r1] * rs) * sigmoidf_(acc[2 + s] + p1[c][tk][8 + g]);
        }
    }
    __syncthreads();

    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[k][sc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr && m.a[0].q8_cnt != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE
#else
    (void) m;
#endif
}

static bool cur_dev_sm80_plus() {
#if defined(__HIPCC__)
    return false;
#else
    static int per_dev[64] = {};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int major = 0;
        const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = (ok && major >= 8) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}

static bool hc_bf16tc_native_on() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_HC_BF16TC");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    if (!env_on) return false;
    if (HC != 4 || WARPS != 8 || UPM_COLS != 16) return false;
    if ((N % 512) != 0 || (LR % 64) != 0 || LR < 128 || (BF_KC / WARPS) != 64) return false;
    if ((size_t) BF_NKC * (size_t) (PR + 1) > (size_t) D) return false;
    return cur_dev_sm80_plus();
#endif
}

template <int T>
static void launch_bf16tc_native_t(const GrMulti& m, float* part, float* ssg, cudaStream_t st,
                                   unsigned long long* stamp_buf, int stamp_i0) {
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    gr_down_bf16_tc_native_kernel<T><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, 0, st>>>(m, part, ssg);
    gr_part_reduce_bf16_kernel<T><<<T, THREADS, 0, st>>>(m, part, ssg);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_bf16_tc_native_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m);
}

static void launch_bf16tc_native(const GrMulti& m, float* xn_scratch, cudaStream_t st,
                                 unsigned long long* stamp_buf, int stamp_i0) {
    float* part = xn_scratch;
    float* ssg = xn_scratch + (size_t) m.T * BF_NKC * PR;
    strata::dispatch::kernel(strata::dispatch::kHc, 40, 0, N, LR, m.T);
    switch (m.T) {
        case 1: launch_bf16tc_native_t<1>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 2: launch_bf16tc_native_t<2>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 3: launch_bf16tc_native_t<3>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 4: launch_bf16tc_native_t<4>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 5: launch_bf16tc_native_t<5>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 6: launch_bf16tc_native_t<6>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 7: launch_bf16tc_native_t<7>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        default: launch_bf16tc_native_t<8>(m, part, ssg, st, stamp_buf, stamp_i0); break;
    }
}

// One read of at most kFusedGrMaxT tokens: the kernels below are built for that many (the instantiations, the shared
// memory, the by-value launch argument), whatever the window is.
static bool fused_gr_read_multi_slice(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                      unsigned long long* stamp_buf, int stamp_i0) {
    if (n_tok < 1 || n_tok > kFusedGrMaxT || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments\n");
        std::exit(1);
    }
    GrMulti m;
    for (int t = 0; t < n_tok; ++t) {
        m.a[t] = a[t];
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !((x.w_down && x.w_up) || (x.q8_down && x.q8_up)) || !x.lo || !x.rs || !x.mixed || (x.w_inject && !x.inject_out) ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm || x.q8_down != a[0].q8_down ||
            x.q8_up != a[0].q8_up || x.q8_inject != a[0].q8_inject) {
            std::fprintf(stderr, "fused_gr_read_multi: invalid arguments for token %d\n", t);
            std::exit(1);
        }
    }
    // S26 STRATA_QFUSE: every token needs its q8_1 destination; gr_up_q32_kernel / gr_up_q8_q32_kernel own whole 32-col
    // groups and need no atomic counter buffer (q8_cnt is only used when STRATA_QFUSE_HC_LOCAL=0 or STRATA_HC_REQ8)
    static const bool qfuse_hc_env = [] { const char* v = std::getenv("STRATA_QFUSE_HC"); return v != nullptr && std::atoi(v) != 0; }();
#if !STRATA_GR_FAST_BUILD
    const bool q32_no_cnt = qfuse_hc_local() && a[0].s_down == nullptr;
#else
    const bool q32_no_cnt = qfuse_hc_env && a[0].s_down == nullptr;
#endif
    bool q8 = a[0].q8_cnt != nullptr || q32_no_cnt;
    for (int t = 0; t < n_tok; ++t) q8 = q8 && a[t].q8_mixed != nullptr;
    if (!q8)
        for (int t = 0; t < n_tok; ++t) m.a[t].q8_mixed = nullptr;
    m.xn = xn_scratch;
    m.T = n_tok;
    cudaStream_t st = (cudaStream_t) stream;
    if (a[0].q8_down != nullptr && a[0].q8_up != nullptr) {   // inject: Q8_0 copy, or the BF16 rows
        launch_q8(m, xn_scratch, st, stamp_buf, stamp_i0);   // S23 experiment: STRATA_HC_Q8=1
        const cudaError_t eq = cudaGetLastError();
        if (eq != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi q8: %s\n", cudaGetErrorString(eq));
            std::exit(1);
        }
        return q8;
    }
    if (a[0].s_down == nullptr && a[0].s_up == nullptr &&
        a[0].w_down != nullptr && a[0].w_up != nullptr &&
        (((std::uintptr_t) a[0].w_down | (std::uintptr_t) a[0].w_up) & 15u) == 0u &&
        hc_bf16tc_native_on()) {
        if (a[0].q8_cnt == nullptr) {
            for (int t = 0; t < n_tok; ++t) m.a[t].q8_mixed = nullptr;
        }
        launch_bf16tc_native(m, xn_scratch, st, stamp_buf, stamp_i0);
        const cudaError_t eb = cudaGetLastError();
        if (eb != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi bf16tc: %s\n", cudaGetErrorString(eb));
            std::exit(1);
        }
        return q8 && a[0].q8_cnt != nullptr;
    }
    // the two-kernel read above (another summation order): STRATA_GR_V3=0 / 1, unset = gr_v3_default_on (a 12.0 card with > 13 GiB)
    static const int v3_env = [] { const char* v = std::getenv("STRATA_GR_V3"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    static int split3[64] = {};   // per device: 0 = not decided yet, 1 / 2 = column halves S, -1 = does not fit
    int dev3 = 0;
    cudaGetDevice(&dev3);
    const bool v3 = v3_env >= 0 ? v3_env == 1 : gr_v3_default_on(dev3);
    if (v3) {
        if (dev3 >= 0 && dev3 < 64 && split3[dev3] == 0) {
            int optin = 0;
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev3);
            const int limit = optin > 0 ? optin : 48 * 1024;
            const int need1 = (int) (kFusedGrMaxT * N * sizeof(float)), need6 = (int) (6 * N * sizeof(float)),
                      need5 = (int) (5 * N * sizeof(float)), need2 = need1 / 2;
            int split = -1;
            if (need1 <= limit &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, kFusedGrMaxT, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, need1) == cudaSuccess &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 6, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, need6) == cudaSuccess &&
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 5, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, need5) == cudaSuccess) {
                if (kFusedGrMaxT >= 8) {   // the exact 7- and 8-token instantiations (STRATA_GR_R2: rows per warp 1 / 2 / 4)
                    const int need7 = (int) (7 * N * sizeof(float)), need8 = (int) (8 * N * sizeof(float));
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 5, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need5);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 6, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need6);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 7, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, need7);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                    cudaFuncSetAttribute(gr_down_v3_kernel<1, 8, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, need8);
                }
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 1, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 3, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 5, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 6, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, 4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(gr_down_v3_kernel<1, kFusedGrMaxT, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                split = 1;
            } else if (need2 <= limit)
                // #375 (kenh0u): the S = 2 split (a 64 KB opt-in card: Turing) disagrees with itself in gr_parity
                // (graph replay vs direct call) - such a card keeps the default read until that split is fixed
                std::fprintf(stderr, "strata: STRATA_GR_V3=1 needs the two-half split on this card, which fails its "
                                     "checks (#375): the default read is used\n");
            cudaGetLastError();   // drop any error the attempts left behind
            split3[dev3] = split;
        }
    }
    const int split = v3 && dev3 >= 0 && dev3 < 64 && a[0].s_down == nullptr && a[0].s_up == nullptr ? split3[dev3] : -1;
    if (split > 0) {   // 2 kernels; scratch = partials + sums of squares
        float* part = xn_scratch;
        float* ssg = xn_scratch + (size_t) n_tok * HC * 2 * PR;   // room for S = 2
        strata::dispatch::kernel(strata::dispatch::kHc, 20 + split, 0, N, LR, n_tok);   // BW-MEASURE: the stream-split (v3) bf16 read; it declines Q8 weights (s_down set)
        const size_t sm = (size_t) n_tok * (N / split) * sizeof(float);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        const int pfm = g_v3_pf_force >= 0 ? g_v3_pf_force : v3_pf_mask();
        if (split == 2) gr_down_v3_kernel<2><<<dim3(LR / WARPS + 1, HC * 2), THREADS, sm, st>>>(m, part, ssg);
        else if ((pfm & 128) != 0 && n_tok >= 5 && gr_down_rb_dispatch_k<2>(n_tok, m, part, ssg, st)) {}
        else if ((pfm & 256) != 0 && gr_down_rb_dispatch_k<4>(n_tok, m, part, ssg, st)) {}
        else if (((pfm >> 4) & 3) == 1 && gr_down_r2_dispatch_k<2>(n_tok, m, part, ssg, st)) {}
        else if (((pfm >> 4) & 3) == 2 && gr_down_r2_dispatch_k<4>(n_tok, m, part, ssg, st)) {}
        else if ((pfm & 3) != 0 && gr_down_pf_dispatch(pfm & 3, n_tok, m, part, ssg, st)) {}
        else if (n_tok == 1) gr_down_v3_kernel<1, 1, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 2) gr_down_v3_kernel<1, 2, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 3) gr_down_v3_kernel<1, 3, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 4) gr_down_v3_kernel<1, 4, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 5 && gr_r2() == 2) gr_down_v3_kernel<1, 5, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 5) gr_down_v3_kernel<1, 5, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 6 && gr_r2() == 2) gr_down_v3_kernel<1, 6, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 6) gr_down_v3_kernel<1, 6, true><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 2) gr_down_v3_kernel<1, 7, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 4) gr_down_v3_kernel<1, 7, true, 4><<<dim3(LR / (WARPS * 4) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() == 1) gr_down_v3_kernel<1, 7, true, 1><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 2) gr_down_v3_kernel<1, 8, true, 2><<<dim3(LR / (WARPS * 2) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 4) gr_down_v3_kernel<1, 8, true, 4><<<dim3(LR / (WARPS * 4) + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() == 1) gr_down_v3_kernel<1, 8, true, 1><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        else gr_down_v3_kernel<1, kFusedGrMaxT, false><<<dim3(LR / WARPS + 1, HC), THREADS, sm, st>>>(m, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        if (split == 2) gr_up_v3_kernel<2><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (((pfm >> 2) & 3) != 0 && gr_up_pf_dispatch((pfm >> 2) & 3, n_tok, m, part, ssg, st)) {}
        else if (n_tok == 1) gr_up_v3_kernel<1, 1, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 2) gr_up_v3_kernel<1, 2, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 3) gr_up_v3_kernel<1, 3, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 4) gr_up_v3_kernel<1, 4, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 5) gr_up_v3_kernel<1, 5, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 6) gr_up_v3_kernel<1, 6, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 7 && kFusedGrMaxT >= 7 && gr_r2() > 0) gr_up_v3_kernel<1, 7, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else if (n_tok == 8 && kFusedGrMaxT >= 8 && gr_r2() > 0) gr_up_v3_kernel<1, 8, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        else gr_up_v3_kernel<1, kFusedGrMaxT, false><<<UPM_BLOCKS, THREADS, 0, st>>>(m, part, ssg);
        const cudaError_t e3 = cudaGetLastError();
        if (e3 != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi v3: %s\n", cudaGetErrorString(e3));
            std::exit(1);
        }
        return false;   // the v3 read: no q8_1 (the caller quantizes)
    }
#if defined(STRATA_HIP_GFX906)
    // gfx906, opt-in STRATA_GR_SPLIT=1: the latency-hidden norm/up (STRATA_GR_FAST) with the K-split down (~3% faster
    // per verify window).  Its fixed-order finish sums the K slices in another order than the single-token
    // fused_gr_read, so the multi-token read is then no longer bitwise equal to T single-token calls (gr_parity's
    // contract); off by default for that reason.
    static const bool split_on = std::getenv("STRATA_GR_SPLIT") && std::string(std::getenv("STRATA_GR_SPLIT")) == "1";
    if (split_on && a[0].s_down == nullptr) {   // its K-split down reads bf16 rows (not STRATA_HC_REQ8)
        const bool fast = gr_fast();
        if (fast) gr_norm_fast_kernel<<<n_tok, THREADS, 0, st>>>(m);
        else gr_norm_multi_kernel<<<n_tok, THREADS, 0, st>>>(m);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        gr_down_split_kernel<<<dim3(DOWN_BLOCKS + 1, GS_S), GS_WAVES * 64, (size_t) n_tok * GS_SL * sizeof(float), st>>>(
            m);
        gr_down_finish_kernel<<<(unsigned) ((n_tok * GS_ROWS + 255) / 256), 256, 0, st>>>(m);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
        if (fast) gr_up_fast_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
        else gr_up_multi_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return false;   // the gfx906 STRATA_GR_SPLIT read: no q8_1 (the caller quantizes), like the v3 path above
    }
#endif
    // the default read (STRATA_GR_V3 unset): v1, or the bitwise-equal v2 / v3 this card's check accepted
    launch_multi(m, fused_gr_variant(), st, stamp_buf, stamp_i0);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read_multi: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return q8;
}

// The multi read for a window of up to kFusedGrWideT tokens.  Up to kFusedGrMaxT tokens it is the read above untouched
// (the same kernels, the same bits).  A wider window (9..16 rows: the batch groups of a four-card split) is read in
// slices of at most kFusedGrMaxT tokens, in order on the stream.  Every token's outputs are strictly its own (no value
// crosses tokens), so the slices are bitwise the one wide read; the cost is the hyper-connection weights read once per
// slice.  The STRATA_QFUSE counters belong to token 0: each slice's first token carries them (the kernels zero them
// again for the next launch); the profile stamps are the first slice's.
void fused_gr_v3_pf(int mask) { g_v3_pf_force = mask; }
// The bench only: registers, spills, shared memory and resident blocks a multiprocessor of the v3 kernels (T = 4) on the current card, one line each.
void fused_gr_v3_print_resources() {
#if defined(__HIPCC__)
    std::printf("gr_v3 resources: not printed on HIP\n");
    return;
#else
    auto one = [](const char* name, const void* f, size_t dyn) {
        cudaFuncAttributes a;
        int blocks = 0;
        if (cudaFuncGetAttributes(&a, f) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, f, THREADS, dyn) == cudaSuccess)
            std::printf("gr_v3 %-22s regs %3d  local %4zu B  static smem %5zu B  dyn smem %6zu B  blocks/SM %d\n", name, a.numRegs, a.localSizeBytes,
                        a.sharedSizeBytes, dyn, blocks);
        else {
            cudaGetLastError();
            std::printf("gr_v3 %-22s (no attributes)\n", name);
        }
    };
    const size_t sm4 = (size_t) 4 * N * sizeof(float);
    one("down T4 plain", (const void*) gr_down_v3_kernel<1, 4, true, 1, 0>, sm4);
    one("down T4 pf1 (batched)", (const void*) gr_down_v3_kernel<1, 4, true, 1, 1>, sm4);
    one("down T4 pf2 (weights)", (const void*) gr_down_v3_kernel<1, 4, true, 1, 2>, sm4);
    one("down T4 pf3", (const void*) gr_down_v3_kernel<1, 4, true, 1, 3>, sm4);
    one("up T4 plain", (const void*) gr_up_v3_kernel<1, 4, true, 0>, 0);
    one("up T4 pf1 (batched)", (const void*) gr_up_v3_kernel<1, 4, true, 1>, 0);
    one("up T4 pf2 (weights)", (const void*) gr_up_v3_kernel<1, 4, true, 2>, 0);
    one("up T4 pf3", (const void*) gr_up_v3_kernel<1, 4, true, 3>, 0);
#endif
}
bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0) {
    if (n_tok <= kFusedGrMaxT) return fused_gr_read_multi_slice(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
    if (n_tok > kFusedGrWideT || a == nullptr || xn_scratch == nullptr) {
        std::fprintf(stderr, "fused_gr_read_multi: invalid arguments (%d tokens)\n", n_tok);
        std::exit(1);
    }
    bool q8 = false;
    for (int c0 = 0; c0 < n_tok; c0 += kFusedGrMaxT) {
        const int ct = n_tok - c0 < kFusedGrMaxT ? n_tok - c0 : kFusedGrMaxT;
        FusedGrArgs s[kFusedGrMaxT];
        for (int k = 0; k < ct; ++k) s[k] = a[c0 + k];
        s[0].q8_cnt = a[0].q8_cnt;
        q8 = fused_gr_read_multi_slice(s, ct, xn_scratch + (size_t) c0 * D, stream, c0 == 0 ? stamp_buf : nullptr, stamp_i0);
    }
    return q8;
}

// STRATA_HC_Q8 on a bf16 pack: one warp a Q8_0 block, ggml's reference rounding (d = amax / 127 as fp16, q = round(x * (1 / d)))
__global__ void __launch_bounds__(256) gr_quantize_q8_0_kernel(const uint16_t* __restrict__ w, uint8_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const float v = __uint_as_float((uint32_t) w[b * 32 + lane] << 16);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
    uint8_t* o = out + b * 34;
    if (lane == 0) {
        const unsigned short h = __half_as_ushort(__float2half_rn(d));
        o[0] = (uint8_t) (h & 255u);
        o[1] = (uint8_t) (h >> 8);
    }
    o[2 + lane] = (uint8_t) (int8_t) lrintf(roundf(v * id));
}

__global__ void __launch_bounds__(256) gr_dequant_q8_0_kernel(const uint8_t* __restrict__ q8, uint16_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = q8 + b * 34;
    const float d = __half2float(__ushort_as_half((unsigned short) (p[0] | (p[1] << 8))));
    out[b * 32 + lane] = bf16_from_f32(d * (float) (int8_t) p[2 + lane]);
}

__global__ void __launch_bounds__(256) gr_dequant_q8_0_packed_kernel(const uint8_t* __restrict__ q8, uint16_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const int8_t* qs = reinterpret_cast<const int8_t*>(q8);
    const uint16_t* ds = reinterpret_cast<const uint16_t*>(q8 + nb * 32);
    const float d = __half2float(__ushort_as_half(ds[b]));
    out[b * 32 + lane] = bf16_from_f32(d * (float) qs[b * 32 + lane]);
}

__global__ void __launch_bounds__(256) gr_pack_q8_0_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = src + b * 34;
    reinterpret_cast<int8_t*>(dst)[b * 32 + lane] = (int8_t) p[2 + lane];
    if (lane == 0) reinterpret_cast<uint16_t*>(dst + nb * 32)[b] = (uint16_t) (p[0] | (p[1] << 8));
}

#if !defined(__HIPCC__)
__global__ void __launch_bounds__(256) gr_pack_up_q8_0_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    const int c = (int) blockIdx.y, t16 = (int) blockIdx.x, tid = (int) threadIdx.x;
    const int tile_idx = c * (N / 16) + t16;
    const size_t tile_byte_off = (size_t) tile_idx * (16 * LR);
    int8_t* dst_qs = reinterpret_cast<int8_t*>(dst);
    for (int idx = tid; idx < 320; idx += 256) {
        const int b = idx >> 5, l32 = idx & 31, dd = l32 >> 1, h2 = l32 & 1;
        const int row = c * N + t16 * 16 + dd;
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(src + ((size_t) row * 10 + b) * 34 + 2 + h2 * 16);
        const int4 v = make_int4(
            (int) ((uint32_t) hp[0] | ((uint32_t) hp[1] << 16)),
            (int) ((uint32_t) hp[2] | ((uint32_t) hp[3] << 16)),
            (int) ((uint32_t) hp[4] | ((uint32_t) hp[5] << 16)),
            (int) ((uint32_t) hp[6] | ((uint32_t) hp[7] << 16)));
        *reinterpret_cast<int4*>(dst_qs + tile_byte_off + (size_t) idx * 16) = v;
    }
    uint16_t* dst_ds = reinterpret_cast<uint16_t*>(dst_qs + (size_t) D * LR);
    if (tid < 160) {
        const int b = tid >> 4, dd = tid & 15, row = c * N + t16 * 16 + dd;
        const uint8_t* bp = src + ((size_t) row * 10 + b) * 34;
        dst_ds[(size_t) tile_idx * 160 + (size_t) b * 16 + dd] = (uint16_t) (bp[0] | (bp[1] << 8));
    }
}

__global__ void __launch_bounds__(256) gr_dequant_q8_0_up_tiled_kernel(const uint8_t* __restrict__ q8, uint16_t* __restrict__ out) {
    const int t16 = (int) blockIdx.x, c = (int) blockIdx.y, tid = (int) threadIdx.x;
    const int tile_idx = c * (N / 16) + t16;
    const int8_t* tile_qs = reinterpret_cast<const int8_t*>(q8) + (size_t) tile_idx * (16 * LR);
    const uint16_t* ds_tile = reinterpret_cast<const uint16_t*>(q8 + (size_t) D * LR) + (size_t) tile_idx * 160;
    for (int idx = tid; idx < 5120; idx += 256) {
        const int b = idx >> 9, rem = idx & 511, dd = rem >> 5, col_b = rem & 31;
        const int row = c * N + t16 * 16 + dd;
        const float d = __half2float(__ushort_as_half(ds_tile[b * 16 + dd]));
        out[(size_t) row * LR + b * 32 + col_b] = bf16_from_f32(d * (float) tile_qs[idx]);
    }
}
#endif

void fused_gr_dequant_q8_0(const uint8_t* q8, uint16_t* bf16, int64_t n_blocks, void* stream) {
#if !defined(__HIPCC__)
    if (hc_q8_is_up_tiled_ptr(q8) && n_blocks == (int64_t) D * (LR / 32)) {
        gr_dequant_q8_0_up_tiled_kernel<<<dim3(N / 16, HC), 256, 0, (cudaStream_t) stream>>>(q8, bf16);
        return;
    }
#endif
    if (hc_q8_is_packed_ptr(q8)) {
        gr_dequant_q8_0_packed_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
    } else {
        gr_dequant_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
    }
}

void fused_gr_quantize_q8_0(const uint16_t* bf16, uint8_t* out, int64_t n_blocks, void* stream) {
    gr_quantize_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(bf16, out, n_blocks);
}

void fused_gr_pack_q8_0(uint8_t* q8, int64_t n_blocks, void* stream) {
    if (!q8 || n_blocks <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    uint8_t* tmp = nullptr;
    const size_t bytes = (size_t) n_blocks * 34;
    if (cudaMalloc(&tmp, bytes) != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_pack_q8_0: cudaMalloc(%zu) failed\n", bytes);
        std::exit(1);
    }
    gr_pack_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, st>>>(q8, tmp, n_blocks);
    cudaMemcpyAsync(q8, tmp, bytes, cudaMemcpyDeviceToDevice, st);
    cudaStreamSynchronize(st);
    cudaFree(tmp);
    hc_q8_register(q8);
}

void fused_gr_pack_up_q8_0(uint8_t* q8, int64_t n_out, int64_t n_in, void* stream) {
    if (!q8 || n_out <= 0 || n_in <= 0 || n_in % 32 != 0) return;
#if !defined(__HIPCC__)
    if (n_out == D && n_in == LR && N == 2560 && HC == 4 && hc_q8_up_tile_on()) {
        cudaStream_t st = (cudaStream_t) stream;
        uint8_t* tmp = nullptr;
        const size_t bytes = (size_t) (n_out * (n_in / 32)) * 34;
        if (cudaMalloc(&tmp, bytes) != cudaSuccess) {
            std::fprintf(stderr, "fused_gr_pack_up_q8_0: cudaMalloc(%zu) failed\n", bytes);
            std::exit(1);
        }
        gr_pack_up_q8_0_kernel<<<dim3(N / 16, HC), 256, 0, st>>>(q8, tmp);
        cudaMemcpyAsync(q8, tmp, bytes, cudaMemcpyDeviceToDevice, st);
        cudaStreamSynchronize(st);
        cudaFree(tmp);
        hc_q8_up_register(q8);
        return;
    }
#endif
    fused_gr_pack_q8_0(q8, n_out * (n_in / 32), stream);
}

void fused_gr_unregister_q8_0(const void* q8) { hc_q8_unregister(q8); }

void fused_gr_set_q8_packed(int on) { g_hc_q8_packed_force = on; }

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return n_embd == N && hc == HC && hc_lr == LR;
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    if (!a.R || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out)) {
        std::fprintf(stderr, "fused_gr_read: invalid arguments\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    constexpr size_t down_smem = kDownDynXn ? (size_t) D * 4 : 0;
    if (kDownDynXn) {
        static bool done[64] = {};   // the attribute belongs to each device, not the process (a layer split runs this on several cards)
        set_attr_once_per_device(done, [] {
            cudaFuncSetAttribute(gr_down_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) down_smem);
            cudaFuncSetAttribute(gr_down_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) down_smem);
        });
    }
    if (a.s_down != nullptr) {   // STRATA_HC_REQ8
        gr_down_kernel<true><<<DOWN_BLOCKS + 1, THREADS, down_smem, st>>>(a);
        gr_up_kernel<true><<<UP_BLOCKS, THREADS, 0, st>>>(a);
    } else {
        gr_down_kernel<<<DOWN_BLOCKS + 1, THREADS, down_smem, st>>>(a);
        gr_up_kernel<<<UP_BLOCKS, THREADS, 0, st>>>(a);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}


namespace {

/// The plain read, split, staged and (for one token) the single-token read on random bf16 weights and random inputs,
/// 1..8 tokens, with and without the pending write; every output of split and staged compared with the plain read's
/// bit for bit (and the plain read's with the single-token read's).  `why[v]` gets the first difference of variant
/// v; false if the check itself could not run.
bool fused_gr_selftest(bool ok_variant[4], std::string why[4]) {
    constexpr int TM = kFusedGrMaxT;
    constexpr int NV = 4;                             // sets: 0 = plain, 1 = split, 2 = staged, 3 = single-token
    std::mt19937 rng(20260930u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_R((size_t) TM * D), h_bo((size_t) TM * N), h_ip((size_t) TM * HC);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);
    for (int v = 0; v < 4; ++v) { ok_variant[v] = v == 1; why[v].clear(); }

    const size_t n_set = (size_t) TM * (D + D + LR + HC + HC + N);   // R_out, xn, lo, rs, inject, mixed (floats)
    const size_t bytes = h_down.size() * 2 + h_up.size() * 2 + h_inj.size() * 2 +
                         (h_norm.size() + h_R.size() + h_bo.size() + h_ip.size() + NV * n_set) * 4 + 32 * 256;
    uint8_t* base = nullptr;
    if (cudaMalloc((void**) &base, bytes) != cudaSuccess) {
        cudaGetLastError();
        why[0] = "no room for the check (" + std::to_string(bytes >> 20) + " MiB)";
        return false;
    }
    size_t off = 0;
    auto take = [&](size_t b) { void* p = base + off; off += (b + 255) / 256 * 256; return p; };
    uint16_t* d_down = (uint16_t*) take(h_down.size() * 2);
    uint16_t* d_up = (uint16_t*) take(h_up.size() * 2);
    uint16_t* d_inj = (uint16_t*) take(h_inj.size() * 2);
    float* d_norm = (float*) take(h_norm.size() * 4);
    float* d_R = (float*) take(h_R.size() * 4);
    float* d_bo = (float*) take(h_bo.size() * 4);
    float* d_ip = (float*) take(h_ip.size() * 4);
    struct Set { float *R_out, *xn, *lo, *rs, *inj, *mixed; } set[NV];
    for (Set& x : set) {
        x.R_out = (float*) take((size_t) TM * D * 4); x.xn = (float*) take((size_t) TM * D * 4);
        x.lo = (float*) take((size_t) TM * LR * 4); x.rs = (float*) take((size_t) TM * HC * 4);
        x.inj = (float*) take((size_t) TM * HC * 4); x.mixed = (float*) take((size_t) TM * N * 4);
    }
    cudaStream_t st = nullptr;
    bool ok = off <= bytes && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
              cudaMemcpyAsync(d_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_R, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess;
    if (!ok) why[0] = "setting up the check failed";
    std::vector<float> h1, h2;
    // true when equal; false with the first difference in `w` (or a read-back failure in `ok`)
    auto same = [&](const float* d1, const float* d2, size_t n, const char* what, int T, int apply, std::string& w) {
        h1.resize(n);
        h2.resize(n);
        if (cudaMemcpyAsync(h1.data(), d1, n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(h2.data(), d2, n * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            why[0] = "reading back the check failed";
            ok = false;
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t u1, u2;
            std::memcpy(&u1, &h1[i], 4);
            std::memcpy(&u2, &h2[i], 4);
            if (u1 != u2) {
                char buf[192];
                std::snprintf(buf, sizeof buf, "%s differs for %d token(s)%s at %zu (%08x, not %08x)", what, T,
                              apply ? " with the pending write" : "", i, u2, u1);
                w = buf;
                return false;
            }
        }
        return true;
    };
    auto all_same = [&](const Set& s1, const Set& s2, int T, int apply, std::string& w) {
        return same(s1.lo, s2.lo, (size_t) T * LR, "lo", T, apply, w) &&
               same(s1.rs, s2.rs, (size_t) T * HC, "rs", T, apply, w) &&
               same(s1.inj, s2.inj, (size_t) T * HC, "inject", T, apply, w) &&
               same(s1.mixed, s2.mixed, (size_t) T * N, "mixed", T, apply, w) &&
               same(s1.R_out, s2.R_out, (size_t) T * D, "R", T, apply, w);
    };
    ok_variant[2] = ok_variant[3] = ok;
    bool single_ok = ok;
    for (int apply = 0; apply < 2 && ok; ++apply) {
        for (int T = 1; T <= TM && ok; ++T) {
            FusedGrArgs a[NV][TM];
            for (int v = 0; v < NV; ++v) {
                const size_t span = (size_t) ((uint8_t*) (set[v].mixed + (size_t) TM * N) - (uint8_t*) set[v].R_out);
                ok = ok && cudaMemsetAsync(set[v].R_out, 0xFF, span, st) == cudaSuccess;   // the whole set
                for (int k = 0; k < T; ++k) {
                    FusedGrArgs& x = a[v][k];
                    x.R = d_R + (size_t) k * D; x.R_out = set[v].R_out + (size_t) k * D; x.apply = apply != 0;
                    x.bo_prev = d_bo + (size_t) k * N; x.inj_prev = d_ip + (size_t) k * HC;
                    x.w_norm = d_norm; x.w_down = d_down; x.w_up = d_up; x.w_inject = d_inj; x.eps = 1e-6f;
                    x.lo = set[v].lo + (size_t) k * LR; x.rs = set[v].rs + (size_t) k * HC;
                    x.inject_out = set[v].inj + (size_t) k * HC; x.mixed = set[v].mixed + (size_t) k * N;
                }
            }
            for (int v = 0; v < 3; ++v) {
                GrMulti m;
                for (int k = 0; k < T; ++k) m.a[k] = a[v][k];
                m.xn = set[v].xn;
                m.T = T;
                launch_multi(m, v + 1, st, nullptr, 0);
            }
            if (T == 1) fused_gr_read(a[3][0], st);
            if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                why[0] = "a kernel of the check failed";
                ok = false;
                break;
            }
            if (ok_variant[2] && !all_same(set[0], set[1], T, apply, why[2])) ok_variant[2] = false;
            if (ok && ok_variant[3] && !all_same(set[0], set[2], T, apply, why[3])) ok_variant[3] = false;
            if (ok && T == 1 && single_ok && !all_same(set[3], set[0], T, apply, why[1])) single_ok = false;
        }
    }
    if (!single_ok && ok) {                            // the plain read itself disagrees with the single-token read
        why[2] = why[3] = "the plain read differs from the single-token read: " + why[1];
        ok_variant[2] = ok_variant[3] = false;
    }
    if (st != nullptr) {
        cudaStreamSynchronize(st);
        cudaStreamDestroy(st);
    }
    cudaFree(base);
    cudaGetLastError();
    if (!ok) ok_variant[2] = ok_variant[3] = false;
    return ok;
}

}  // namespace

int fused_gr_variant() {
    int dev = 0;
    cudaGetDevice(&dev);
    const int v = dev >= 0 && dev < 64 ? g_variant[dev].load() : 0;
    if (v > 0) return v;
    // not checked on this card: the plain read, unless STRATA_HC_SPLIT names a variant (a test such as gr_parity)
    const char* e = std::getenv("STRATA_HC_SPLIT");
    return e != nullptr && (e[0] == '1' || e[0] == '2') ? env_variant() : kHcPlain;
}

void fused_gr_check() {
    int dev = 0;
    cudaGetDevice(&dev);
    (void) gr_v3_default_on(dev);     // decided here, before any graph capture asks
    (void) gr_q8_v4_default_on(dev);  // decided here, before any graph capture asks
    if (dev < 0 || dev >= 64 || g_variant[dev].load() > 0) return;
    const int want = env_variant();
    if (want == kHcPlain) {
        g_variant[dev].store(kHcPlain);
        std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as the plain one (STRATA_HC_SPLIT=0)\n",
                     dev);
        return;
    }
    bool okv[4];
    std::string why[4];
    const bool ran = fused_gr_selftest(okv, why);
    int use = kHcPlain;
    if (want >= kHcStaged && okv[kHcStaged]) use = kHcStaged;
    else if (okv[kHcSplit]) use = kHcSplit;
    g_variant[dev].store(use);
    if (!ran)
        std::fprintf(stderr, "strata hc: CUDA%d: the check of split/staged could not run (%s)\n", dev, why[0].c_str());
    static const char* const name[4] = {"", "plain", "split", "staged"};
    for (int v = kHcStaged; v >= kHcSplit; --v)
        if (v <= want && !okv[v] && ran)
            std::fprintf(stderr, "strata hc: CUDA%d: the %s read differs from the plain read on this card - not used: "
                                 "%s\n", dev, name[v], why[v].c_str());
    static const char* const what[4] = {
        "", "the plain read (the norm per token, the down projection on 41 blocks)",
        "split (the norm per token and stream, then the plain read's down projection)",
        "staged (the norm per token and stream, the down projection's activations staged ahead by cp.async)"};
    std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as %s%s\n", dev, what[use],
                 use >= kHcSplit ? "; checked bit for bit against the plain read on this card (STRATA_HC_SPLIT=1 or 0 "
                                   "for the earlier ones)" : "");
}


namespace {
__global__ void hc_q8_bf16_kernel(const int8_t* __restrict__ q, const float* __restrict__ sc, uint16_t* __restrict__ out,
                                  long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = sc[i / 32] * (float) q[i];
    uint32_t b = __float_as_uint(v);
    b += 0x7fffu + ((b >> 16) & 1u);                  // round to nearest even (the values are finite)
    out[i] = (uint16_t) (b >> 16);
}
}  // namespace

void hc_q8_to_bf16(const void* codes, const float* scales, uint16_t* out, long long n, void* stream) {
    hc_q8_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const int8_t*) codes, scales, out, n);
}

// ================================== the read as ONE persistent kernel (opt-in STRATA_HC_PERSIST=1, CUDA + HIP) ==============
// 80 blocks that must all be resident (a start-up run per T decides; larger T keep the default read) and two grid
// barriers on an atomic counter.  Block b: (A) stages R' * w_norm for columns [128 b, 128 b + 128) (one stream) and writes
// that slice's sum of squares and the UNSCALED partial dots of the 320 down + 4 inject rows (the v3 identity
// w . xn = sum_c rs[c] (w[:, c] . x'[c])); barrier; (B) rs per stream, then rows (k, r) = b + 80 j reduced to lo / inject;
// barrier; (C) the up projection read straight from VRAM, a thread pair per row, the epilogue as gr_up_kernel.
// ANOTHER SUMMATION ORDER than the default read (not bitwise; the init check bounds the difference).  Only the verifier's hyper-connection reads use it: they run on one stream per card (both pipeline
// verifiers share it), so two of these kernels never wait on each other; the drafter's reads keep the default kernels.
#if defined(__HIPCC__) || defined(__CUDACC__)
namespace {
namespace hcp {
// CUDA spells the shuffle with an explicit mask; HIP without.  One helper so the kernel body below stays portable.
template <typename T>
__device__ __forceinline__ T shfl_xor_persist(T v, int mask) {
#if defined(__HIPCC__)
    return __shfl_xor(v, mask);
#else
    return __shfl_xor_sync(0xffffffffu, v, mask);
#endif
}
// Measured on gfx1030 (bench/results/2026-10-12-hc-persist-gfx1030): the gain over the three-kernel read is (1) the down
// projection split by column slices over all 80 blocks (the default read runs 41 blocks staging the activations through
// LDS) and (2) one launch with two grid barriers instead of three launches and the gaps between them.  Prefetching the
// up weights (into registers or by touching them into L2 / Infinity Cache) and the epilogue inputs measured no gain on
// gfx1030 and is gone: the 13 MB are read once from VRAM whichever way.
constexpr int NB = N / 32, SL = D / NB, SPS = N / SL, UPC = N / NB, NR = LR + HC;   // 80 blocks for Flash-Next: 32 up columns a block
static_assert(UPC * HC * 2 == THREADS, "a thread pair per up row");
struct PArgs {
    FusedGrArgs a[kFusedGrMaxT];
    float* part;        // [T][NR][NB]
    float* ssp;         // [T][NB]
    unsigned* bar;      // [0] count, [32] generation, [48] abort (a barrier that timed out)
    unsigned long long timeout_ticks;   // s_memrealtime ticks (100 MHz) a barrier waits before it aborts the read
    double* partd;      // STRATA_HC_PERSIST=3 (a reference only): the partial dots and sums of squares in double
    double* sspd;
};
// Returns false when the read was aborted: a block waited longer than `ticks` (the 80 blocks were not all resident - the
// start-up check finds that out by running every T with a short timeout) or another block aborted.  Then every block
// leaves the kernel; the outputs are not written completely and bar[48] stays set until the host clears the words.
__device__ __forceinline__ bool grid_sync(unsigned* bar, unsigned long long ticks) {
#if defined(__GFX11__) || defined(__GFX12__)
    // gfx11 and gfx12 have no s_memrealtime (clang: "needs target feature s-memrealtime"), so no barrier clock: this read is not
    // offered there (fused_gr_persist_init refuses it; an R9700 measured it neutral to 1% slower in #2226), and a launch that gets
    // here anyway aborts at once instead of waiting for a barrier it cannot time.
    (void) ticks;
    if (threadIdx.x == 0) __hip_atomic_store(&bar[48], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return false;
#elif defined(__CUDACC__)
    // CUDA: the same generation barrier.  clock64() counts SM clocks (~2 GHz), so the tick constants below are scaled;
    // the timeout turns a card that cannot hold all NB blocks resident into a wrong-but-slow read rather than a hang.
    __shared__ int s_abort;
    volatile unsigned* vb = bar;
    __syncthreads();
    if (threadIdx.x == 0) {
        int ab = 0;
        const unsigned gen = vb[32];
        __threadfence();
        const unsigned arrived = atomicAdd(&bar[0], 1u);
        if (arrived == NB - 1) {
            atomicExch(&bar[0], 0u);
            __threadfence();
            atomicAdd(&bar[32], 1u);
        } else {
            const long long t0 = clock64();
            while (vb[32] == gen) {
                if (vb[48] != 0u) { ab = 1; break; }
                if (clock64() - t0 > (long long) ticks) { atomicExch(&bar[48], 1u); ab = 1; break; }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                __nanosleep(64);   // (sm_60 has no nanosleep: the barrier spins)
#endif
            }
        }
        if (vb[48] != 0u) ab = 1;
        s_abort = ab;
    }
    __syncthreads();
    __threadfence();
    return s_abort == 0;
#else
    __shared__ int s_abort;
    __syncthreads();
    if (threadIdx.x == 0) {
        int ab = 0;
        const unsigned gen = __hip_atomic_load(&bar[32], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __threadfence();
        const unsigned arrived = __hip_atomic_fetch_add(&bar[0], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (arrived == NB - 1) {
            __hip_atomic_store(&bar[0], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_fetch_add(&bar[32], 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            const unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
            while (__hip_atomic_load(&bar[32], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == gen) {
                if (__hip_atomic_load(&bar[48], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) { ab = 1; break; }
                if (__builtin_amdgcn_s_memrealtime() - t0 > ticks) {
                    __hip_atomic_store(&bar[48], 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    ab = 1;
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
        if (__hip_atomic_load(&bar[48], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0u) ab = 1;
        s_abort = ab;
    }
    __syncthreads();
    __threadfence();
    return s_abort == 0;
#endif
}
// STRATA_HC_PERSIST=3 (a reference only, slow): every dot and sum accumulated in double
__device__ __forceinline__ double dot8d(const uint4 w, const float* x) {
    double acc = 0.0;
    const unsigned u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        acc += (double) __uint_as_float(u[q] << 16) * (double) x[2 * q];
        acc += (double) __uint_as_float(u[q] & 0xffff0000u) * (double) x[2 * q + 1];
    }
    return acc;
}
template <int T, bool DP = false>
__global__ void __launch_bounds__(THREADS) persist_kernel(PArgs f) {
    using A = typename std::conditional<DP, double, float>::type;
    __shared__ __align__(16) float xs[T][SL];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float s_rs[T][HC];
    __shared__ float g[T][HC][UPC];
    const int tid = threadIdx.x, lane = tid & 31, b = blockIdx.x;
    const FusedGrArgs& a0 = f.a[0];
    // (A) block b: columns [128 b, 128 b + 128) of D (one stream): R' * w_norm into LDS, the slice's sum of squares, and
    // the UNSCALED partial dots of the 320 down + 4 inject rows (w . xn = sum_c rs[c] (w[:, c] . x'[c]))
    const int c_b = b / SPS, col0 = b * SL;
    if (tid < T * (SL / 4)) {
        const int k = tid / (SL / 4), o4 = tid - k * (SL / 4);
        const FusedGrArgs& a = f.a[k];
        const int i = col0 + o4 * 4, d = i - c_b * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c_b] / (float) HC);
            const float4 bo = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(bo.x, gw, r.x); r.y = fmaf(bo.y, gw, r.y); r.z = fmaf(bo.z, gw, r.z); r.w = fmaf(bo.w, gw, r.w);
        }
        const float4 gn = *reinterpret_cast<const float4*>(a.w_norm + i);
        if constexpr (DP) {
            double ss = (double) r.x * r.x + (double) r.y * r.y + (double) r.z * r.z + (double) r.w * r.w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += shfl_xor_persist(ss, o);
            if (lane == 0) f.sspd[k * NB + b] = ss;
        } else {
            const float ss = warp_sum(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);   // warp k = token k
            if (lane == 0) f.ssp[k * NB + b] = ss;
        }
        *reinterpret_cast<float4*>(&xs[k][o4 * 4]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
    }
    __syncthreads();
    const int hw = tid >> 4, hl = tid & 15;
    const bool inj = a0.w_inject != nullptr;
    const int nrows = inj ? NR : LR;
#pragma unroll 3
    for (int r = hw; r < nrows; r += 16) {
        const uint16_t* wrow = r < LR ? a0.w_down + (size_t) r * D : a0.w_inject + (size_t) (r - LR) * D;
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(wrow + col0) + hl);
        A acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            A v;
            if constexpr (DP) v = dot8d(w, &xs[k][hl * 8]); else v = dot8(w, &xs[k][hl * 8]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += shfl_xor_persist(v, o);
            acc[k] = v;
        }
#pragma unroll
        for (int k = 0; k < T; ++k)
            if (hl == k) {
                if constexpr (DP) f.partd[((size_t) k * NR + r) * NB + b] = acc[k];
                else f.part[((size_t) k * NR + r) * NB + b] = (float) acc[k];
            }
    }
    if (!grid_sync(f.bar, f.timeout_ticks)) return;
    // (B) rs per stream (every block), then rows (k, r) = b + 80 j reduced to lo / inject by the blocks in turn
    if (tid < T * HC) {
        const int k = tid / HC, c = tid - k * HC;
        float rr;
        if constexpr (DP) {
            double sd = 0.0;
            for (int j = 0; j < SPS; ++j) sd += f.sspd[k * NB + c * SPS + j];
            rr = (float) (1.0 / sqrt(sd / (double) N + (double) f.a[k].eps));
        } else {
            float s = 0.0f;
            for (int j = 0; j < SPS; ++j) s += f.ssp[k * NB + c * SPS + j];
            rr = rsqrtf(s / (float) N + f.a[k].eps);
        }
        s_rs[k][c] = rr;
        if (b == 0) f.a[k].rs[c] = rr;
    }
    __syncthreads();
    for (int idx = b + NB * tid; idx < T * nrows; idx += NB * THREADS) {
        const int k = idx / nrows, r = idx - k * nrows;
        A sum = 0;
        if constexpr (DP) {
            const double* p1 = f.partd + ((size_t) k * NR + r) * NB;
            for (int c = 0; c < HC; ++c) {
                double p = 0.0;
                for (int j = 0; j < SPS; ++j) p += p1[c * SPS + j];
                sum += (double) s_rs[k][c] * p;
            }
        } else {
            const float4* p4 = reinterpret_cast<const float4*>(f.part + ((size_t) k * NR + r) * NB);
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < SPS / 4; ++j) {
                    const float4 v = p4[c * (SPS / 4) + j];
                    p += (v.x + v.y) + (v.z + v.w);
                }
                sum = fmaf(s_rs[k][c], p, sum);
            }
        }
        if (r < LR) {
            const A x = sum / (A) HC;
            f.a[k].lo[r] = (float) (x / ((A) 1 + (DP ? (A) exp((double) -x) : (A) __expf((float) -x))));
        } else {
            f.a[k].inject_out[r - LR] = (float) sum;
        }
    }
    if (!grid_sync(f.bar, f.timeout_ticks)) return;
    for (int idx = tid; idx < T * LR; idx += THREADS) {
        const int k = idx / LR, r = idx - k * LR;
        lo[k][r] = f.a[k].lo[r];
    }
    __syncthreads();
    // (C) the up projection, a thread pair per row (block b: columns 32 b .. 32 b + 31 of all four streams), then the
    // epilogue as gr_up_kernel
    {
        const int d0 = b * UPC;
        const int ur = tid >> 1, uh = tid & 1, uc = ur / UPC, udd = ur - uc * UPC, ui = uc * N + d0 + udd;
        const uint4* w4u = reinterpret_cast<const uint4*>(a0.w_up + (size_t) ui * LR) + uh * 20;
        A v[T];
#pragma unroll
        for (int k = 0; k < T; ++k) v[k] = 0;
#pragma unroll 1
        for (int j0 = 0; j0 < 20; j0 += 5) {   // five chunks a batch (all twenty at once costs registers)
            uint4 w[5];
#pragma unroll
            for (int q = 0; q < 5; ++q) w[q] = __ldg(w4u + j0 + q);
#pragma unroll
            for (int q = 0; q < 5; ++q)
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    if constexpr (DP) v[k] += dot8d(w[q], &lo[k][uh * 160] + (j0 + q) * 8);
                    else v[k] += dot8(w[q], &lo[k][uh * 160] + (j0 + q) * 8);
                }
        }
        float acc[T];
#pragma unroll
        for (int k = 0; k < T; ++k) acc[k] = (float) (v[k] + shfl_xor_persist(v[k], 1));
        if (uh == 0) {
            const float wn = a0.w_norm[ui];
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const FusedGrArgs& a = f.a[k];
                float rv = a.R[ui];
                if (a.apply) {
                    rv = fmaf(a.bo_prev[d0 + udd], 2.0f * sigmoidf_(a.inj_prev[uc] / (float) HC), rv);
                    a.R_out[ui] = rv;
                }
                g[k][uc][udd] = rv * wn * s_rs[k][uc] * sigmoidf_(acc[k]);
            }
        }
    }
    __syncthreads();
    // Phase 3B: fused register q8_1 quantizer (32 columns per block = exact 1 GrQ81 block per token warp, 0 atomics!)
    const int warp = tid >> 5;
    if (warp < T) {
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[warp][c][lane];
        const float xi = s / (float) HC;
        f.a[warp].mixed[b * UPC + lane] = xi;
        if constexpr (!DP) {
            if (f.a[warp].q8_mixed != nullptr) {
                float amax = fabsf(xi), sum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, shfl_xor_persist(amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += shfl_xor_persist(sum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(xi, d, amax);
                GrQ81* y = reinterpret_cast<GrQ81*>(f.a[warp].q8_mixed) + b;
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, sum);
            }
        }
    }
}
struct DevState {
    float* part = nullptr;
    float* ssp = nullptr;
    double* partd = nullptr;
    double* sspd = nullptr;
    unsigned* bar = nullptr;
    int max_t = 0;      // 0: off on this card
    bool tried = false;
};
DevState g_dev[64];
using KFn = void (*)(PArgs);
template <bool DP>
KFn kernel_t(int T) {
    switch (T) {
        case 1: return persist_kernel<1, DP>;
        case 2: return persist_kernel<2, DP>;
        case 3: return persist_kernel<3, DP>;
        case 4: return persist_kernel<4, DP>;
        case 5: return persist_kernel<5, DP>;
        case 6: return persist_kernel<6, DP>;
        case 7: return persist_kernel<7, DP>;
        case 8: return persist_kernel<8, DP>;
    }
    return nullptr;
}
bool dp_on() {
    static const bool dp = [] { const char* v = std::getenv("STRATA_HC_PERSIST"); return v != nullptr && std::atoi(v) == 3; }();
    return dp;
}
KFn kernel_for(int T) { return dp_on() ? kernel_t<true>(T) : kernel_t<false>(T); }
// s_memrealtime runs at 100 MHz on RDNA: a barrier gives up after 2 s in a read (never in a working run; it only turns a
// hang into a wrong read) and after 50 ms in the start-up check (where a timeout means "not resident here")
#if defined(__CUDACC__)
// clock64() counts SM clocks (~2 GHz on these cards): 2 s a read, 50 ms the start-up check, the same wall times the
// HIP constants give at s_memrealtime's 100 MHz
constexpr unsigned long long kTicksRun = 4000000000ULL, kTicksCheck = 100000000ULL;
#else
constexpr unsigned long long kTicksRun = 200000000ULL, kTicksCheck = 5000000ULL;
#endif
void launch(const FusedGrArgs* a, int n_tok, const DevState& st, cudaStream_t s, unsigned long long ticks) {
    PArgs f;
    for (int t = 0; t < n_tok; ++t) f.a[t] = a[t];
    f.part = st.part; f.ssp = st.ssp; f.bar = st.bar; f.partd = st.partd; f.sspd = st.sspd; f.timeout_ticks = ticks;
    kernel_for(n_tok)<<<NB, THREADS, 0, s>>>(f);
}
bool env_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_HC_PERSIST"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
}  // namespace hcp
}  // namespace

void fused_gr_persist_init() {
    if (!hcp::env_on()) return;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64 || hcp::g_dev[dev].tried) return;
    hcp::DevState& st = hcp::g_dev[dev];
    st.tried = true;
#if !defined(__HIPCC__)
    (void) hcp::kTicksCheck;
    std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: HIP-only persistent kernel\n", dev);
    return;
#else
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    if (prop.warpSize != 32) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: the kernel is written for 32-lane waves "
                             "(this card runs %d)\n", dev, prop.warpSize);
        return;
    }
#if defined(__HIPCC__)
    if (strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName) || strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: gfx11 / gfx12 have no s_memrealtime for the barrier "
                             "timeout (written and measured for gfx1030; an R9700 saw no gain from it, #2226)\n", dev);
        return;
    }
#endif
    const int mp = prop.multiProcessorCount;   // only for the confirmation line (WGPs on RDNA)
    bool ok = cudaMalloc((void**) &st.part, (size_t) kFusedGrMaxT * hcp::NR * hcp::NB * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &st.ssp, (size_t) kFusedGrMaxT * hcp::NB * sizeof(float)) == cudaSuccess &&
              cudaMalloc((void**) &st.bar, 64 * sizeof(unsigned)) == cudaSuccess &&
              cudaMalloc((void**) &st.partd, (size_t) kFusedGrMaxT * hcp::NR * hcp::NB * sizeof(double)) == cudaSuccess &&
              cudaMalloc((void**) &st.sspd, (size_t) kFusedGrMaxT * hcp::NB * sizeof(double)) == cudaSuccess &&
              cudaMemset(st.bar, 0, 64 * sizeof(unsigned)) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: workspace allocation failed\n", dev);
        return;
    }
    // the check: random weights and inputs with the pending write and the inject rows, against the default read; the
    // persistent read sums in another order, so it is bounded, not bitwise.  Every T is RUN with a 50 ms barrier timeout; a
    // timeout means "not resident here" and larger T keep the default read.  No occupancy API in front of it: it promised
    // more than the card holds on 30 WGPs under HSA_CU_MASK (a hang without the timeout) and less than it holds with
    // the HIP 7.1 runtime (1 block per WGP on 40 WGPs, which turned the read off although it runs resident).
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto bf = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); };
    const int TM = kFusedGrMaxT;
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    for (auto& x : R) x = nd(rng);
    for (auto& x : bo) x = 0.5f * nd(rng);
    for (auto& x : inj) x = nd(rng);
    for (auto& x : wn) x = 1.0f + 0.3f * nd(rng);
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = bf(0.02f * nd(rng));
    for (auto& x : wu) x = bf(0.05f * nd(rng));
    for (auto& x : wi) x = bf(0.02f * nd(rng));
    float *dR, *dbo, *dinj, *dwn, *dxn, *dlo, *drs, *dio, *dmix;
    uint16_t *dwd, *dwu, *dwi;
    cudaMalloc((void**) &dR, R.size() * 4); cudaMalloc((void**) &dbo, bo.size() * 4);
    cudaMalloc((void**) &dinj, inj.size() * 4); cudaMalloc((void**) &dwn, wn.size() * 4);
    cudaMalloc((void**) &dxn, (size_t) TM * D * 4); cudaMalloc((void**) &dlo, (size_t) TM * LR * 4);
    cudaMalloc((void**) &drs, (size_t) TM * HC * 4); cudaMalloc((void**) &dio, (size_t) TM * HC * 4);
    cudaMalloc((void**) &dmix, (size_t) TM * N * 4);
    cudaMalloc((void**) &dwd, wd.size() * 2); cudaMalloc((void**) &dwu, wu.size() * 2); cudaMalloc((void**) &dwi, wi.size() * 2);
    cudaMemcpy(dbo, bo.data(), bo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dinj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwn, wn.data(), wn.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwd, wd.data(), wd.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dwi, wi.data(), wi.size() * 2, cudaMemcpyHostToDevice);
    double worst = 0.0;
    int bad_t = 0, timeouts = 0;
    // 0: the read agrees with the default read; 1: a barrier timed out (not resident); 2: wrong or a device error
    auto check = [&](int T) -> int {
        FusedGrArgs a[kFusedGrMaxT];
        for (int t = 0; t < T; ++t) {
            a[t] = FusedGrArgs{};
            a[t].R = dR + (size_t) t * D; a[t].R_out = dR + (size_t) t * D; a[t].apply = true;
            a[t].bo_prev = dbo + (size_t) t * N; a[t].inj_prev = dinj + (size_t) t * HC;
            a[t].w_norm = dwn; a[t].w_down = dwd; a[t].w_up = dwu; a[t].w_inject = dwi; a[t].eps = 1e-6f;
            a[t].lo = dlo + (size_t) t * LR; a[t].rs = drs + (size_t) t * HC;
            a[t].inject_out = dio + (size_t) t * HC; a[t].mixed = dmix + (size_t) t * N;
        }
        std::vector<float> out[2];
        for (int which = 0; which < 2; ++which) {
            cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice);
            cudaMemset(dmix, 0xff, (size_t) TM * N * 4);
            cudaMemset(dio, 0xff, (size_t) TM * HC * 4);
            cudaDeviceSynchronize();
            if (which == 0) fused_gr_read_multi(a, T, dxn, nullptr);
            else hcp::launch(a, T, st, nullptr, hcp::kTicksCheck);
            if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); return 2; }
            if (which == 1) {
                unsigned abort_word = 0;
                cudaMemcpy(&abort_word, st.bar + 48, sizeof abort_word, cudaMemcpyDeviceToHost);
                if (abort_word != 0u) {
                    cudaMemset(st.bar, 0, 64 * sizeof(unsigned));
                    cudaDeviceSynchronize();
                    return 1;
                }
            }
            out[which].resize((size_t) T * (N + HC + D));
            cudaMemcpy(out[which].data(), dmix, (size_t) T * N * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(out[which].data() + (size_t) T * N, dio, (size_t) T * HC * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(out[which].data() + (size_t) T * (N + HC), dR, (size_t) T * D * 4, cudaMemcpyDeviceToHost);
        }
        double mref = 0.0, md = 0.0;
        bool finite = true;
        for (size_t i = 0; i < out[0].size(); ++i) {
            finite = finite && std::isfinite(out[1][i]);
            mref = std::fmax(mref, std::fabs((double) out[0][i]));
            md = std::fmax(md, std::fabs((double) out[1][i] - out[0][i]));
        }
        const double rel = md / (mref > 0 ? mref : 1.0);
        worst = std::fmax(worst, rel);
        return finite && rel < 1e-4 ? 0 : 2;
    };
    int max_t = 0;
    for (int T = 1; T <= kFusedGrMaxT && ok; ++T) {
        const int r = check(T);
        if (r == 1) ++timeouts; else if (r == 2) { bad_t = T; ok = false; }
        if (r != 0) break;
        max_t = T;
    }
    cudaFree(dR); cudaFree(dbo); cudaFree(dinj); cudaFree(dwn); cudaFree(dxn); cudaFree(dlo); cudaFree(drs);
    cudaFree(dio); cudaFree(dmix); cudaFree(dwd); cudaFree(dwu); cudaFree(dwi);
    cudaMemset(st.bar, 0, 64 * sizeof(unsigned));
    cudaDeviceSynchronize();
    cudaGetLastError();
    if (!ok) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: the check failed at %d tokens "
                             "(max relative difference %.3g)\n", dev, bad_t, worst);
        return;
    }
    if (max_t == 0) {
        std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1 is off here: 80 blocks are not resident at once on %d "
                             "multiprocessors (the check timed out)\n", dev, mp);
        return;
    }
    st.max_t = max_t;
    std::fprintf(stderr, "strata hc: CUDA%d: STRATA_HC_PERSIST=1: the verifier's hyper-connection read runs as one "
                         "persistent kernel (80 blocks on %d multiprocessors, up to %d tokens; %d token counts timed out in "
                         "the check; checked against the default read, max relative difference %.2g)\n", dev, mp, max_t,
                 timeouts, worst);
#endif
}

bool fused_gr_read_persist(const FusedGrArgs* a, int n_tok, void* stream) {
    if (!hcp::env_on() || n_tok < 1) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    const hcp::DevState& st = hcp::g_dev[dev];
    if (n_tok > st.max_t) return false;
    if (a[0].q8_down != nullptr || a[0].q8_up != nullptr) return false;    // STRATA_HC_Q8: the default read
    if (hcp::dp_on()) {
        for (int t = 0; t < n_tok; ++t)
            if (a[t].q8_mixed != nullptr) return false;
    }
    hcp::launch(a, n_tok, st, (cudaStream_t) stream, hcp::kTicksRun);
    return true;
}
#else
void fused_gr_persist_init() {}
bool fused_gr_read_persist(const FusedGrArgs*, int, void*) { return false; }
#endif

}  // namespace strata::kernels



