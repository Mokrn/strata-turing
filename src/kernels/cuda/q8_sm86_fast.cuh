// src/kernels/cuda/q8_sm86_fast.cuh - sm_86 coalesced Q8_0 packed GEMV kernels.
// Included inside native_mmvq.cu after Q81Block is defined.

namespace q8sm86_fast {

__device__ __forceinline__ int4 load_x_half_q81(const Q81Block* xb, int half_b) {
    const int* xp = reinterpret_cast<const int*>(xb->qs) + (half_b << 2);
    return make_int4(__ldg(xp), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
}

template<int NCOLS, int RPB, int TPR, bool UNROLL2>
__launch_bounds__(RPB * TPR, (RPB * TPR <= 64 ? 16 : (NCOLS <= 3 ? 12 : 8)))
__global__ void q8_subwarp_rows_kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl,
                                       const Q81Block* __restrict__ x, float* __restrict__ y,
                                       int n_in, int n_out) {
    const int nb = n_in >> 5;
    const int nb2 = nb << 1;
    const int tid = int(threadIdx.x);
    const int rloc = tid / TPR;
    const int lane = tid % TPR;
    const int row = int(blockIdx.x) * RPB + rloc;
    if (row >= n_out) return;

    const int4* w4 = reinterpret_cast<const int4*>(qs + std::size_t(row) * n_in);
    const half* dr = dpl + std::size_t(row) * nb;

    auto dot_step = [&](int hb0, float (&acc)[NCOLS]) {
        const int4 wv = __ldg(w4 + hb0);
        const float dw = __half2float(__ldg(dr + (hb0 >> 1)));
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const Q81Block* xb = x + std::size_t(j) * nb + (hb0 >> 1);
            const int4 xv = load_x_half_q81(xb, hb0 & 1);
            const float dx = __low2float(xb->ds);
            int s = STRATA_DP4A(wv.x, xv.x, 0);
            s = STRATA_DP4A(wv.y, xv.y, s);
            s = STRATA_DP4A(wv.z, xv.z, s);
            s = STRATA_DP4A(wv.w, xv.w, s);
            acc[j] += dw * dx * float(s);
        }
    };

    float acc[NCOLS] = {};
    int hb = lane;
    if constexpr (UNROLL2) {
        for (; hb + TPR < nb2; hb += 2 * TPR) {
            const int4 wv0 = __ldg(w4 + hb);
            const float dw0 = __half2float(__ldg(dr + (hb >> 1)));
            const int4 wv1 = __ldg(w4 + hb + TPR);
            const float dw1 = __half2float(__ldg(dr + ((hb + TPR) >> 1)));
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb0 = x + std::size_t(j) * nb + (hb >> 1);
                const int4 xv0 = load_x_half_q81(xb0, hb & 1);
                const float dx0 = __low2float(xb0->ds);
                const Q81Block* xb1 = x + std::size_t(j) * nb + ((hb + TPR) >> 1);
                const int4 xv1 = load_x_half_q81(xb1, (hb + TPR) & 1);
                const float dx1 = __low2float(xb1->ds);
                int s0 = STRATA_DP4A(wv0.x, xv0.x, 0);
                s0 = STRATA_DP4A(wv0.y, xv0.y, s0);
                s0 = STRATA_DP4A(wv0.z, xv0.z, s0);
                s0 = STRATA_DP4A(wv0.w, xv0.w, s0);
                acc[j] += dw0 * dx0 * float(s0);
                int s1 = STRATA_DP4A(wv1.x, xv1.x, 0);
                s1 = STRATA_DP4A(wv1.y, xv1.y, s1);
                s1 = STRATA_DP4A(wv1.z, xv1.z, s1);
                s1 = STRATA_DP4A(wv1.w, xv1.w, s1);
                acc[j] += dw1 * dx1 * float(s1);
            }
        }
    }
    for (; hb < nb2; hb += TPR) dot_step(hb, acc);

#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float v = acc[j];
#pragma unroll
        for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
        if (lane == 0) y[std::size_t(j) * n_out + row] = v;
    }
}

template<int NCOLS>
bool launch_col(const int8_t* qs, const half* d, const Q81Block* x, float* y,
                int n_in, int n_out, cudaStream_t s) {
    if (n_out < 2048) return false;
    if (n_in <= 640) {
        constexpr int RPB = 4, TPR = 8;
        q8_subwarp_rows_kernel<NCOLS, RPB, TPR, true><<<unsigned((n_out + RPB - 1) / RPB), RPB * TPR, 0, s>>>(qs, d, x, y, n_in, n_out);
        return true;
    }
    // RPB=4, UNROLL2=false avoids register spill and sustains 435-540 GB/s on sm_75 across out(2560) & head(124160) for C=1..4.
    constexpr int RPB = 4, TPR = 32;
    q8_subwarp_rows_kernel<NCOLS, RPB, TPR, false><<<unsigned((n_out + RPB - 1) / RPB), RPB * TPR, 0, s>>>(qs, d, x, y, n_in, n_out);
    return true;
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
// P4: Ampere sm_80+ (mma.sync.aligned.m16n8k32) & Turing sm_75 (4x mma.sync.aligned.m8n8k16) INT8 Tensor Core kernel
// for packed Q8_0 x Q8_1 at NCOLS = 8..16. Exact int32 inner product per 32-element block (bitwise identical integer
// dots to __dp4a), loading each 16x32 weight tile ONCE and sharing it across up to 16 columns.
__device__ __forceinline__ void imma_m16n8k32_s8(int& d0, int& d1, int& d2, int& d3,
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};"
        : "=r"(d0), "=r"(d1) : "r"(a0), "r"(b0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};"
        : "=r"(d0), "=r"(d1) : "r"(a2), "r"(b1), "r"(d0), "r"(d1));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};"
        : "=r"(d2), "=r"(d3) : "r"(a1), "r"(b0), "r"(0), "r"(0));
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%4, %5};"
        : "=r"(d2), "=r"(d3) : "r"(a3), "r"(b1), "r"(d2), "r"(d3));
#else
    d0 = d1 = d2 = d3 = 0;
#endif
}

template<int NCOLS, int WARPS>
__launch_bounds__(WARPS * 32, (NCOLS <= 8 ? 3 : 4))
__global__ void q8_imma_m16n8k32_kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl,
                                        const Q81Block* __restrict__ x, float* __restrict__ y,
                                        int n_in, int n_out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800 || __CUDA_ARCH__ == 750)
    // Coalesced K_TILE=256 (8 Q8_0 blocks) SMEM staging: 16 threads x 16B = 256B contiguous per row,
    // 8 in-flight int4 loads per warp, stride=68 uint32 (0-way bank conflicts), CTA-shared X in SMEM.
    __shared__ __align__(16) uint32_t sA[WARPS][16][68];
    __shared__ __align__(16) uint32_t sx[NCOLS][8][8];
    __shared__ float sdx[NCOLS][8];

    const int nb = n_in >> 5;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;        // 0..7
    const int tig = lane & 3;         // 0..3
    const int row0 = (int(blockIdx.x) * WARPS + warp) * 16;

    const int lcol = lane & 15;       // 0..15 -> 256 B contiguous per row
    const int lrow0 = lane >> 4;      // 0 or 1

    const int r0 = row0 + gid;
    const int r1 = row0 + gid + 8;
    const bool v0 = (r0 < n_out);
    const bool v1 = (r1 < n_out);

    constexpr bool TWO_TILES = (NCOLS > 8);
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

    const int c0_0 = tig * 2;
    const int c0_1 = tig * 2 + 1;
    const int c1_0 = 8 + tig * 2;
    const int c1_1 = 8 + tig * 2 + 1;

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int rem_b = (nb - b0 < 8) ? (nb - b0) : 8;
        // 1. Stage X tile cooperatively across CTA
        for (int idx = tid; idx < NCOLS * rem_b * 2; idx += WARPS * 32) {
            const int j = idx / (rem_b * 2);
            const int rem = idx - j * (rem_b * 2);
            const int b = rem >> 1;
            const int h = rem & 1;
            const Q81Block* xb = x + std::size_t(j) * nb + (b0 + b);
            const int* xp = reinterpret_cast<const int*>(xb->qs) + (h << 2);
            *reinterpret_cast<int4*>(&sx[j][b][h * 4]) = make_int4(__ldg(xp), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
            if (h == 0) sdx[j][b] = __low2float(xb->ds);
        }
        // 2. Load 16 rows x 256 B per warp (256-B contiguous bursts, 8 in-flight int4 loads)
        int4 regw[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int rr = row0 + k * 2 + lrow0;
            if (rr < n_out && lcol < rem_b * 2) {
                const int4* wp = reinterpret_cast<const int4*>(qs + std::size_t(rr) * n_in + std::size_t(b0) * 32);
                regw[k] = __ldg(wp + lcol);
            } else {
                regw[k] = make_int4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            *reinterpret_cast<int4*>(&sA[warp][k * 2 + lrow0][lcol * 4]) = regw[k];
        }
        __syncthreads();

        // 3. Load scales for r0 and r1
        float dw0_arr[8], dw1_arr[8];
        if (rem_b == 8 && ((b0 & 7) == 0) && ((nb & 7) == 0)) {
            const uint4 sh0 = v0 ? __ldg(reinterpret_cast<const uint4*>(dpl + std::size_t(r0) * nb + b0)) : make_uint4(0, 0, 0, 0);
            const uint4 sh1 = v1 ? __ldg(reinterpret_cast<const uint4*>(dpl + std::size_t(r1) * nb + b0)) : make_uint4(0, 0, 0, 0);
            const half2* h0p = reinterpret_cast<const half2*>(&sh0);
            const half2* h1p = reinterpret_cast<const half2*>(&sh1);
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                dw0_arr[sub * 2 + 0] = __low2float(h0p[sub]);
                dw0_arr[sub * 2 + 1] = __high2float(h0p[sub]);
                dw1_arr[sub * 2 + 0] = __low2float(h1p[sub]);
                dw1_arr[sub * 2 + 1] = __high2float(h1p[sub]);
            }
        } else {
#pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                dw0_arr[sub] = (v0 && sub < rem_b) ? __half2float(__ldg(dpl + std::size_t(r0) * nb + b0 + sub)) : 0.0f;
                dw1_arr[sub] = (v1 && sub < rem_b) ? __half2float(__ldg(dpl + std::size_t(r1) * nb + b0 + sub)) : 0.0f;
            }
        }

#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            if (sub >= rem_b) break;
            const uint32_t a0 = sA[warp][gid][sub * 8 + tig];
            const uint32_t a1 = sA[warp][gid + 8][sub * 8 + tig];
            const uint32_t a2 = sA[warp][gid][sub * 8 + tig + 4];
            const uint32_t a3 = sA[warp][gid + 8][sub * 8 + tig + 4];
            const float dw0 = dw0_arr[sub];
            const float dw1 = dw1_arr[sub];

            {
                const uint32_t b0v = (gid < NCOLS) ? sx[gid][sub][tig] : 0u;
                const uint32_t b1v = (gid < NCOLS) ? sx[gid][sub][tig + 4] : 0u;
                int d0, d1, d2, d3;
                imma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0v, b1v);
                const float dx0 = (c0_0 < NCOLS) ? sdx[c0_0][sub] : 0.0f;
                const float dx1 = (c0_1 < NCOLS) ? sdx[c0_1][sub] : 0.0f;
                f0_0 += dw0 * dx0 * float(d0);
                f0_1 += dw0 * dx1 * float(d1);
                f0_2 += dw1 * dx0 * float(d2);
                f0_3 += dw1 * dx1 * float(d3);
            }
            if constexpr (TWO_TILES) {
                const int cg = 8 + gid;
                const uint32_t b0v = (cg < NCOLS) ? sx[cg][sub][tig] : 0u;
                const uint32_t b1v = (cg < NCOLS) ? sx[cg][sub][tig + 4] : 0u;
                int d0, d1, d2, d3;
                imma_m16n8k32_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0v, b1v);
                const float dx0 = (c1_0 < NCOLS) ? sdx[c1_0][sub] : 0.0f;
                const float dx1 = (c1_1 < NCOLS) ? sdx[c1_1][sub] : 0.0f;
                f1_0 += dw0 * dx0 * float(d0);
                f1_1 += dw0 * dx1 * float(d1);
                f1_2 += dw1 * dx0 * float(d2);
                f1_3 += dw1 * dx1 * float(d3);
            }
        }
        __syncthreads();
    }

    if (v0) {
        if (c0_0 < NCOLS) y[std::size_t(c0_0) * n_out + r0] = f0_0;
        if (c0_1 < NCOLS) y[std::size_t(c0_1) * n_out + r0] = f0_1;
        if constexpr (TWO_TILES) {
            if (c1_0 < NCOLS) y[std::size_t(c1_0) * n_out + r0] = f1_0;
            if (c1_1 < NCOLS) y[std::size_t(c1_1) * n_out + r0] = f1_1;
        }
    }
    if (v1) {
        if (c0_0 < NCOLS) y[std::size_t(c0_0) * n_out + r1] = f0_2;
        if (c0_1 < NCOLS) y[std::size_t(c0_1) * n_out + r1] = f0_3;
        if constexpr (TWO_TILES) {
            if (c1_0 < NCOLS) y[std::size_t(c1_0) * n_out + r1] = f1_2;
            if (c1_1 < NCOLS) y[std::size_t(c1_1) * n_out + r1] = f1_3;
        }
    }
#endif
}

inline bool tc_arch_supported() {
    static int per_dev[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (per_dev[dev] == 0) {
        int maj = 0, min = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = (ok && (maj >= 8 || (maj == 7 && min == 5))) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

template<int NCOLS>
bool launch_tc(const int8_t* qs, const half* d, const Q81Block* x, float* y,
               int n_in, int n_out, cudaStream_t s) {
    constexpr int WARPS = (NCOLS <= 8) ? 4 : 2;  // 64 rows/CTA (19.7 KB SMEM) for <=8 cols; 32 rows/CTA (13.3 KB) for 9..16
    const unsigned grid = static_cast<unsigned>((n_out + WARPS * 16 - 1) / (WARPS * 16));
    q8_imma_m16n8k32_kernel<NCOLS, WARPS><<<grid, WARPS * 32, 0, s>>>(qs, d, x, y, n_in, n_out);
    return true;
}
#endif

inline bool launch(const int8_t* qs, const half* d, const Q81Block* x, float* y,
                   int n_in, int n_out, int ncols, cudaStream_t s) {
    static const int on = [] {
        const char* v = std::getenv("STRATA_Q8_FAST");
        return v ? std::atoi(v) : 1;
    }();
    static const int allow_head = [] {
        const char* v = std::getenv("STRATA_Q8_FAST_HEAD");
        return v ? std::atoi(v) : 1;
    }();
    static const int tc_on = [] {
        const char* v = std::getenv("STRATA_Q8_TC");
        return v ? std::atoi(v) : 1;
    }();
    if (on <= 0 || n_in % 32 != 0 || ncols < 1 || ncols > 16) return false;
    if (n_out < 2048) return false;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    // Optimal Turing SM75 & Ampere dispatch:
    // - n_out in (2560, 32768) (qkv/gate/q/hc_up): TC wins from C>=3 (431-461 GB/s)
    // - n_out <= 2560 (out/shared_down) or >= 32768 (lm_head): subwarp RPB=4 wins C=1..4 (435-540 GB/s), TC wins C>=5 (up to 2.6x)
    const int tc_min = (n_out > 2560 && n_out < 32768) ? 3 : 5;
    if (tc_on > 0 && tc_arch_supported() && ncols >= tc_min) {
        switch (ncols) {
            case 3:  return launch_tc<3>(qs, d, x, y, n_in, n_out, s);
            case 4:  return launch_tc<4>(qs, d, x, y, n_in, n_out, s);
            case 5:  return launch_tc<5>(qs, d, x, y, n_in, n_out, s);
            case 6:  return launch_tc<6>(qs, d, x, y, n_in, n_out, s);
            case 7:  return launch_tc<7>(qs, d, x, y, n_in, n_out, s);
            case 8:  return launch_tc<8>(qs, d, x, y, n_in, n_out, s);
            case 9:  return launch_tc<9>(qs, d, x, y, n_in, n_out, s);
            case 10: return launch_tc<10>(qs, d, x, y, n_in, n_out, s);
            case 11: return launch_tc<11>(qs, d, x, y, n_in, n_out, s);
            case 12: return launch_tc<12>(qs, d, x, y, n_in, n_out, s);
            case 13: return launch_tc<13>(qs, d, x, y, n_in, n_out, s);
            case 14: return launch_tc<14>(qs, d, x, y, n_in, n_out, s);
            case 15: return launch_tc<15>(qs, d, x, y, n_in, n_out, s);
            default: return launch_tc<16>(qs, d, x, y, n_in, n_out, s);
        }
    }
#endif
    if (ncols > 8 || (n_out >= 32768 && (allow_head ? 0 : ncols <= 4))) return false;
    switch (ncols) {
        case 1: return launch_col<1>(qs, d, x, y, n_in, n_out, s);
        case 2: return launch_col<2>(qs, d, x, y, n_in, n_out, s);
        case 3: return launch_col<3>(qs, d, x, y, n_in, n_out, s);
        case 4: return launch_col<4>(qs, d, x, y, n_in, n_out, s);
        case 5: return launch_col<5>(qs, d, x, y, n_in, n_out, s);
        case 6: return launch_col<6>(qs, d, x, y, n_in, n_out, s);
        case 7: return launch_col<7>(qs, d, x, y, n_in, n_out, s);
        default: return launch_col<8>(qs, d, x, y, n_in, n_out, s);
    }
}

} // namespace q8sm86_fast
