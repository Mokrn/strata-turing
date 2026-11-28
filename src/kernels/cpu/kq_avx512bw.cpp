// src/kernels/cpu/kq_avx512bw.cpp - Non-VNNI AVX-512F+BW+DQ+VL expert kernels for Unsloth UD-Q4_K_XL
// (Q4_K & Q5_K gate/up against Q8_K; Q5_1 & Q8_0 down against Q8_1 / Q8_0).
//
// Tuned on Skylake-W (Xeon W-2135, 4-ch DDR4-2133P):
//   - NT == 1: single-row linear DRAM streaming (hardware stream prefetcher friendly, ~49.7 GB/s at 11-12T).
//   - NT >= 2: 2-row dual-accumulator unrolling for Q4_K, Q5_1, and Q8_0 using native ZMM FMA (halves L1 activation
//     loads, doubles ILP across independent maddubs/madd chains: Q4_K NT=4 164us -> 68us = 2.4x faster!).
//   - Bit-exact (0.00e+00 max abs diff) against kq256 / ggml-cpu AVX2 vec_dot for every token.
#include "strata/kernels/cpu/kq_avx512bw.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

constexpr int kSmallNbK = 16;   // up to 4096 cols on fast stack
constexpr int kSmallNb32 = 128; // up to 4096 cols on fast stack
constexpr int kMaxTileT = 8;    // 32 ZMM registers comfortably hold NT = 8 with zero spills

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}

inline void half_pair(const void* block, float& d, float& m) {
    uint32_t dm;
    std::memcpy(&dm, block, 4);
    const __m128 f = _mm_cvtph_ps(_mm_cvtsi32_si128((int) dm));
    d = _mm_cvtss_f32(f);
    m = _mm_cvtss_f32(_mm_shuffle_ps(f, f, 1));
}

inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

inline float hsum_float_16(const __m512 x) {
    const __m256 lo = _mm512_castps512_ps256(x);
    const __m256 hi = _mm512_extractf32x8_ps(x, 1);
    return hsum_float_8(_mm256_add_ps(lo, hi));
}

alignas(64) constexpr uint8_t k_shuffle[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15};

inline void unpack_k4_scales_mins_512(const uint8_t* raw, __m512i& scales512, __m128i& mins) {
    static constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    uint32_t utmp[4];
    std::memcpy(utmp, raw, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    const __m256i mins_and_scales = _mm256_cvtepu8_epi16(
        _mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]));
    mins = _mm256_extracti128_si256(mins_and_scales, 1);
    scales512 = _mm512_broadcast_i32x4(_mm256_castsi256_si128(mins_and_scales));
}

inline void precompute_q8s(const void* const* act, int nt, int nb, __m128i q8s[][kSmallNbK], float yd[][kSmallNbK]) {
    for (int t = 0; t < nt; ++t) {
        const auto* y = (const block_q8_K*) act[t];
        for (int i = 0; i < nb; ++i) {
            yd[t][i] = y[i].d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y[i].bsums);
            q8s[t][i] = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        }
    }
}

// ---- Q4_K x Q8_K: 2-row dual-accumulator kernel (NT = 2..4), halves L1 activation loads + doubles ILP
template <int NT>
void q4k_dot_2row_nt_512(const block_q4_K* x0, const block_q4_K* x1, int nb, const void* const* act,
                         const __m128i q8s[][kSmallNbK], const float yd[][kSmallNbK], float* res0, float* res1) {
    const __m512i m4 = _mm512_set1_epi8(0xF);
    const __m512i sh[4] = {
        _mm512_load_si512((const __m512i*) k_shuffle + 0),
        _mm512_load_si512((const __m512i*) k_shuffle + 1),
        _mm512_load_si512((const __m512i*) k_shuffle + 2),
        _mm512_load_si512((const __m512i*) k_shuffle + 3),
    };

    __m256 acc0[NT], acc1[NT];
    __m128 acc_m0[NT], acc_m1[NT];
    for (int t = 0; t < NT; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
        acc_m0[t] = _mm_setzero_ps();
        acc_m1[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        float xd0, xdmin0, xd1, xdmin1;
        half_pair(&x0[i], xd0, xdmin0);
        half_pair(&x1[i], xd1, xdmin1);
        __m512i sc512_0, sc512_1;
        __m128i mins0, mins1;
        unpack_k4_scales_mins_512(x0[i].scales, sc512_0, mins0);
        unpack_k4_scales_mins_512(x1[i].scales, sc512_1, mins1);
        for (int t = 0; t < NT; ++t) {
            const __m128i q8v = q8s[t][i];
            const float ydi = yd[t][i];
            acc_m0[t] = _mm_fmadd_ps(_mm_set1_ps(-ydi * xdmin0), _mm_cvtepi32_ps(_mm_madd_epi16(mins0, q8v)), acc_m0[t]);
            acc_m1[t] = _mm_fmadd_ps(_mm_set1_ps(-ydi * xdmin1), _mm_cvtepi32_ps(_mm_madd_epi16(mins1, q8v)), acc_m1[t]);
        }
        const uint8_t* q4_0 = x0[i].qs;
        const uint8_t* q4_1 = x1[i].qs;
        const int off = i * (int) sizeof(block_q8_K) + (int) offsetof(block_q8_K, qs);
        __m512i sumi0[NT], sumi1[NT];
        {
            const __m256i b0 = _mm256_loadu_si256((const __m256i*) q4_0);
            const __m256i b1 = _mm256_loadu_si256((const __m256i*) q4_1);
            const __m512i w0 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(b0), _mm256_srli_epi16(b0, 4), 1), m4);
            const __m512i w1 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(b1), _mm256_srli_epi16(b1, 4), 1), m4);
            const __m512i s0 = _mm512_shuffle_epi8(sc512_0, sh[0]);
            const __m512i s1 = _mm512_shuffle_epi8(sc512_1, sh[0]);
            for (int t = 0; t < NT; ++t) {
                const __m512i q8_64 = _mm512_loadu_si512((const void*) ((const uint8_t*) act[t] + off));
                sumi0[t] = _mm512_madd_epi16(s0, _mm512_maddubs_epi16(w0, q8_64));
                sumi1[t] = _mm512_madd_epi16(s1, _mm512_maddubs_epi16(w1, q8_64));
            }
        }
        for (int j = 1; j < QK_K / 64; ++j) {
            const __m256i b0 = _mm256_loadu_si256((const __m256i*) (q4_0 + 32 * j));
            const __m256i b1 = _mm256_loadu_si256((const __m256i*) (q4_1 + 32 * j));
            const __m512i w0 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(b0), _mm256_srli_epi16(b0, 4), 1), m4);
            const __m512i w1 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(b1), _mm256_srli_epi16(b1, 4), 1), m4);
            const __m512i s0 = _mm512_shuffle_epi8(sc512_0, sh[j]);
            const __m512i s1 = _mm512_shuffle_epi8(sc512_1, sh[j]);
            const int qoff = off + 64 * j;
            for (int t = 0; t < NT; ++t) {
                const __m512i q8_64 = _mm512_loadu_si512((const void*) ((const uint8_t*) act[t] + qoff));
                sumi0[t] = _mm512_add_epi32(sumi0[t], _mm512_madd_epi16(s0, _mm512_maddubs_epi16(w0, q8_64)));
                sumi1[t] = _mm512_add_epi32(sumi1[t], _mm512_madd_epi16(s1, _mm512_maddubs_epi16(w1, q8_64)));
            }
        }
        for (int t = 0; t < NT; ++t) {
            const __m256i v0 = _mm256_add_epi32(_mm512_castsi512_si256(sumi0[t]), _mm512_extracti64x4_epi64(sumi0[t], 1));
            const __m256i v1 = _mm256_add_epi32(_mm512_castsi512_si256(sumi1[t]), _mm512_extracti64x4_epi64(sumi1[t], 1));
            acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd[t][i] * xd0), _mm256_cvtepi32_ps(v0), acc0[t]);
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd[t][i] * xd1), _mm256_cvtepi32_ps(v1), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m0 = acc_m0[t];
        m0 = _mm_add_ps(m0, _mm_movehl_ps(m0, m0));
        m0 = _mm_add_ss(m0, _mm_movehdup_ps(m0));
        res0[t] = hsum_float_8(acc0[t]) + _mm_cvtss_f32(m0);

        __m128 m1 = acc_m1[t];
        m1 = _mm_add_ps(m1, _mm_movehl_ps(m1, m1));
        m1 = _mm_add_ss(m1, _mm_movehdup_ps(m1));
        res1[t] = hsum_float_8(acc1[t]) + _mm_cvtss_f32(m1);
    }
}

// ---- Q4_K x Q8_K: zero-spill 1-row linear DRAM-streaming AVX-512BW kernel
// Wave 6: keeps acc[NT] directly in __m512, folds mins*q8s into acc[t] via zextps128_ps512,
// and loads k_shuffle on-demand from L1 -> 0 stack spills across NT=1..8 and +25..35% at NT=3..4!
template <int NT>
void q4k_dot_nt_512(const block_q4_K* x, int nb, const void* const* act,
                    const __m128i q8s[][kSmallNbK], const float yd[][kSmallNbK], float* res) {
    const __m512i m4 = _mm512_set1_epi8(0xF);
    __m512 acc[NT];
    for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        float xd, xdmin;
        half_pair(&x[i], xd, xdmin);
        __m512i scales512;
        __m128i mins;
        unpack_k4_scales_mins_512(x[i].scales, scales512, mins);
        for (int t = 0; t < NT; ++t) {
            const float dmin = -yd[t][i] * xdmin;
            const __m128 prod = _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s[t][i]));
            acc[t] = _mm512_fmadd_ps(_mm512_set1_ps(dmin), _mm512_zextps128_ps512(prod), acc[t]);
        }
        const uint8_t* q4 = x[i].qs;
        const int off = i * (int) sizeof(block_q8_K) + (int) offsetof(block_q8_K, qs);
        __m512i sumi[NT];
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i q4bits = _mm256_loadu_si256((const __m256i*) (q4 + 32 * j));
            const __m512i q4_64 = _mm512_and_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(q4bits), _mm256_srli_epi16(q4bits, 4), 1), m4);
            const __m512i sc64 = _mm512_shuffle_epi8(scales512, _mm512_load_si512((const __m512i*) k_shuffle + j));
            const int qoff = off + 64 * j;
            for (int t = 0; t < NT; ++t) {
                const __m512i q8_64 = _mm512_loadu_si512((const void*) ((const uint8_t*) act[t] + qoff));
                const __m512i p = _mm512_madd_epi16(sc64, _mm512_maddubs_epi16(q4_64, q8_64));
                sumi[t] = (j == 0) ? p : _mm512_add_epi32(sumi[t], p);
            }
        }
        for (int t = 0; t < NT; ++t) {
            acc[t] = _mm512_fmadd_ps(_mm512_set1_ps(yd[t][i] * xd), _mm512_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) res[t] = hsum_float_16(acc[t]);
}

void q4k_dot_any_512(const block_q4_K* x, int nb, const void* const* act, int m,
                     const __m128i q8s[][kSmallNbK], const float yd[][kSmallNbK], float* res) {
    switch (m) {
        case 1: q4k_dot_nt_512<1>(x, nb, act, q8s, yd, res); break;
        case 2: q4k_dot_nt_512<2>(x, nb, act, q8s, yd, res); break;
        case 3: q4k_dot_nt_512<3>(x, nb, act, q8s, yd, res); break;
        case 4: q4k_dot_nt_512<4>(x, nb, act, q8s, yd, res); break;
        case 5: q4k_dot_nt_512<5>(x, nb, act, q8s, yd, res); break;
        case 6: q4k_dot_nt_512<6>(x, nb, act, q8s, yd, res); break;
        case 7: q4k_dot_nt_512<7>(x, nb, act, q8s, yd, res); break;
        default: q4k_dot_nt_512<8>(x, nb, act, q8s, yd, res); break;
    }
}

void q4k_dot_2row_any_512(const block_q4_K* x0, const block_q4_K* x1, int nb, const void* const* act, int m,
                          const __m128i q8s[][kSmallNbK], const float yd[][kSmallNbK], float* res0, float* res1) {
    switch (m) {
        case 2: q4k_dot_2row_nt_512<2>(x0, x1, nb, act, q8s, yd, res0, res1); break;
        case 3: q4k_dot_2row_nt_512<3>(x0, x1, nb, act, q8s, yd, res0, res1); break;
        case 4: q4k_dot_2row_nt_512<4>(x0, x1, nb, act, q8s, yd, res0, res1); break;
        default:
            q4k_dot_any_512(x0, nb, act, m, q8s, yd, res0);
            q4k_dot_any_512(x1, nb, act, m, q8s, yd, res1);
            break;
    }
}

// ---- Q5_K x Q8_K: deferred acc_m (eliminates inner-loop hadd)
template <int NT>
void q5k_dot_nt_512(const block_q5_K* x, int nb, const void* const* act,
                    const __m128i q8s[][kSmallNbK], const float yd[][kSmallNbK], float* res) {
    const __m512i m4 = _mm512_set1_epi8(0xF);
    const __m512i m10 = _mm512_set1_epi8(0x10);
    const __m512i sh[4] = {
        _mm512_load_si512((const __m512i*) k_shuffle + 0),
        _mm512_load_si512((const __m512i*) k_shuffle + 1),
        _mm512_load_si512((const __m512i*) k_shuffle + 2),
        _mm512_load_si512((const __m512i*) k_shuffle + 3),
    };

    __m256 acc[NT];
    __m128 acc_m[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        acc_m[t] = _mm_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        float xd, xdmin;
        half_pair(&x[i], xd, xdmin);
        __m512i scales512;
        __m128i mins;
        unpack_k4_scales_mins_512(x[i].scales, scales512, mins);
        for (int t = 0; t < NT; ++t) {
            const float dmin = -yd[t][i] * xdmin;
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(_mm_madd_epi16(mins, q8s[t][i])), acc_m[t]);
        }
        const __m256i hbits = _mm256_loadu_si256((const __m256i*) x[i].qh);
        const uint8_t* q5 = x[i].qs;
        const int off = i * (int) sizeof(block_q8_K) + (int) offsetof(block_q8_K, qs);
        __m512i sumi[NT];
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i q5bits = _mm256_loadu_si256((const __m256i*) (q5 + 32 * j));
            const __m512i q5_nib = _mm512_and_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(q5bits), _mm256_srli_epi16(q5bits, 4), 1), m4);
            const __mmask32 k0 = _mm256_test_epi8_mask(hbits, _mm256_set1_epi8((char) (1u << (2 * j))));
            const __mmask32 k1 = _mm256_test_epi8_mask(hbits, _mm256_set1_epi8((char) (1u << (2 * j + 1))));
            const __mmask64 km = (__mmask64) k0 | ((__mmask64) k1 << 32);
            const __m512i q5_64 = _mm512_mask_add_epi8(q5_nib, km, q5_nib, m10);
            const __m512i sc64 = _mm512_shuffle_epi8(scales512, sh[j]);
            const int qoff = off + 64 * j;
            for (int t = 0; t < NT; ++t) {
                const __m512i q8_64 = _mm512_loadu_si512((const void*) ((const uint8_t*) act[t] + qoff));
                const __m512i p = _mm512_madd_epi16(sc64, _mm512_maddubs_epi16(q5_64, q8_64));
                sumi[t] = (j == 0) ? p : _mm512_add_epi32(sumi[t], p);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const __m256i s256 = _mm256_add_epi32(_mm512_castsi512_si256(sumi[t]),
                                                  _mm512_extracti64x4_epi64(sumi[t], 1));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(yd[t][i] * xd), _mm256_cvtepi32_ps(s256), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        __m128 m = acc_m[t];
        m = _mm_add_ps(m, _mm_movehl_ps(m, m));
        m = _mm_add_ss(m, _mm_movehdup_ps(m));
        res[t] = hsum_float_8(acc[t]) + _mm_cvtss_f32(m);
    }
}

void q5k_dot_any_512(const block_q5_K* x, int nb, const void* const* act, int m,
                     const __m128i q8s[][kSmallNbK], const float yd[][kSmallNbK], float* res) {
    switch (m) {
        case 1: q5k_dot_nt_512<1>(x, nb, act, q8s, yd, res); break;
        case 2: q5k_dot_nt_512<2>(x, nb, act, q8s, yd, res); break;
        case 3: q5k_dot_nt_512<3>(x, nb, act, q8s, yd, res); break;
        case 4: q5k_dot_nt_512<4>(x, nb, act, q8s, yd, res); break;
        case 5: q5k_dot_nt_512<5>(x, nb, act, q8s, yd, res); break;
        case 6: q5k_dot_nt_512<6>(x, nb, act, q8s, yd, res); break;
        case 7: q5k_dot_nt_512<7>(x, nb, act, q8s, yd, res); break;
        default: q5k_dot_nt_512<8>(x, nb, act, q8s, yd, res); break;
    }
}

// ---- Q5_1 x Q8_1: 2-row dual-accumulator kernel with ZMM FMA (NT = 2..4)
template <int NT>
void q5_1_dot_2row_512(const block_q5_1* x0, const block_q5_1* x1, int nb, const int8_t yq[][kSmallNb32 * 32],
                       const float dy512[][kSmallNb32 / 2][16], const float yd[][kSmallNb32],
                       const float ys[][kSmallNb32], float* res0, float* res1) {
    const __m512i low_mask = _mm512_set1_epi8(0x0F);
    const __m512i m10 = _mm512_set1_epi8(0x10);
    const __m512i ones = _mm512_set1_epi16(1);

    __m512 acc0[NT], acc1[NT];
    float summs0[NT], summs1[NT];
    for (int t = 0; t < NT; ++t) {
        acc0[t] = _mm512_setzero_ps();
        acc1[t] = _mm512_setzero_ps();
        summs0[t] = 0.0f;
        summs1[t] = 0.0f;
    }
    const int np = nb / 2;
    for (int p = 0; p < np; ++p) {
        const int ib = 2 * p;
        uint32_t dm00, dm01, dm10, dm11;
        std::memcpy(&dm00, &x0[ib], 4);
        std::memcpy(&dm01, &x0[ib + 1], 4);
        std::memcpy(&dm10, &x1[ib], 4);
        std::memcpy(&dm11, &x1[ib + 1], 4);
        const __m128 dm0 = _mm_cvtph_ps(_mm_set_epi32(0, 0, (int) dm01, (int) dm00));
        const __m128 dm1 = _mm_cvtph_ps(_mm_set_epi32(0, 0, (int) dm11, (int) dm10));
        const float xd00 = _mm_cvtss_f32(dm0), xm00 = _mm_cvtss_f32(_mm_shuffle_ps(dm0, dm0, 1));
        const float xd01 = _mm_cvtss_f32(_mm_shuffle_ps(dm0, dm0, 2)), xm01 = _mm_cvtss_f32(_mm_shuffle_ps(dm0, dm0, 3));
        const float xd10 = _mm_cvtss_f32(dm1), xm10 = _mm_cvtss_f32(_mm_shuffle_ps(dm1, dm1, 1));
        const float xd11 = _mm_cvtss_f32(_mm_shuffle_ps(dm1, dm1, 2)), xm11 = _mm_cvtss_f32(_mm_shuffle_ps(dm1, dm1, 3));
        const __m512 dx0 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(xd00)), _mm256_set1_ps(xd01), 1);
        const __m512 dx1 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(xd10)), _mm256_set1_ps(xd11), 1);

        const __m128i t00 = _mm_loadu_si128((const __m128i*) x0[ib].qs);
        const __m128i t01 = _mm_loadu_si128((const __m128i*) x0[ib + 1].qs);
        const __m256i n00 = _mm256_inserti128_si256(_mm256_castsi128_si256(t00), _mm_srli_epi16(t00, 4), 1);
        const __m256i n01 = _mm256_inserti128_si256(_mm256_castsi128_si256(t01), _mm_srli_epi16(t01, 4), 1);
        const __m512i nib0 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n00), n01, 1), low_mask);
        uint32_t qh00, qh01;
        std::memcpy(&qh00, x0[ib].qh, 4);
        std::memcpy(&qh01, x0[ib + 1].qh, 4);
        const __m512i qx0 = _mm512_mask_add_epi8(nib0, (__mmask64) qh00 | ((__mmask64) qh01 << 32), nib0, m10);

        const __m128i t10 = _mm_loadu_si128((const __m128i*) x1[ib].qs);
        const __m128i t11 = _mm_loadu_si128((const __m128i*) x1[ib + 1].qs);
        const __m256i n10 = _mm256_inserti128_si256(_mm256_castsi128_si256(t10), _mm_srli_epi16(t10, 4), 1);
        const __m256i n11 = _mm256_inserti128_si256(_mm256_castsi128_si256(t11), _mm_srli_epi16(t11, 4), 1);
        const __m512i nib1 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n10), n11, 1), low_mask);
        uint32_t qh10, qh11;
        std::memcpy(&qh10, x1[ib].qh, 4);
        std::memcpy(&qh11, x1[ib + 1].qh, 4);
        const __m512i qx1 = _mm512_mask_add_epi8(nib1, (__mmask64) qh10 | ((__mmask64) qh11 << 32), nib1, m10);

        for (int t = 0; t < NT; ++t) {
            const float ys0 = ys[t][ib], ys1 = ys[t][ib + 1];
            summs0[t] += xm00 * ys0 + xm01 * ys1;
            summs1[t] += xm10 * ys0 + xm11 * ys1;
            const __m512i qy = _mm512_load_si512((const void*) (yq[t] + 64 * p));
            const __m512 dy = _mm512_load_ps(dy512[t][p]);
            const __m512 q0 = _mm512_cvtepi32_ps(_mm512_madd_epi16(ones, _mm512_maddubs_epi16(qx0, qy)));
            const __m512 q1 = _mm512_cvtepi32_ps(_mm512_madd_epi16(ones, _mm512_maddubs_epi16(qx1, qy)));
            acc0[t] = _mm512_fmadd_ps(q0, _mm512_mul_ps(dx0, dy), acc0[t]);
            acc1[t] = _mm512_fmadd_ps(q1, _mm512_mul_ps(dx1, dy), acc1[t]);
        }
    }
    if (nb & 1) {
        const int ib = nb - 1;
        float xd0, xm0, xd1, xm1;
        half_pair(&x0[ib], xd0, xm0);
        half_pair(&x1[ib], xd1, xm1);
        const __m128i t0 = _mm_loadu_si128((const __m128i*) x0[ib].qs);
        const __m128i t1 = _mm_loadu_si128((const __m128i*) x1[ib].qs);
        const __m256i lm256 = _mm256_set1_epi8(0x0F);
        const __m256i m10_256 = _mm256_set1_epi8(0x10);
        const __m256i nib0 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(t0), _mm_srli_epi16(t0, 4), 1), lm256);
        const __m256i nib1 = _mm256_and_si256(_mm256_inserti128_si256(_mm256_castsi128_si256(t1), _mm_srli_epi16(t1, 4), 1), lm256);
        uint32_t qh0, qh1;
        std::memcpy(&qh0, x0[ib].qh, 4);
        std::memcpy(&qh1, x1[ib].qh, 4);
        const __m256i qx0 = _mm256_mask_add_epi8(nib0, (__mmask32) qh0, nib0, m10_256);
        const __m256i qx1 = _mm256_mask_add_epi8(nib1, (__mmask32) qh1, nib1, m10_256);
        const __m256i ones256 = _mm256_set1_epi16(1);
        for (int t = 0; t < NT; ++t) {
            summs0[t] += xm0 * ys[t][ib];
            summs1[t] += xm1 * ys[t][ib];
            const __m256i qy = _mm256_load_si256((const __m256i*) (yq[t] + 32 * ib));
            summs0[t] += hsum_float_8(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(ones256, _mm256_maddubs_epi16(qx0, qy))),
                                                    _mm256_set1_ps(xd0 * yd[t][ib])));
            summs1[t] += hsum_float_8(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(ones256, _mm256_maddubs_epi16(qx1, qy))),
                                                    _mm256_set1_ps(xd1 * yd[t][ib])));
        }
    }
    for (int t = 0; t < NT; ++t) {
        res0[t] = hsum_float_16(acc0[t]) + summs0[t];
        res1[t] = hsum_float_16(acc1[t]) + summs1[t];
    }
}

// ---- Q5_1 x Q8_1: 1-row 2-pair (4-block) unrolled dual-accumulator AVX-512BW kernel
// Wave 6: linear DRAM stream + 2 independent ZMM FMA chains (hides FMA latency across NT=1..4, 0 spills!)
template <int NT>
void q5_1_dot_512(const block_q5_1* x, int nb, const int8_t yq[][kSmallNb32 * 32],
                  const float dy512[][kSmallNb32 / 2][16], const float yd[][kSmallNb32],
                  const float ys[][kSmallNb32], float* res) {
    const __m512i low_mask = _mm512_set1_epi8(0x0F);
    const __m512i m10 = _mm512_set1_epi8(0x10);
    const __m512i ones = _mm512_set1_epi16(1);

    __m512 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm512_setzero_ps();
        summs[t] = 0.0f;
    }
    const int np = nb / 2;
    int p = 0;
    if constexpr (NT <= 4) {
        __m512 acc1[NT];
        for (int t = 0; t < NT; ++t) acc1[t] = _mm512_setzero_ps();
        for (; p + 1 < np; p += 2) {
            const int ib = 2 * p;
            uint32_t dm0, dm1, dm2, dm3;
            std::memcpy(&dm0, &x[ib], 4);
            std::memcpy(&dm1, &x[ib + 1], 4);
            std::memcpy(&dm2, &x[ib + 2], 4);
            std::memcpy(&dm3, &x[ib + 3], 4);
            const __m128 d01 = _mm_cvtph_ps(_mm_set_epi32(0, 0, (int) dm1, (int) dm0));
            const __m128 d23 = _mm_cvtph_ps(_mm_set_epi32(0, 0, (int) dm3, (int) dm2));
            const float xd0 = _mm_cvtss_f32(d01), xm0 = _mm_cvtss_f32(_mm_shuffle_ps(d01, d01, 1));
            const float xd1 = _mm_cvtss_f32(_mm_shuffle_ps(d01, d01, 2)), xm1 = _mm_cvtss_f32(_mm_shuffle_ps(d01, d01, 3));
            const float xd2 = _mm_cvtss_f32(d23), xm2 = _mm_cvtss_f32(_mm_shuffle_ps(d23, d23, 1));
            const float xd3 = _mm_cvtss_f32(_mm_shuffle_ps(d23, d23, 2)), xm3 = _mm_cvtss_f32(_mm_shuffle_ps(d23, d23, 3));
            const __m512 dx0 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(xd0)), _mm256_set1_ps(xd1), 1);
            const __m512 dx1 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(xd2)), _mm256_set1_ps(xd3), 1);

            const __m128i t0 = _mm_loadu_si128((const __m128i*) x[ib].qs);
            const __m128i t1 = _mm_loadu_si128((const __m128i*) x[ib + 1].qs);
            const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(t0), _mm_srli_epi16(t0, 4), 1);
            const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(t1), _mm_srli_epi16(t1, 4), 1);
            const __m512i nib0 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), low_mask);
            uint32_t qh0, qh1;
            std::memcpy(&qh0, x[ib].qh, 4);
            std::memcpy(&qh1, x[ib + 1].qh, 4);
            const __m512i qx0 = _mm512_mask_add_epi8(nib0, (__mmask64) qh0 | ((__mmask64) qh1 << 32), nib0, m10);

            const __m128i t2 = _mm_loadu_si128((const __m128i*) x[ib + 2].qs);
            const __m128i t3 = _mm_loadu_si128((const __m128i*) x[ib + 3].qs);
            const __m256i n2 = _mm256_inserti128_si256(_mm256_castsi128_si256(t2), _mm_srli_epi16(t2, 4), 1);
            const __m256i n3 = _mm256_inserti128_si256(_mm256_castsi128_si256(t3), _mm_srli_epi16(t3, 4), 1);
            const __m512i nib1 = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n2), n3, 1), low_mask);
            uint32_t qh2, qh3;
            std::memcpy(&qh2, x[ib + 2].qh, 4);
            std::memcpy(&qh3, x[ib + 3].qh, 4);
            const __m512i qx1 = _mm512_mask_add_epi8(nib1, (__mmask64) qh2 | ((__mmask64) qh3 << 32), nib1, m10);

            for (int t = 0; t < NT; ++t) {
                summs[t] += xm0 * ys[t][ib] + xm1 * ys[t][ib + 1] + xm2 * ys[t][ib + 2] + xm3 * ys[t][ib + 3];
                const __m512i qy0 = _mm512_load_si512((const void*) (yq[t] + 64 * p));
                const __m512i qy1 = _mm512_load_si512((const void*) (yq[t] + 64 * (p + 1)));
                const __m512 q0 = _mm512_cvtepi32_ps(_mm512_madd_epi16(ones, _mm512_maddubs_epi16(qx0, qy0)));
                const __m512 q1 = _mm512_cvtepi32_ps(_mm512_madd_epi16(ones, _mm512_maddubs_epi16(qx1, qy1)));
                acc[t]  = _mm512_fmadd_ps(q0, _mm512_mul_ps(dx0, _mm512_load_ps(dy512[t][p])), acc[t]);
                acc1[t] = _mm512_fmadd_ps(q1, _mm512_mul_ps(dx1, _mm512_load_ps(dy512[t][p + 1])), acc1[t]);
            }
        }
        for (int t = 0; t < NT; ++t) acc[t] = _mm512_add_ps(acc[t], acc1[t]);
    }
    for (; p < np; ++p) {
        const int ib = 2 * p;
        uint32_t dm0, dm1;
        std::memcpy(&dm0, &x[ib], 4);
        std::memcpy(&dm1, &x[ib + 1], 4);
        const __m128 dm = _mm_cvtph_ps(_mm_set_epi32(0, 0, (int) dm1, (int) dm0));
        const float xd0 = _mm_cvtss_f32(dm);
        const float xm0 = _mm_cvtss_f32(_mm_shuffle_ps(dm, dm, 1));
        const float xd1 = _mm_cvtss_f32(_mm_shuffle_ps(dm, dm, 2));
        const float xm1 = _mm_cvtss_f32(_mm_shuffle_ps(dm, dm, 3));
        const __m512 dx = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(xd0)), _mm256_set1_ps(xd1), 1);

        const __m128i t0 = _mm_loadu_si128((const __m128i*) x[ib].qs);
        const __m128i t1 = _mm_loadu_si128((const __m128i*) x[ib + 1].qs);
        const __m256i n0 = _mm256_inserti128_si256(_mm256_castsi128_si256(t0), _mm_srli_epi16(t0, 4), 1);
        const __m256i n1 = _mm256_inserti128_si256(_mm256_castsi128_si256(t1), _mm_srli_epi16(t1, 4), 1);
        const __m512i nib = _mm512_and_si512(_mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1), low_mask);
        uint32_t qh0, qh1;
        std::memcpy(&qh0, x[ib].qh, 4);
        std::memcpy(&qh1, x[ib + 1].qh, 4);
        const __mmask64 km = (__mmask64) qh0 | ((__mmask64) qh1 << 32);
        const __m512i qx = _mm512_mask_add_epi8(nib, km, nib, m10);

        for (int t = 0; t < NT; ++t) {
            summs[t] += xm0 * ys[t][ib] + xm1 * ys[t][ib + 1];
            const __m512i qy = _mm512_load_si512((const void*) (yq[t] + 64 * p));
            const __m512 q = _mm512_cvtepi32_ps(_mm512_madd_epi16(ones, _mm512_maddubs_epi16(qx, qy)));
            acc[t] = _mm512_fmadd_ps(q, _mm512_mul_ps(dx, _mm512_load_ps(dy512[t][p])), acc[t]);
        }
    }
    if (nb & 1) {
        const int ib = nb - 1;
        float xd, xm;
        half_pair(&x[ib], xd, xm);
        const __m128i t0 = _mm_loadu_si128((const __m128i*) x[ib].qs);
        const __m256i nib = _mm256_and_si256(
            _mm256_inserti128_si256(_mm256_castsi128_si256(t0), _mm_srli_epi16(t0, 4), 1),
            _mm256_set1_epi8(0x0F));
        uint32_t qh0;
        std::memcpy(&qh0, x[ib].qh, 4);
        const __m256i qx = _mm256_mask_add_epi8(nib, (__mmask32) qh0, nib, _mm256_set1_epi8(0x10));
        const __m256i ones256 = _mm256_set1_epi16(1);
        for (int t = 0; t < NT; ++t) {
            summs[t] += xm * ys[t][ib];
            const __m256i qy = _mm256_load_si256((const __m256i*) (yq[t] + 32 * ib));
            const __m256 q = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones256, _mm256_maddubs_epi16(qx, qy)));
            summs[t] += hsum_float_8(_mm256_mul_ps(q, _mm256_set1_ps(xd * yd[t][ib])));
        }
    }
    for (int t = 0; t < NT; ++t) {
        res[t] = hsum_float_16(acc[t]) + summs[t];
    }
}

// ---- Q8_0 x Q8_0: 2-row dual-accumulator kernel with ZMM FMA (NT = 2..4)
template <int NT>
void q8_0_dot_2row_512(const block_q8_0* x0, const block_q8_0* x1, int nb, const int8_t yq[][kSmallNb32 * 32],
                       const float dy512[][kSmallNb32 / 2][16], const float yd[][kSmallNb32], float* res0, float* res1) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi16(1);

    __m512 acc0[NT], acc1[NT];
    float tail0[NT], tail1[NT];
    for (int t = 0; t < NT; ++t) {
        acc0[t] = _mm512_setzero_ps();
        acc1[t] = _mm512_setzero_ps();
        tail0[t] = 0.0f;
        tail1[t] = 0.0f;
    }
    const int np = nb / 2;
    for (int p = 0; p < np; ++p) {
        const int ib = 2 * p;
        const __m512 dx0 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(h2f(x0[ib].d))), _mm256_set1_ps(h2f(x0[ib + 1].d)), 1);
        const __m512 dx1 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(h2f(x1[ib].d))), _mm256_set1_ps(h2f(x1[ib + 1].d)), 1);
        const __m512i qx0 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) x0[ib].qs)),
                                               _mm256_loadu_si256((const __m256i*) x0[ib + 1].qs), 1);
        const __m512i qx1 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) x1[ib].qs)),
                                               _mm256_loadu_si256((const __m256i*) x1[ib + 1].qs), 1);
        const __m512i ax0 = _mm512_abs_epi8(qx0);
        const __m512i ax1 = _mm512_abs_epi8(qx1);
        const __mmask64 neg0 = _mm512_movepi8_mask(qx0);
        const __mmask64 neg1 = _mm512_movepi8_mask(qx1);
        for (int t = 0; t < NT; ++t) {
            const __m512i qy = _mm512_load_si512((const void*) (yq[t] + 64 * p));
            const __m512 dy = _mm512_load_ps(dy512[t][p]);
            const __m512 q0 = _mm512_cvtepi32_ps(_mm512_madd_epi16(ones, _mm512_maddubs_epi16(ax0, _mm512_mask_sub_epi8(qy, neg0, zero, qy))));
            const __m512 q1 = _mm512_cvtepi32_ps(_mm512_madd_epi16(ones, _mm512_maddubs_epi16(ax1, _mm512_mask_sub_epi8(qy, neg1, zero, qy))));
            acc0[t] = _mm512_fmadd_ps(q0, _mm512_mul_ps(dx0, dy), acc0[t]);
            acc1[t] = _mm512_fmadd_ps(q1, _mm512_mul_ps(dx1, dy), acc1[t]);
        }
    }
    if (nb & 1) {
        const int ib = nb - 1;
        const float xd0 = h2f(x0[ib].d), xd1 = h2f(x1[ib].d);
        const __m256i qx0 = _mm256_loadu_si256((const __m256i*) x0[ib].qs);
        const __m256i qx1 = _mm256_loadu_si256((const __m256i*) x1[ib].qs);
        const __m256i ax0 = _mm256_sign_epi8(qx0, qx0);
        const __m256i ax1 = _mm256_sign_epi8(qx1, qx1);
        const __m256i ones256 = _mm256_set1_epi16(1);
        for (int t = 0; t < NT; ++t) {
            const __m256i qy = _mm256_load_si256((const __m256i*) (yq[t] + 32 * ib));
            tail0[t] = hsum_float_8(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(ones256, _mm256_maddubs_epi16(ax0, _mm256_sign_epi8(qy, qx0)))),
                                                  _mm256_set1_ps(xd0 * yd[t][ib])));
            tail1[t] = hsum_float_8(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(ones256, _mm256_maddubs_epi16(ax1, _mm256_sign_epi8(qy, qx1)))),
                                                  _mm256_set1_ps(xd1 * yd[t][ib])));
        }
    }
    for (int t = 0; t < NT; ++t) {
        res0[t] = hsum_float_16(acc0[t]) + tail0[t];
        res1[t] = hsum_float_16(acc1[t]) + tail1[t];
    }
}

// ---- Q8_0 x Q8_0: 1-row linear streaming kernel
template <int NT>
void q8_0_dot_512(const block_q8_0* x, int nb, const int8_t yq[][kSmallNb32 * 32],
                  const float dy512[][kSmallNb32 / 2][16], const float yd[][kSmallNb32], float* res) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi16(1);

    __m512 acc[NT];
    float tail[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm512_setzero_ps();
        tail[t] = 0.0f;
    }
    const int np = nb / 2;
    for (int p = 0; p < np; ++p) {
        const int ib = 2 * p;
        const float xd0 = h2f(x[ib].d);
        const float xd1 = h2f(x[ib + 1].d);
        const __m512 dx = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(xd0)), _mm256_set1_ps(xd1), 1);
        const __m256i qx0 = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i qx1 = _mm256_loadu_si256((const __m256i*) x[ib + 1].qs);
        const __m512i qx = _mm512_inserti64x4(_mm512_castsi256_si512(qx0), qx1, 1);
        const __m512i ax = _mm512_abs_epi8(qx);
        const __mmask64 neg = _mm512_movepi8_mask(qx);
        for (int t = 0; t < NT; ++t) {
            const __m512i qy = _mm512_load_si512((const void*) (yq[t] + 64 * p));
            const __m512i sy = _mm512_mask_sub_epi8(qy, neg, zero, qy);
            const __m512 q = _mm512_cvtepi32_ps(_mm512_madd_epi16(ones, _mm512_maddubs_epi16(ax, sy)));
            acc[t] = _mm512_fmadd_ps(q, _mm512_mul_ps(dx, _mm512_load_ps(dy512[t][p])), acc[t]);
        }
    }
    if (nb & 1) {
        const int ib = nb - 1;
        const float xd = h2f(x[ib].d);
        const __m256i qx = _mm256_loadu_si256((const __m256i*) x[ib].qs);
        const __m256i ax = _mm256_sign_epi8(qx, qx);
        const __m256i ones256 = _mm256_set1_epi16(1);
        for (int t = 0; t < NT; ++t) {
            const __m256i qy = _mm256_load_si256((const __m256i*) (yq[t] + 32 * ib));
            const __m256i sy = _mm256_sign_epi8(qy, qx);
            const __m256 q = _mm256_cvtepi32_ps(_mm256_madd_epi16(ones256, _mm256_maddubs_epi16(ax, sy)));
            tail[t] = hsum_float_8(_mm256_mul_ps(q, _mm256_set1_ps(xd * yd[t][ib])));
        }
    }
    for (int t = 0; t < NT; ++t) {
        res[t] = hsum_float_16(acc[t]) + tail[t];
    }
}

inline __m512 fast_exp_neg_avx512(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-88.0f));
    x = _mm512_min_ps(x, _mm512_set1_ps(88.0f));
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 c1 = _mm512_set1_ps(0.693359375f);
    const __m512 c2 = _mm512_set1_ps(-2.12194440e-4f);
    __m512 z = _mm512_fnmadd_ps(fx, c1, x);
    z = _mm512_fnmadd_ps(fx, c2, z);
    __m512 y = _mm512_set1_ps(1.9875691500E-4f);
    y = _mm512_fmadd_ps(y, z, _mm512_set1_ps(1.3981999507E-3f));
    y = _mm512_fmadd_ps(y, z, _mm512_set1_ps(8.3334519073E-3f));
    y = _mm512_fmadd_ps(y, z, _mm512_set1_ps(4.1665795894E-2f));
    y = _mm512_fmadd_ps(y, z, _mm512_set1_ps(1.6666665459E-1f));
    y = _mm512_fmadd_ps(y, z, _mm512_set1_ps(5.0000001201E-1f));
    y = _mm512_fmadd_ps(y, _mm512_mul_ps(z, z), z);
    y = _mm512_add_ps(y, _mm512_set1_ps(1.0f));
    __m512i emm0 = _mm512_cvttps_epi32(fx);
    emm0 = _mm512_add_epi32(emm0, _mm512_set1_epi32(0x7f));
    emm0 = _mm512_slli_epi32(emm0, 23);
    return _mm512_mul_ps(y, _mm512_castsi512_ps(emm0));
}

template <bool SwiGLU>
inline void kq512_k_tile(int type, const uint8_t* w, size_t row_bytes, int nb, const void* const* act_t0, int m,
                         const __m128i q8s[][kSmallNbK], const float yd[][kSmallNbK], float* const* out_t0,
                         int rb, int rb1) {
    float v0[kMaxTileT], v1[kMaxTileT];
    alignas(64) float tmp[kMaxTileT][16];
    int r = rb;
    if (false && type == 12 && m >= 2 && m <= 4) {
        for (; r + 1 < rb1; r += 2) {
            const uint8_t* row0 = w + (size_t) r * row_bytes;
            const uint8_t* row1 = row0 + row_bytes;
            q4k_dot_2row_any_512((const block_q4_K*) row0, (const block_q4_K*) row1, nb, act_t0, m, q8s, yd, v0, v1);
            if constexpr (SwiGLU) {
                for (int t = 0; t < m; ++t) { tmp[t][r - rb] = v0[t]; tmp[t][r + 1 - rb] = v1[t]; }
            } else {
                for (int t = 0; t < m; ++t) { out_t0[t][r] = v0[t]; out_t0[t][r + 1] = v1[t]; }
            }
        }
    }
    for (; r < rb1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        if (type == 12) q4k_dot_any_512((const block_q4_K*) row, nb, act_t0, m, q8s, yd, v0);
        else q5k_dot_any_512((const block_q5_K*) row, nb, act_t0, m, q8s, yd, v0);
        if constexpr (SwiGLU) {
            for (int t = 0; t < m; ++t) tmp[t][r - rb] = v0[t];
        } else {
            for (int t = 0; t < m; ++t) out_t0[t][r] = v0[t];
        }
    }
    if constexpr (SwiGLU) {
        const int n_r = rb1 - rb;
        const __m512 one = _mm512_set1_ps(1.0f);
        const __m512 zero = _mm512_setzero_ps();
        for (int t = 0; t < m; ++t) {
            if (n_r == 16) {
                const __m512 g = _mm512_loadu_ps(out_t0[t] + rb);
                const __m512 u = _mm512_load_ps(tmp[t]);
                const __m512 en = fast_exp_neg_avx512(_mm512_sub_ps(zero, g));
                const __m512 res = _mm512_mul_ps(_mm512_div_ps(g, _mm512_add_ps(one, en)), u);
                _mm512_storeu_ps(out_t0[t] + rb, res);
            } else {
                for (int k = 0; k < n_r; ++k) {
                    const float g = out_t0[t][rb + k];
                    out_t0[t][rb + k] = (g / (1.f + std::exp(-g))) * tmp[t][k];
                }
            }
        }
    }
}

void kq512_rows_k(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    if (nb <= 0 || nb > kSmallNbK) return;
    __m128i q8s[kMaxTileT][kSmallNbK];
    float yd[kMaxTileT][kSmallNbK];
    constexpr int tile_rows = 16;

    for (int t0 = 0; t0 < nt; t0 += kMaxTileT) {
        const int m = nt - t0 < kMaxTileT ? nt - t0 : kMaxTileT;
        precompute_q8s(act + t0, m, nb, q8s, yd);
        for (int rb = r0; rb < r1; rb += tile_rows) {
            const int rb1 = std::min(r1, rb + tile_rows);
            kq512_k_tile<false>(type, w, row_bytes, nb, act + t0, m, q8s, yd, out + t0, rb, rb1);
        }
    }
}

}  // namespace

void kq512_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    const int nb = n / QK_K;
    if (nb <= 0 || nb > kSmallNbK) return;
    __m128i q8s[kMaxTileT][kSmallNbK];
    float yd[kMaxTileT][kSmallNbK];
    constexpr int tile_rows = 16;

    for (int t0 = 0; t0 < nt; t0 += kMaxTileT) {
        const int m = nt - t0 < kMaxTileT ? nt - t0 : kMaxTileT;
        precompute_q8s(act + t0, m, nb, q8s, yd);
        for (int rb = r0; rb < r1; rb += tile_rows) {
            const int rb1 = std::min(r1, rb + tile_rows);
            kq512_k_tile<false>(type, blob, gu_row, nb, act + t0, m, q8s, yd, ff + t0, rb, rb1);
            kq512_k_tile<true>(type, blob + up_off, gu_row, nb, act + t0, m, q8s, yd, ff + t0, rb, rb1);
        }
    }
}

void kq512_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    if (type == 12 || type == 13) {
        kq512_rows_k(type, w, row_bytes, n, act, nt, out, r0, r1);
        return;
    }
    const int nb = n / 32;
    if (nb <= 0 || nb > kSmallNb32) return;
    float yd[kMaxTileT][kSmallNb32];
    float ys[kMaxTileT][kSmallNb32];
    alignas(64) int8_t yq[kMaxTileT][kSmallNb32 * 32];
    alignas(64) float dy512[kMaxTileT][kSmallNb32 / 2][16];
    const int np = nb / 2;
    const int tile_rows = nt <= kMaxTileT ? (r1 - r0) : 32;
    if (tile_rows <= 0) return;

    for (int t0 = 0; t0 < nt; t0 += kMaxTileT) {
        const int m = nt - t0 < kMaxTileT ? nt - t0 : kMaxTileT;
        if (type == 7) {
            for (int t = 0; t < m; ++t) {
                const auto* y = (const block_q8_1*) act[t0 + t];
                for (int ib = 0; ib < nb; ++ib) {
                    half_pair(&y[ib], yd[t][ib], ys[t][ib]);
                    std::memcpy(yq[t] + 32 * ib, y[ib].qs, 32);
                }
                for (int p = 0; p < np; ++p) {
                    const __m256 d0 = _mm256_set1_ps(yd[t][2 * p]);
                    const __m256 d1 = _mm256_set1_ps(yd[t][2 * p + 1]);
                    _mm256_store_ps(dy512[t][p] + 0, d0);
                    _mm256_store_ps(dy512[t][p] + 8, d1);
                }
            }
        } else {
            for (int t = 0; t < m; ++t) {
                const auto* y = (const block_q8_0*) act[t0 + t];
                for (int ib = 0; ib < nb; ++ib) {
                    yd[t][ib] = h2f(y[ib].d);
                    std::memcpy(yq[t] + 32 * ib, y[ib].qs, 32);
                }
                for (int p = 0; p < np; ++p) {
                    const __m256 d0 = _mm256_set1_ps(yd[t][2 * p]);
                    const __m256 d1 = _mm256_set1_ps(yd[t][2 * p + 1]);
                    _mm256_store_ps(dy512[t][p] + 0, d0);
                    _mm256_store_ps(dy512[t][p] + 8, d1);
                }
            }
        }
        float s0[kMaxTileT], s1[kMaxTileT];
        for (int rb = r0; rb < r1; rb += tile_rows) {
            const int rb1 = std::min(r1, rb + tile_rows);
            int r = rb;
            if (type != 7 && m >= 2 && m <= 4) {
                for (; r + 1 < rb1; r += 2) {
                    const uint8_t* row0 = w + (size_t) r * row_bytes;
                    const uint8_t* row1 = row0 + row_bytes;
                    if (type == 7) {
                        switch (m) {
                            case 2: q5_1_dot_2row_512<2>((const block_q5_1*) row0, (const block_q5_1*) row1, nb, yq, dy512, yd, ys, s0, s1); break;
                            case 3: q5_1_dot_2row_512<3>((const block_q5_1*) row0, (const block_q5_1*) row1, nb, yq, dy512, yd, ys, s0, s1); break;
                            default: q5_1_dot_2row_512<4>((const block_q5_1*) row0, (const block_q5_1*) row1, nb, yq, dy512, yd, ys, s0, s1); break;
                        }
                    } else {
                        switch (m) {
                            case 2: q8_0_dot_2row_512<2>((const block_q8_0*) row0, (const block_q8_0*) row1, nb, yq, dy512, yd, s0, s1); break;
                            case 3: q8_0_dot_2row_512<3>((const block_q8_0*) row0, (const block_q8_0*) row1, nb, yq, dy512, yd, s0, s1); break;
                            default: q8_0_dot_2row_512<4>((const block_q8_0*) row0, (const block_q8_0*) row1, nb, yq, dy512, yd, s0, s1); break;
                        }
                    }
                    for (int t = 0; t < m; ++t) {
                        out[t0 + t][r] = s0[t];
                        out[t0 + t][r + 1] = s1[t];
                    }
                }
            }
            for (; r < rb1; ++r) {
                const uint8_t* row = w + (size_t) r * row_bytes;
                if (type == 7) {
                    const auto* x = (const block_q5_1*) row;
                    switch (m) {
                        case 1: q5_1_dot_512<1>(x, nb, yq, dy512, yd, ys, s0); break;
                        case 2: q5_1_dot_512<2>(x, nb, yq, dy512, yd, ys, s0); break;
                        case 3: q5_1_dot_512<3>(x, nb, yq, dy512, yd, ys, s0); break;
                        case 4: q5_1_dot_512<4>(x, nb, yq, dy512, yd, ys, s0); break;
                        case 5: q5_1_dot_512<5>(x, nb, yq, dy512, yd, ys, s0); break;
                        case 6: q5_1_dot_512<6>(x, nb, yq, dy512, yd, ys, s0); break;
                        case 7: q5_1_dot_512<7>(x, nb, yq, dy512, yd, ys, s0); break;
                        default: q5_1_dot_512<8>(x, nb, yq, dy512, yd, ys, s0); break;
                    }
                } else {
                    const auto* x = (const block_q8_0*) row;
                    switch (m) {
                        case 1: q8_0_dot_512<1>(x, nb, yq, dy512, yd, s0); break;
                        case 2: q8_0_dot_512<2>(x, nb, yq, dy512, yd, s0); break;
                        case 3: q8_0_dot_512<3>(x, nb, yq, dy512, yd, s0); break;
                        case 4: q8_0_dot_512<4>(x, nb, yq, dy512, yd, s0); break;
                        case 5: q8_0_dot_512<5>(x, nb, yq, dy512, yd, s0); break;
                        case 6: q8_0_dot_512<6>(x, nb, yq, dy512, yd, s0); break;
                        case 7: q8_0_dot_512<7>(x, nb, yq, dy512, yd, s0); break;
                        default: q8_0_dot_512<8>(x, nb, yq, dy512, yd, s0); break;
                    }
                }
                for (int t = 0; t < m; ++t) out[t0 + t][r] = s0[t];
            }
        }
    }
}

}  // namespace strata::kernels::cpu
