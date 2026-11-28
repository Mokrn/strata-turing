// src/kernels/cpu/kq_avx512bw.cpp - Non-VNNI AVX-512F+BW+DQ+VL expert kernels for Unsloth UD-Q4_K_XL
// (Q4_K & Q5_K gate/up against Q8_K; Q5_1 & Q8_0 down against Q8_1 / Q8_0).
//
// Designed for Skylake-X/W (Xeon W-21xx, i9-79xx/99xx) and Cascade Lake (W-22xx) CPUs that support
// AVX-512F + BW + DQ + VL without AVX-512 VNNI or VBMI:
//   - Processes 64 elements per ZMM instruction (2x AVX2 width) using _mm512_maddubs_epi16 + _mm512_madd_epi16.
//   - Uses 32 ZMM registers to eliminate register spills across multi-token batches up to NT = 8.
//   - Uses native AVX-512BW 64-bit mask ops (__mmask64) for Q5_K / Q5_1 high-bit unpacking and Q8_0 sign negation.
//   - Pre-packs contiguous 64-byte activation blocks and broadcast scales once per tile for Q5_1 / Q8_0 down rows.
//   - Q4_K and Q5_K fold int32 lanes before float FMA, remaining bit-exact against kq256 / ggml-cpu AVX2 vec_dot.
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

// ---- Q4_K x Q8_K: 64 elements per ZMM, bit-exact against kq256 / ggml-cpu AVX2 vec_dot
template <int NT>
void q4k_dot_nt_512(const block_q4_K* x, int nb, const void* const* act,
                    const __m128i q8s[][kSmallNbK], const float yd[][kSmallNbK], float* res) {
    const __m512i m4 = _mm512_set1_epi8(0xF);
    const __m512i sh0 = _mm512_load_si512((const __m512i*) k_shuffle + 0);
    const __m512i sh1 = _mm512_load_si512((const __m512i*) k_shuffle + 1);
    const __m512i sh2 = _mm512_load_si512((const __m512i*) k_shuffle + 2);
    const __m512i sh3 = _mm512_load_si512((const __m512i*) k_shuffle + 3);
    const __m512i sh[4] = {sh0, sh1, sh2, sh3};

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
            const __m128i prod = _mm_madd_epi16(mins, q8s[t][i]);
            acc_m[t] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[t]);
        }
        const uint8_t* q4 = x[i].qs;
        const int off = i * (int) sizeof(block_q8_K) + (int) offsetof(block_q8_K, qs);
        __m512i sumi[NT];
        // j = 0 initializes sumi[t] directly (saves NT vpxord + NT vpaddd)
        {
            const __m256i q4bits = _mm256_loadu_si256((const __m256i*) q4);
            const __m512i q4_64 = _mm512_and_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(q4bits), _mm256_srli_epi16(q4bits, 4), 1), m4);
            const __m512i sc64 = _mm512_shuffle_epi8(scales512, sh[0]);
            for (int t = 0; t < NT; ++t) {
                const __m512i q8_64 = _mm512_loadu_si512((const void*) ((const uint8_t*) act[t] + off));
                sumi[t] = _mm512_madd_epi16(sc64, _mm512_maddubs_epi16(q4_64, q8_64));
            }
        }
        for (int j = 1; j < QK_K / 64; ++j) {
            const __m256i q4bits = _mm256_loadu_si256((const __m256i*) (q4 + 32 * j));
            const __m512i q4_64 = _mm512_and_si512(
                _mm512_inserti64x4(_mm512_castsi256_si512(q4bits), _mm256_srli_epi16(q4bits, 4), 1), m4);
            const __m512i sc64 = _mm512_shuffle_epi8(scales512, sh[j]);
            const int qoff = off + 64 * j;
            for (int t = 0; t < NT; ++t) {
                const __m512i q8_64 = _mm512_loadu_si512((const void*) ((const uint8_t*) act[t] + qoff));
                sumi[t] = _mm512_add_epi32(sumi[t], _mm512_madd_epi16(sc64, _mm512_maddubs_epi16(q4_64, q8_64)));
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

// ---- Q5_K x Q8_K: 64 elements per ZMM with native AVX-512BW mask high-bit unpack, bit-exact against kq256
template <int NT>
void q5k_dot_nt_512(const block_q5_K* x, int nb, const void* const* act,
                    const __m128i q8s[][kSmallNbK], const float yd[][kSmallNbK], float* res) {
    const __m512i m4 = _mm512_set1_epi8(0xF);
    const __m512i m10 = _mm512_set1_epi8(0x10);
    const __m128i mzero = _mm_setzero_si128();
    const __m512i sh0 = _mm512_load_si512((const __m512i*) k_shuffle + 0);
    const __m512i sh1 = _mm512_load_si512((const __m512i*) k_shuffle + 1);
    const __m512i sh2 = _mm512_load_si512((const __m512i*) k_shuffle + 2);
    const __m512i sh3 = _mm512_load_si512((const __m512i*) k_shuffle + 3);
    const __m512i sh[4] = {sh0, sh1, sh2, sh3};

    __m256 acc[NT];
    float summs[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm256_setzero_ps();
        summs[t] = 0.0f;
    }
    for (int i = 0; i < nb; ++i) {
        float xd, xdmin;
        half_pair(&x[i], xd, xdmin);
        __m512i scales512;
        __m128i mins;
        unpack_k4_scales_mins_512(x[i].scales, scales512, mins);
        for (int t = 0; t < NT; ++t) {
            const float dmin = -yd[t][i] * xdmin;
            const __m128i prod = _mm_madd_epi16(mins, q8s[t][i]);
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs[t] += dmin * (float) _mm_extract_epi32(hsum, 0);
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
        res[t] = hsum_float_8(acc[t]) + summs[t];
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

// ---- Q5_1 x Q8_1: 2 blocks (64 elements) per ZMM, prepacked contiguous yq + dy512, mask high-bit unpack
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
    for (int p = 0; p < np; ++p) {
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
            const __m256 p = _mm256_mul_ps(q, _mm256_set1_ps(xd * yd[t][ib]));
            summs[t] += hsum_float_8(p);
        }
    }
    for (int t = 0; t < NT; ++t) {
        res[t] = hsum_float_16(acc[t]) + summs[t];
    }
}

// ---- Q8_0 x Q8_0: 2 blocks (64 elements) per ZMM, abs + mask_sub_epi8 (no vpsignb in AVX-512)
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
    float v[kMaxTileT];
    alignas(64) float tmp[kMaxTileT][16];
    for (int r = rb; r < rb1; ++r) {
        const uint8_t* row = w + (size_t) r * row_bytes;
        if (type == 12) q4k_dot_any_512((const block_q4_K*) row, nb, act_t0, m, q8s, yd, v);
        else q5k_dot_any_512((const block_q5_K*) row, nb, act_t0, m, q8s, yd, v);
        if constexpr (SwiGLU) {
            for (int t = 0; t < m; ++t) tmp[t][r - rb] = v[t];
        } else {
            for (int t = 0; t < m; ++t) out_t0[t][r] = v[t];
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
        float s[kMaxTileT];
        for (int rb = r0; rb < r1; rb += tile_rows) {
            const int rb1 = std::min(r1, rb + tile_rows);
            for (int r = rb; r < rb1; ++r) {
                const uint8_t* row = w + (size_t) r * row_bytes;
                if (type == 7) {
                    const auto* x = (const block_q5_1*) row;
                    switch (m) {
                        case 1: q5_1_dot_512<1>(x, nb, yq, dy512, yd, ys, s); break;
                        case 2: q5_1_dot_512<2>(x, nb, yq, dy512, yd, ys, s); break;
                        case 3: q5_1_dot_512<3>(x, nb, yq, dy512, yd, ys, s); break;
                        case 4: q5_1_dot_512<4>(x, nb, yq, dy512, yd, ys, s); break;
                        case 5: q5_1_dot_512<5>(x, nb, yq, dy512, yd, ys, s); break;
                        case 6: q5_1_dot_512<6>(x, nb, yq, dy512, yd, ys, s); break;
                        case 7: q5_1_dot_512<7>(x, nb, yq, dy512, yd, ys, s); break;
                        default: q5_1_dot_512<8>(x, nb, yq, dy512, yd, ys, s); break;
                    }
                } else {
                    const auto* x = (const block_q8_0*) row;
                    switch (m) {
                        case 1: q8_0_dot_512<1>(x, nb, yq, dy512, yd, s); break;
                        case 2: q8_0_dot_512<2>(x, nb, yq, dy512, yd, s); break;
                        case 3: q8_0_dot_512<3>(x, nb, yq, dy512, yd, s); break;
                        case 4: q8_0_dot_512<4>(x, nb, yq, dy512, yd, s); break;
                        case 5: q8_0_dot_512<5>(x, nb, yq, dy512, yd, s); break;
                        case 6: q8_0_dot_512<6>(x, nb, yq, dy512, yd, s); break;
                        case 7: q8_0_dot_512<7>(x, nb, yq, dy512, yd, s); break;
                        default: q8_0_dot_512<8>(x, nb, yq, dy512, yd, s); break;
                    }
                }
                for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
            }
        }
    }
}

}  // namespace strata::kernels::cpu
