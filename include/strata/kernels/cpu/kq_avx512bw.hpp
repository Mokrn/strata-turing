// include/strata/kernels/cpu/kq_avx512bw.hpp - AVX-512F+BW+DQ+VL (no VNNI/VBMI required) multi-token
// expert kernels for Unsloth UD-Q4_K_XL (Q4_K & Q5_K gate/up against Q8_K; Q5_1 & Q8_0 down against Q8_1 / Q8_0).
// Targets Skylake-X/W (e.g. Xeon W-2135 / W-2170B), Cascade Lake (W-22xx), and newer AVX-512 CPUs.
// See src/kernels/cpu/kq_avx512bw.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.
/// Supports Q4_K (12) and Q5_K (13). Bit-exact against kq256_gu_rows / ggml-cpu AVX2 vec_dot for every token.
void kq512_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);

/// out[t][r] = w_r . a[t], rows [r0, r1). Supports Q4_K (12), Q5_K (13), Q5_1 (7), Q8_0 (8).
void kq512_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

}  // namespace strata::kernels::cpu
