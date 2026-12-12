#include "strata/core/qsa_storage.hpp"

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cstring>
#include <limits>
#include <vector>

namespace strata::core::qsa_storage {
namespace {

bool mul_checked(size_t& out, std::initializer_list<uint64_t> factors) {
    uint64_t v = 1;
    for (uint64_t f : factors) {
        if (f == 0) { out = 0; return true; }
        if (v > std::numeric_limits<size_t>::max() / f) return false;
        v *= f;
    }
    out = (size_t) v;
    return true;
}

}  // namespace

uint16_t f32_to_f16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = (int) ((u >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        const uint32_t shift = (uint32_t) (14 - exp);
        const uint32_t sig = mant | 0x800000u;
        uint32_t quot = sig >> shift;
        const uint32_t rem = sig & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (quot & 1u))) ++quot;
        return (uint16_t) (sign | quot);
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u | (mant ? 1u : 0u));
    const uint32_t r = mant + 0x0fffu + ((mant >> 13) & 1u);
    return (r & 0x800000u) ? (uint16_t) (sign | ((uint32_t) (exp + 1) << 10))
                           : (uint16_t) (sign | ((uint32_t) exp << 10) | (r >> 13));
}

bool describe_planes(const QsaState& st, const ModelGeometry& g, int64_t upto_cells,
                     bool include_indexer, bool resident_only, KvPlaneDescriptor& out,
                     std::string& error) {
    const strata::kernels::QsaShapes s = strata::kernels::qsa_real_shapes();
    const bool int8_keys = st.kv_int8 || st.kv_hybrid;
    if (upto_cells < 0 || s.page_size <= 0 || s.idx_block <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0 ||
        (int8_keys && !st.kv_q4 && (g.head_dim % 64) != 0)) {
        error = "qsa_storage: invalid K/V geometry";
        return false;
    }
    const int64_t cells = ((upto_cells + s.page_size - 1) / s.page_size) * s.page_size;
    const int64_t q4_row = (int64_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim);
    const int64_t sc_row = (int8_keys && !st.kv_q4) ? (g.head_dim / 64) * 2 : 0;
    const int64_t k_row = st.kv_q4 ? q4_row : (g.head_dim * (int8_keys ? 1 : 2));
    const int64_t v_row = (st.kv_q4 || st.kv_hybrid) ? q4_row : k_row;
    const int64_t v_sc_row = st.kv_hybrid ? 0 : sc_row;

    const bool has_idx = include_indexer && !st.idx_peer_owned;
    const int64_t pooled = has_idx && upto_cells > 0 ? upto_cells / s.idx_block + 1 : 0;
    const int rotated = (st.kv_rot && !st.kv_q4 && !st.kv_hybrid ? 16 : 0) | (st.idx_pooled_f16 ? 32 : 0);

    out = KvPlaneDescriptor{};
    out.format = (st.kv_hybrid ? 3 : qsa_kv_format(st)) + rotated;
    out.cells = cells;
    out.pooled_rows = pooled;
    out.page_size = s.page_size;
    out.row_bytes = {k_row, v_row, sc_row, v_sc_row};

    if (!mul_checked(out.bytes[0], {(uint64_t) cells, (uint64_t) g.n_head_kv, (uint64_t) k_row}) ||
        !mul_checked(out.bytes[1], {(uint64_t) cells, (uint64_t) g.n_head_kv, (uint64_t) v_row}) ||
        !mul_checked(out.bytes[2], {(uint64_t) cells, (uint64_t) g.n_head_kv, (uint64_t) sc_row}) ||
        !mul_checked(out.bytes[3], {(uint64_t) cells, (uint64_t) g.n_head_kv, (uint64_t) v_sc_row}) ||
        !mul_checked(out.bytes[4], {(uint64_t) pooled, (uint64_t) g.idx_key_dim, (uint64_t) idx_elem_bytes(st)})) {
        error = "qsa_storage: K/V or indexer byte count overflow";
        return false;
    }

    const bool host = st.kv_mode != 0 && !resident_only;
    if (st.kv_hybrid) {
        out.ptrs = {host ? st.host.k_q : st.k_q, host ? st.host.v_q4 : st.v_q4,
                    host ? st.host.k_scale : st.k_scale, nullptr, st.idx_pooled};
    } else if (st.kv_q4) {
        out.ptrs = {host ? st.host.k_q4 : st.k_q4, host ? st.host.v_q4 : st.v_q4,
                    nullptr, nullptr, st.idx_pooled};
    } else if (st.kv_int8) {
        out.ptrs = {host ? st.host.k_q : st.k_q, host ? st.host.v_q : st.v_q,
                    host ? st.host.k_scale : st.k_scale, host ? st.host.v_scale : st.v_scale, st.idx_pooled};
    } else {
        out.ptrs = {host ? st.host.k_pool : st.k_pool, host ? st.host.v_pool : st.v_pool,
                    nullptr, nullptr, st.idx_pooled};
    }
    return true;
}

bool idx_restore_dead_row(const QsaState& st, size_t row, int64_t idx_dim,
                          const float* dead_host_f32, const DeviceCopyFn& copy_fn,
                          std::string& error) {
    if (st.idx_peer_owned || idx_dim <= 0) return true;
    if (st.idx_pooled_f16) {
        std::vector<uint16_t> h16((size_t) idx_dim);
        for (int64_t k = 0; k < idx_dim; ++k) h16[(size_t) k] = f32_to_f16(dead_host_f32[k]);
        return copy_fn(reinterpret_cast<uint16_t*>(st.idx_pooled) + row * (size_t) idx_dim,
                       h16.data(), h16.size() * sizeof(uint16_t), error);
    }
    return copy_fn(st.idx_pooled + row * (size_t) idx_dim, dead_host_f32,
                   (size_t) idx_dim * sizeof(float), error);
}

bool idx_copy_dead_row(const QsaState& dst, const QsaState& src, size_t row, int64_t idx_dim,
                       size_t dead_bytes, const DeviceCopyFn& copy_fn, std::string& error) {
    if (dst.idx_peer_owned || idx_dim <= 0) return true;
    if (dst.idx_pooled_f16) {
        return copy_fn(reinterpret_cast<uint16_t*>(dst.idx_pooled) + row * (size_t) idx_dim,
                       reinterpret_cast<const uint16_t*>(src.idx_pooled) + row * (size_t) idx_dim,
                       (size_t) idx_dim * sizeof(uint16_t), error);
    }
    return copy_fn(dst.idx_pooled + row * (size_t) idx_dim, src.idx_dead, dead_bytes, error);
}

void append_kv_steps(const QsaState& st, const int32_t* step_b, const float* kcur, const float* vcur,
                     int n_kv_hd, int n_tokens, const strata::kernels::QsaShapes& s, void* stream) {
    using namespace strata::kernels;
    if (st.kv_hybrid) {
        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
        const bool mirror = st.host.present();
        kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_b, kStepCount,
                           kcur, kcur, n_kv_hd, n_tokens, s, stream, mirror ? &hk : nullptr);
        kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_b, kStepCount, n_tokens, vcur, vcur, s, stream,
                           mirror ? &hv : nullptr);
    } else if (st.kv_q4) {
        kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_b, kStepCount, n_tokens, kcur, vcur, s, stream,
                           &st.host);
    } else if (st.kv_int8) {
        kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_b, kStepCount,
                           kcur, vcur, n_kv_hd, n_tokens, s, stream, &st.host);
    } else {
        for (int i = 0; i < n_tokens; ++i)
            kv_append_step(st.k_pool, st.v_pool, st.page_table, step_b + i * kStepCount,
                           kcur + (size_t) i * (size_t) n_kv_hd, vcur + (size_t) i * (size_t) n_kv_hd, s, stream,
                           &st.host);
    }
}

void append_kv_step(const QsaState& st, const int32_t* step_t, const float* kcur, const float* vcur,
                    const strata::kernels::QsaShapes& s, void* stream) {
    using namespace strata::kernels;
    if (st.kv_hybrid) {
        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
        const bool mirror = st.host.present();
        kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t,
                          kcur, kcur, s, stream, mirror ? &hk : nullptr);
        kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vcur, vcur, s, stream,
                          mirror ? &hv : nullptr);
    } else if (st.kv_q4) {
        kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kcur, vcur, s, stream, &st.host);
    } else if (st.kv_int8) {
        kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t, kcur, vcur, s, stream,
                          &st.host);
    } else {
        kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kcur, vcur, s, stream, &st.host);
    }
}

}  // namespace strata::core::qsa_storage
