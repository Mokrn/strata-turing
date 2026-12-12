#pragma once

#include "strata/core/layer.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace strata::core {

/// Five-plane descriptor for a QSA layer's K/V and Indexer storage:
/// [0] K data, [1] V data, [2] K scales, [3] V scales, [4] Indexer pooled.
struct KvPlaneDescriptor {
    int format = 0;
    int64_t cells = 0;
    int64_t pooled_rows = 0;
    int64_t page_size = 0;
    std::array<void*, 5> ptrs = {nullptr, nullptr, nullptr, nullptr, nullptr};
    std::array<size_t, 5> bytes = {0, 0, 0, 0, 0};
    /// Bytes per (cell, head) row for planes [0..3] (0 when plane is unused).
    std::array<int64_t, 4> row_bytes = {0, 0, 0, 0};
};

/// Deep storage operations over QsaState.
/// Zero-overhead abstraction: all format dispatch stays on the host / graph-capture side.
namespace qsa_storage {

inline size_t idx_elem_bytes(const QsaState& st) {
    return st.idx_pooled_f16 ? sizeof(uint16_t) : sizeof(float);
}

inline bool idx_owned(const QsaState& st) {
    return !st.idx_peer_owned;
}

inline size_t idx_pooled_prefix_bytes(const QsaState& st, int64_t tokens, int64_t idx_block,
                                      int64_t idx_dim, bool include_spare) {
    if (st.idx_peer_owned || tokens <= 0 || idx_block <= 0 || idx_dim <= 0) return 0;
    const int64_t rows = include_spare ? (tokens / idx_block + 1) : (tokens / idx_block);
    return (size_t) rows * (size_t) idx_dim * idx_elem_bytes(st);
}

inline strata::kernels::QsaIndexerBuffers idx_buffers(const QsaState& st) {
    return strata::kernels::QsaIndexerBuffers{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos,
                                              st.idx_pooled_f16};
}

/// IEEE-754 round-to-nearest-even FP32 -> FP16 helper used when restoring saved FP32 `dead` rows
/// into an FP16 `idx_pooled` table.
uint16_t f32_to_f16(float v);

/// Describe all 5 storage planes for snapshot save/restore, validation, and hashing.
/// `resident_only = true` selects VRAM slots even when `st.kv_mode != 0`.
bool describe_planes(const QsaState& st, const ModelGeometry& g, int64_t upto_cells,
                     bool include_indexer, bool resident_only, KvPlaneDescriptor& out,
                     std::string& error);

/// Restore a saved host FP32 `dead` row into `st.idx_pooled[row]` (handling FP16 encoding internally).
/// No-op when `st.idx_peer_owned`.
using DeviceCopyFn = std::function<bool(void* dst, const void* src, size_t bytes, std::string& err)>;
bool idx_restore_dead_row(const QsaState& st, size_t row, int64_t idx_dim,
                          const float* dead_host_f32, const DeviceCopyFn& copy_fn,
                          std::string& error);

/// Copy the moving spare `dead` row from `src` to `dst` at `row` (handling FP16 vs FP32 internally).
/// No-op when `dst.idx_peer_owned`.
bool idx_copy_dead_row(const QsaState& dst, const QsaState& src, size_t row, int64_t idx_dim,
                       size_t dead_bytes, const DeviceCopyFn& copy_fn, std::string& error);

/// Zero-overhead batched KV append dispatch (identical kernel launches to inline 4-way branches).
void append_kv_steps(const QsaState& st, const int32_t* step_b, const float* kcur, const float* vcur,
                     int n_kv_hd, int n_tokens, const strata::kernels::QsaShapes& s, void* stream);

/// Zero-overhead single-token KV append dispatch.
void append_kv_step(const QsaState& st, const int32_t* step_t, const float* kcur, const float* vcur,
                    const strata::kernels::QsaShapes& s, void* stream);

}  // namespace qsa_storage
}  // namespace strata::core
