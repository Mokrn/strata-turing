// Unit tests for QsaStorage (deep storage module over QsaState).
// Pure CPU test: requires no GPU and no model weights (runs with CUDA_VISIBLE_DEVICES=-1).
#include "strata/core/qsa_storage.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/kv_q4.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

strata::core::ModelGeometry make_geom() {
    strata::core::ModelGeometry g{};
    g.n_head_kv = 4;
    g.head_dim = 256;
    g.idx_key_dim = 64;
    return g;
}

strata::core::QsaState make_tagged_state() {
    strata::core::QsaState st{};
    // Distinct non-null sentinel addresses (never dereferenced in describe_planes)
    st.k_pool = reinterpret_cast<uint16_t*>(0x1001);
    st.v_pool = reinterpret_cast<uint16_t*>(0x1002);
    st.k_q = reinterpret_cast<int8_t*>(0x1003);
    st.v_q = reinterpret_cast<int8_t*>(0x1004);
    st.k_scale = reinterpret_cast<uint16_t*>(0x1005);
    st.v_scale = reinterpret_cast<uint16_t*>(0x1006);
    st.k_q4 = reinterpret_cast<uint8_t*>(0x1007);
    st.v_q4 = reinterpret_cast<uint8_t*>(0x1008);
    st.host.k_pool = reinterpret_cast<uint16_t*>(0x2001);
    st.host.v_pool = reinterpret_cast<uint16_t*>(0x2002);
    st.host.k_q = reinterpret_cast<int8_t*>(0x2003);
    st.host.v_q = reinterpret_cast<int8_t*>(0x2004);
    st.host.k_scale = reinterpret_cast<uint16_t*>(0x2005);
    st.host.v_scale = reinterpret_cast<uint16_t*>(0x2006);
    st.host.k_q4 = reinterpret_cast<uint8_t*>(0x2007);
    st.host.v_q4 = reinterpret_cast<uint8_t*>(0x2008);
    st.idx_pooled = reinterpret_cast<float*>(0x3001);
    st.idx_tail = reinterpret_cast<float*>(0x3002);
    st.idx_dead = reinterpret_cast<float*>(0x3003);
    st.idx_block_pos = reinterpret_cast<int32_t*>(0x3004);
    return st;
}

void test_describe_planes_formats() {
    using namespace strata::core;
    const ModelGeometry g = make_geom();
    const auto s = strata::kernels::qsa_real_shapes();
    const int64_t upto = s.page_size + 1;
    const int64_t expected_cells = (s.page_size == 1) ? 2 : 2 * s.page_size;
    const int64_t q4_row = (int64_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim);
    const int64_t expected_pooled = upto / s.idx_block + 1;
    std::string err;
    KvPlaneDescriptor d;

    // 1. FP16 + kv_rot + FP32 indexer
    {
        QsaState st = make_tagged_state();
        st.kv_rot = true;
        check(qsa_storage::describe_planes(st, g, upto, true, false, d, err), "fp16 describe_planes");
        check(d.format == 0 + 16, "fp16+rot format");
        check(d.cells == expected_cells, "fp16 cells rounded");
        check(d.pooled_rows == expected_pooled, "fp16 pooled_rows");
        check(d.row_bytes[0] == g.head_dim * 2 && d.row_bytes[1] == g.head_dim * 2, "fp16 row_bytes");
        check(d.row_bytes[2] == 0 && d.row_bytes[3] == 0, "fp16 no scales");
        check(d.bytes[0] == (size_t) expected_cells * g.n_head_kv * (size_t) (g.head_dim * 2), "fp16 k bytes");
        check(d.bytes[4] == (size_t) expected_pooled * g.idx_key_dim * sizeof(float), "fp32 idx bytes");
        check(d.ptrs[0] == st.k_pool && d.ptrs[1] == st.v_pool && d.ptrs[4] == st.idx_pooled, "fp16 vram ptrs");
    }

    // 2. INT8 + FP16 indexer + host-streamed vs resident_only
    {
        QsaState st = make_tagged_state();
        st.kv_int8 = true;
        st.kv_rot = true;
        st.idx_pooled_f16 = true;
        st.kv_mode = 1;
        check(qsa_storage::describe_planes(st, g, upto, true, false, d, err), "int8 host describe_planes");
        check(d.format == 1 + 16 + 32, "int8+rot+idx16 format");
        check(d.row_bytes[0] == g.head_dim && d.row_bytes[1] == g.head_dim, "int8 kv row_bytes");
        check(d.row_bytes[2] == (g.head_dim / 64) * 2 && d.row_bytes[3] == (g.head_dim / 64) * 2, "int8 scale row_bytes");
        check(d.bytes[4] == (size_t) expected_pooled * g.idx_key_dim * sizeof(uint16_t), "fp16 idx bytes");
        check(d.ptrs[0] == st.host.k_q && d.ptrs[1] == st.host.v_q &&
                  d.ptrs[2] == st.host.k_scale && d.ptrs[3] == st.host.v_scale,
              "int8 host ptrs");

        check(qsa_storage::describe_planes(st, g, upto, true, true, d, err), "int8 resident_only describe_planes");
        check(d.ptrs[0] == st.k_q && d.ptrs[1] == st.v_q &&
                  d.ptrs[2] == st.k_scale && d.ptrs[3] == st.v_scale,
              "int8 resident_only vram ptrs");
    }

    // 3. Q4 (kv_rot ignored) + idx_peer_owned=true
    {
        QsaState st = make_tagged_state();
        st.kv_q4 = true;
        st.kv_rot = true;
        st.idx_pooled_f16 = true;
        st.idx_peer_owned = true;
        check(qsa_storage::describe_planes(st, g, upto, true, false, d, err), "q4 peer_owned describe_planes");
        check(d.format == 2 + 32, "q4 format ignores kv_rot bit");
        check(d.row_bytes[0] == q4_row && d.row_bytes[1] == q4_row && d.row_bytes[2] == 0 && d.row_bytes[3] == 0,
              "q4 row_bytes");
        check(d.pooled_rows == 0 && d.bytes[4] == 0, "peer_owned zeroes pooled_rows and bytes[4]");
        check(d.ptrs[0] == st.k_q4 && d.ptrs[1] == st.v_q4 && d.ptrs[2] == nullptr && d.ptrs[3] == nullptr,
              "q4 ptrs");
    }

    // 4. K8V4 hybrid
    {
        QsaState st = make_tagged_state();
        st.kv_hybrid = true;
        st.kv_rot = true;
        check(qsa_storage::describe_planes(st, g, upto, false, false, d, err), "hybrid describe_planes");
        check(d.format == 3, "hybrid format is 3 and ignores kv_rot");
        check(d.row_bytes[0] == g.head_dim && d.row_bytes[1] == q4_row &&
                  d.row_bytes[2] == (g.head_dim / 64) * 2 && d.row_bytes[3] == 0,
              "hybrid row_bytes");
        check(d.pooled_rows == 0 && d.bytes[4] == 0, "include_indexer=false zeroes idx plane");
        check(d.ptrs[0] == st.k_q && d.ptrs[1] == st.v_q4 && d.ptrs[2] == st.k_scale && d.ptrs[3] == nullptr,
              "hybrid ptrs");
    }

    // 5. Invalid geometry rejected
    {
        QsaState st = make_tagged_state();
        st.kv_int8 = true;
        ModelGeometry bad_g = g;
        bad_g.head_dim = 96;  // not a multiple of 64
        err.clear();
        check(!qsa_storage::describe_planes(st, bad_g, 64, true, false, d, err) && !err.empty(),
              "int8 head_dim % 64 != 0 rejected");
        err.clear();
        check(!qsa_storage::describe_planes(st, g, -1, true, false, d, err) && !err.empty(),
              "negative upto_cells rejected");
    }
}

void test_idx_helpers() {
    using namespace strata::core;
    QsaState st = make_tagged_state();

    check(qsa_storage::idx_owned(st), "owned by default");
    check(qsa_storage::idx_elem_bytes(st) == 4, "fp32 elem bytes");
    check(qsa_storage::idx_pooled_prefix_bytes(st, 128, 64, 64, false) == 2 * 64 * 4, "fp32 prefix no spare");
    check(qsa_storage::idx_pooled_prefix_bytes(st, 128, 64, 64, true) == 3 * 64 * 4, "fp32 prefix with spare");
    check(qsa_storage::idx_pooled_prefix_bytes(st, 0, 64, 64, true) == 0, "0 tokens prefix is 0");

    st.idx_pooled_f16 = true;
    check(qsa_storage::idx_elem_bytes(st) == 2, "fp16 elem bytes");
    check(qsa_storage::idx_pooled_prefix_bytes(st, 128, 64, 64, true) == 3 * 64 * 2, "fp16 prefix with spare");

    st.idx_peer_owned = true;
    check(!qsa_storage::idx_owned(st), "peer_owned is not owned");
    check(qsa_storage::idx_pooled_prefix_bytes(st, 128, 64, 64, true) == 0, "peer_owned prefix is 0");

    const auto ib = qsa_storage::idx_buffers(st);
    check(ib.tail == st.idx_tail && ib.dead == st.idx_dead && ib.pooled == st.idx_pooled &&
              ib.block_pos == st.idx_block_pos && ib.pooled_f16 == st.idx_pooled_f16,
          "idx_buffers forwards all fields");
}

void test_f32_to_f16() {
    using strata::core::qsa_storage::f32_to_f16;
    check(f32_to_f16(0.0f) == 0x0000u, "+0.0f");
    check(f32_to_f16(-0.0f) == 0x8000u, "-0.0f");
    check(f32_to_f16(1.0f) == 0x3c00u, "1.0f");
    check(f32_to_f16(-1.0f) == 0xbc00u, "-1.0f");
    check(f32_to_f16(1.5f) == 0x3e00u, "1.5f");
    check(f32_to_f16(65504.0f) == 0x7bffu, "max finite fp16");
    check(f32_to_f16(std::numeric_limits<float>::infinity()) == 0x7c00u, "+inf");
    check(f32_to_f16(-std::numeric_limits<float>::infinity()) == 0xfc00u, "-inf");
    const uint16_t nan16 = f32_to_f16(std::numeric_limits<float>::quiet_NaN());
    check((nan16 & 0x7c00u) == 0x7c00u && (nan16 & 0x03ffu) != 0, "NaN");
    check(f32_to_f16(std::ldexp(1.0f, -14)) == 0x0400u, "min normal 2^-14");
    check(f32_to_f16(std::ldexp(1.0f, -24)) == 0x0001u, "min subnormal 2^-24");
    check(f32_to_f16(-1e-10f) == 0x8000u, "negative underflow keeps sign");
    // Round-to-nearest-even ties
    check(f32_to_f16(1.0f + std::ldexp(1.0f, -11)) == 0x3c00u, "tie to even down");
    check(f32_to_f16(1.0f + std::ldexp(1.0f, -10) + std::ldexp(1.0f, -11)) == 0x3c02u, "tie to even up");
}

void test_idx_dead_row_ops() {
    using namespace strata::core;
    constexpr int64_t dim = 4;
    const float dead_src[dim] = {1.0f, -1.5f, 0.0f, 65504.0f};
    std::string err;
    int copy_calls = 0;
    const qsa_storage::DeviceCopyFn mock_copy = [&](void* dst, const void* src, size_t bytes, std::string&) {
        ++copy_calls;
        std::memcpy(dst, src, bytes);
        return true;
    };

    // FP16 restore into row 1
    {
        std::vector<uint16_t> buf(2 * dim, 0xaaaa);
        QsaState st{};
        st.idx_pooled = reinterpret_cast<float*>(buf.data());
        st.idx_pooled_f16 = true;
        copy_calls = 0;
        check(qsa_storage::idx_restore_dead_row(st, 1, dim, dead_src, mock_copy, err), "fp16 restore ok");
        check(copy_calls == 1, "fp16 restore invokes copy once");
        check(buf[0] == 0xaaaa && buf[dim + 0] == 0x3c00u && buf[dim + 1] == 0xbe00u &&
                  buf[dim + 2] == 0x0000u && buf[dim + 3] == 0x7bffu,
              "fp16 restore values exact");
    }

    // FP32 restore into row 1
    {
        std::vector<float> buf(2 * dim, -9.0f);
        QsaState st{};
        st.idx_pooled = buf.data();
        copy_calls = 0;
        check(qsa_storage::idx_restore_dead_row(st, 1, dim, dead_src, mock_copy, err), "fp32 restore ok");
        check(copy_calls == 1 && buf[0] == -9.0f && buf[dim + 1] == -1.5f && buf[dim + 3] == 65504.0f,
              "fp32 restore values exact");
    }

    // idx_copy_dead_row FP16 and FP32 + peer_owned no-op
    {
        std::vector<uint16_t> src16(2 * dim, 0), dst16(2 * dim, 0);
        src16[dim + 0] = 0x3c00u;
        src16[dim + 3] = 0x7bffu;
        QsaState s{}, d{};
        s.idx_pooled = reinterpret_cast<float*>(src16.data());
        d.idx_pooled = reinterpret_cast<float*>(dst16.data());
        s.idx_pooled_f16 = d.idx_pooled_f16 = true;
        copy_calls = 0;
        check(qsa_storage::idx_copy_dead_row(d, s, 1, dim, dim * sizeof(float), mock_copy, err), "fp16 copy ok");
        check(copy_calls == 1 && dst16[dim + 0] == 0x3c00u && dst16[dim + 3] == 0x7bffu, "fp16 copy exact");

        d.idx_peer_owned = true;
        copy_calls = 0;
        check(qsa_storage::idx_copy_dead_row(d, s, 1, dim, dim * sizeof(float), mock_copy, err), "peer copy noop");
        check(qsa_storage::idx_restore_dead_row(d, 1, dim, dead_src, mock_copy, err), "peer restore noop");
        check(copy_calls == 0, "peer_owned never invokes copy_fn");
    }
}

}  // namespace

int main() {
    test_describe_planes_formats();
    test_idx_helpers();
    test_f32_to_f16();
    test_idx_dead_row_ops();
    if (g_fail) {
        std::fprintf(stderr, "qsa_storage_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::puts("qsa_storage_test: PASS");
    return 0;
}
