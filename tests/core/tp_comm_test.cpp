// Pure-CPU unit tests for TpComm deep interface (TpStepCursor, TpQsaExchange, gather_logits_dispatch).
// Requires no GPU and no model weights (runs with CUDA_VISIBLE_DEVICES=-1).
#include "strata/core/tp_comm.hpp"

#include <cstdio>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

void test_step_cursor() {
    using strata::core::TpStepCursor;
    // Null TpComm is a safe no-op
    TpStepCursor null_cur(nullptr, 0);
    check(!null_cur.active(), "null cursor inactive");
    check(null_cur.step() == 0, "initial step 0");
    null_cur.allreduce_add(nullptr, 64, nullptr);
    null_cur.allreduce_add_large(nullptr, 64, nullptr);
    check(null_cur.step() == 0, "null cursor does not mutate step on no-op");

    // Deterministic monotonic decode stepping & reset across repeated graph captures
    TpStepCursor c1(nullptr, 0);
    TpStepCursor c2(nullptr, 1);
    for (uint32_t expected = 1; expected <= 48; ++expected) {
        check(c1.advance_decode_step() == expected, "c1 deterministic monotonic step");
        check(c2.advance_decode_step() == expected, "c2 matches c1 step");
    }
    c1.reset();
    check(c1.step() == 0 && c1.advance_decode_step() == 1, "reset restores capture-time determinism");
}

void test_qsa_decode_plan() {
    using strata::core::TpComm;
    using strata::core::TpQsaDecodePlan;
    using strata::core::TpQsaExchange;

    // All 12 QSA layers (ordinals 0..11) with G=2 split window
    for (int64_t qi = 0; qi < 12; ++qi) {
        const bool peer_owned = (qi & 1) != 0;
        const int expected_slot = (int) ((qi >> 1) & (int64_t) (TpComm::kP2pQsaSlots - 1u));
        for (int grp = 0; grp < 2; ++grp) {
            const TpQsaDecodePlan p = TpQsaExchange::plan_decode(
                /*p2p_qsa_ready=*/true, /*enabled=*/true, peer_owned, qi, grp, 2,
                TpComm::kP2pQsaSelInts);
            check(p.active, "decode plan active at exact sel cap");
            check(p.own_idx == !peer_owned, "ownership matches !idx_peer_owned");
            check(p.slot == expected_slot, "slot wraps modulo kP2pQsaSlots");
            check(p.sig == (uint32_t) (grp + 1), "sig is 1-based group index");
            check(p.reset_after == (grp == 1), "reset_after only on final group");
        }
    }

    // Ring wrap-around past kP2pQsaSlots * 2 (ordinal 16 -> slot 0, ordinal 18 -> slot 1)
    check(TpQsaExchange::plan_decode(true, true, false, 16, 0, 1, 1024).slot == 0, "ordinal 16 wraps to slot 0");
    check(TpQsaExchange::plan_decode(true, true, false, 18, 0, 1, 1024).slot == 1, "ordinal 18 wraps to slot 1");

    // G=1 single group: sig=1 and reset_after=true
    {
        const auto p = TpQsaExchange::plan_decode(true, true, true, 3, 0, 1, 1024);
        check(p.active && !p.own_idx && p.sig == 1 && p.reset_after, "G=1 sig=1 reset_after=true");
    }

    // Exceeding kP2pQsaSelInts disables exchange and restores local ownership
    {
        const auto p = TpQsaExchange::plan_decode(true, true, true, 3, 0, 1, TpComm::kP2pQsaSelInts + 1);
        check(!p.active && p.own_idx, "oversized sel disables P2P split and falls back to own_idx");
    }

    // Disabled (e.g. batch_rec_) or P2P not ready -> inactive and own_idx=true
    {
        const auto p1 = TpQsaExchange::plan_decode(true, false, true, 3, 0, 1, 1024);
        const auto p2 = TpQsaExchange::plan_decode(false, true, true, 3, 0, 1, 1024);
        check(!p1.active && p1.own_idx, "disabled forces inactive + own_idx");
        check(!p2.active && p2.own_idx, "unready forces inactive + own_idx");
    }

    // Null TpComm for_decode / for_prefill are safe no-ops
    {
        const auto ex_d = TpQsaExchange::for_decode(nullptr, 0, true, true, 1, 0, 2, 1024);
        const auto ex_p = TpQsaExchange::for_prefill(nullptr, 0, true, true);
        check(!ex_d.active() && ex_d.owns_indexer(), "null for_decode inactive");
        check(!ex_p.active() && ex_p.owns_indexer(), "null for_prefill inactive");
        ex_d.push_decode(nullptr, 0, 0, nullptr);
        ex_d.recv_decode(nullptr, 0, 0, nullptr);
        ex_p.push_prefill(nullptr, 0, nullptr);
        ex_p.recv_prefill(nullptr, 0, nullptr);
    }
}

void test_logits_gather_dispatch() {
    using strata::core::TpComm;

    // 1. P2P allowed and succeeds -> fallback NOT called
    {
        int p2p_calls = 0, fb_calls = 0;
        const bool ok = TpComm::gather_logits_dispatch(
            true,
            [&]() { ++p2p_calls; return true; },
            [&]() { ++fb_calls; return true; });
        check(ok && p2p_calls == 1 && fb_calls == 0, "P2P success skips fallback");
    }

    // 2. P2P allowed but fails -> fallback invoked
    {
        int p2p_calls = 0, fb_calls = 0;
        const bool ok = TpComm::gather_logits_dispatch(
            true,
            [&]() { ++p2p_calls; return false; },
            [&]() { ++fb_calls; return true; });
        check(ok && p2p_calls == 1 && fb_calls == 1, "P2P failure triggers fallback");
    }

    // 3. P2P disallowed -> P2P skipped, fallback invoked
    {
        int p2p_calls = 0, fb_calls = 0;
        const bool ok = TpComm::gather_logits_dispatch(
            false,
            [&]() { ++p2p_calls; return true; },
            [&]() { ++fb_calls; return false; });
        check(!ok && p2p_calls == 0 && fb_calls == 1, "P2P disabled goes directly to fallback and propagates error");
    }
}

}  // namespace

int main() {
    test_step_cursor();
    test_qsa_decode_plan();
    test_logits_gather_dispatch();
    if (g_fail) {
        std::fprintf(stderr, "tp_comm_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::puts("tp_comm_test: PASS");
    return 0;
}
