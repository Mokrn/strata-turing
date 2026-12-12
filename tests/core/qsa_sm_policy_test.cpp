// Pure-CPU unit tests for SM-aware QSA kernel dispatch seam (qsa_sm_policy.hpp).
// Requires no GPU and no model weights (runs with CUDA_VISIBLE_DEVICES=-1).
#include "strata/kernels/qsa_sm_policy.hpp"

#include <cstdio>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

void test_scorer_backend_matrix() {
    using namespace strata::kernels::qsa_sm;

    // Turing SM 7.5 defaults: nq >= 2 -> 3xFP16 TC; nq == 1 -> WarpFallback
    check(select_qsa_scorer_backend(7, 5, 4, nullptr, 0, 1) == QsaSelectBackend::Sm75Tc3Pass,
          "SM75 default nq=4 -> Sm75Tc3Pass");
    check(select_qsa_scorer_backend(7, 5, 2, nullptr, 0, 2) == QsaSelectBackend::Sm75Tc1Pass,
          "SM75 sm75_tc=2 nq=2 -> Sm75Tc1Pass");
    check(select_qsa_scorer_backend(7, 5, 1, nullptr, 0, 1) == QsaSelectBackend::WarpFallback,
          "SM75 nq=1 -> WarpFallback");
    check(select_qsa_scorer_backend(7, 5, 4, nullptr, 0, 0) == QsaSelectBackend::WarpFallback,
          "SM75 sm75_tc=0 -> WarpFallback");
    check(select_qsa_scorer_backend(7, 5, 4, nullptr, 1, 1) == QsaSelectBackend::Simt1,
          "SM75 simt=1 overrides sm75_tc");
    check(select_qsa_scorer_backend(7, 5, 4, nullptr, 2, 1) == QsaSelectBackend::Simt2,
          "SM75 simt=2 overrides sm75_tc");

    // Volta SM 7.0: cannot use SM 7.5 TC
    check(select_qsa_scorer_backend(7, 0, 8, nullptr, 0, 1) == QsaSelectBackend::WarpFallback,
          "SM70 Volta falls back to warp");
    check(select_qsa_scorer_backend(7, 0, 8, nullptr, 2, 1) == QsaSelectBackend::Simt2,
          "SM70 Volta supports simt=2");

    // Ampere / Ada / Blackwell (SM 8.0 / 8.9 / 12.0)
    check(select_qsa_scorer_backend(8, 0, 4, nullptr, 0, 1) == QsaSelectBackend::AmpereTc,
          "SM80 -> AmpereTc");
    check(select_qsa_scorer_backend(8, 9, 4, nullptr, 0, 1) == QsaSelectBackend::AmpereTc,
          "SM89 -> AmpereTc");
    check(select_qsa_scorer_backend(12, 0, 4, nullptr, 0, 1) == QsaSelectBackend::AmpereTc,
          "SM120 -> AmpereTc");

    // STRATA_QSA_WARP=1|select forces pre-SM80 path even on Ampere/Ada; attn does NOT affect select
    check(select_qsa_scorer_backend(8, 9, 4, "1", 0, 1) == QsaSelectBackend::Sm75Tc3Pass,
          "SM89 + WARP=1 routes to SM75 TC when minor>=5");
    check(select_qsa_scorer_backend(8, 0, 4, "select", 0, 1) == QsaSelectBackend::WarpFallback,
          "SM80 + WARP=select routes to WarpFallback");
    check(select_qsa_scorer_backend(8, 6, 4, "attn", 0, 1) == QsaSelectBackend::AmpereTc,
          "WARP=attn does not downgrade scorer");

    // Env parsers
    check(parse_simt_env(nullptr) == 0 && parse_simt_env("1") == 1 && parse_simt_env("2") == 2 && parse_simt_env("9") == 0,
          "parse_simt_env");
    check(parse_sm75_tc_env(nullptr) == 1 && parse_sm75_tc_env("") == 1 && parse_sm75_tc_env("0") == 0 && parse_sm75_tc_env("2") == 2,
          "parse_sm75_tc_env");
}

void test_prompt_attn_profile() {
    using namespace strata::kernels::qsa_sm;

    // Pascal SM 6.0 (P100): unsupported, ignores WARP=1 so it never hits m16n8k8 __trap()
    {
        const auto p = select_qsa_prompt_attn_profile(6, 0, "1");
        check(!p.supported && p.effective_cc == 60, "SM60 unsupported and ignores WARP=1");
    }
    // Volta SM 7.0: supported, volta=true, turing=true, t75=false; ignores WARP=attn (<75)
    {
        const auto p = select_qsa_prompt_attn_profile(7, 0, "attn");
        check(p.supported && p.effective_cc == 70 && p.volta && p.turing && !p.t75,
              "SM70 Volta profile ignores WARP=attn");
    }
    // Turing SM 7.5: supported, volta=false, turing=true, t75=true
    {
        const auto p = select_qsa_prompt_attn_profile(7, 5, nullptr);
        check(p.supported && p.effective_cc == 75 && !p.volta && p.turing && p.t75,
              "SM75 Turing profile");
    }
    // Ampere SM 8.6: supported, volta=false, turing=false, t75=false; WARP=attn emulates SM 7.5
    {
        const auto p1 = select_qsa_prompt_attn_profile(8, 6, nullptr);
        check(p1.supported && p1.effective_cc == 86 && !p1.volta && !p1.turing && !p1.t75,
              "SM86 native profile");
        const auto p2 = select_qsa_prompt_attn_profile(8, 6, "attn");
        check(p2.supported && p2.effective_cc == 75 && !p2.volta && p2.turing && p2.t75,
              "SM86 + WARP=attn emulates SM75");
        const auto p3 = select_qsa_prompt_attn_profile(8, 6, "select");
        check(p3.supported && p3.effective_cc == 86 && !p3.t75,
              "SM86 + WARP=select does not affect prompt_attn");
    }
}

}  // namespace

int main() {
    test_scorer_backend_matrix();
    test_prompt_attn_profile();
    if (g_fail) {
        std::fprintf(stderr, "qsa_sm_policy_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::puts("qsa_sm_policy_test: PASS");
    return 0;
}
