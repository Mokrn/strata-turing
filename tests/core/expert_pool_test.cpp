// Pure-CPU unit tests for ExpertPool (TP=2 balanced swap planner, peer swap planner,
// prefill heat blending, idle rebalance cap, and boosted rebalance RAII runner).
#include "strata/core/expert_pool.hpp"

#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

void test_tp2_balanced_swaps() {
    using namespace strata::core;
    using namespace strata::core::expert_pool;

    // 1 layer, 6 experts:
    // e0, e1 resident on CUDA0 (heat 10, 10 -> h0=20)
    // e2, e3 resident on CUDA1 (heat 1, 1 -> h1=2)
    // e4, e5 missing (heat 20, 15)
    // Because CUDA0 is already hotter (frac0 = 20/23 > target0 ~ 0.49), e4 should prefer CUDA1.
    const std::vector<float> usage = {10.0f, 10.0f, 1.0f, 1.0f, 20.0f, 15.0f};
    const std::vector<int32_t> res0 = {0, 1, -1, -1, -1, -1};
    const std::vector<int32_t> res1 = {-1, -1, 0, 1, -1, -1};
    std::vector<AdaptSwapItem> s0, s1;

    plan_tp2_balanced_swaps(usage, res0, res1, 1, 6, /*min_gain=*/2.0f, /*adapt_swaps=*/8,
                            nullptr, nullptr, 0, s0, s1, {}, /*min_u=*/2.0f);
    check(s1.size() == 2 && s0.empty(), "hotter CUDA0 directs both swaps to colder CUDA1");
    check(s1[0].in == 4 && s1[0].out == 2 && std::fabs(s1[0].gain - 19.0f) < 1e-4f,
          "hottest missing e4 evicts cold e2 on CUDA1");

    // Exclusion callback blocks e4, leaving only e5
    plan_tp2_balanced_swaps(usage, res0, res1, 1, 6, 2.0f, 8, nullptr, nullptr, 0, s0, s1,
                            [](int64_t, int32_t e) { return e == 4; }, 2.0f);
    check(s0.empty() && s1.size() == 1 && s1[0].in == 5, "extra_excl skips e4");

    // min_u filters out candidates below threshold
    plan_tp2_balanced_swaps(usage, res0, res1, 1, 6, 2.0f, 8, nullptr, nullptr, 0, s0, s1,
                            {}, /*min_u=*/18.0f);
    check(s0.empty() && s1.size() == 1 && s1[0].in == 4, "min_u filters e5 (<18)");

    // adapt_swaps caps output per GPU
    plan_tp2_balanced_swaps(usage, res0, res1, 1, 6, 2.0f, /*adapt_swaps=*/1,
                            nullptr, nullptr, 0, s0, s1, {}, 2.0f);
    check(s1.size() == 1 && s1[0].in == 4, "adapt_swaps=1 keeps highest-gain swap");
}

void test_peer_swaps() {
    using namespace strata::core;
    using namespace strata::core::expert_pool;

    // 1 layer, 5 experts: e0 on CUDA0, e1 on CUDA1 (heat 1), e2 pending on CUDA0 (heat 30),
    // e3 missing (heat 20), e4 missing (heat 1.5 < min_u)
    const std::vector<float> usage = {50.0f, 1.0f, 30.0f, 20.0f, 1.5f};
    const std::vector<int32_t> res0 = {0, -1, -1, -1, -1};
    const std::vector<int32_t> res1 = {-1, 0, -1, -1, -1};
    const std::vector<std::pair<int32_t, int32_t>> pend0 = {{2, 0}};
    std::vector<AdaptSwapItem> s1;

    plan_peer_swaps(usage, res0, res1, pend0, 1, 5, /*min_gain=*/5.0f, /*adapt_swaps=*/4, s1, {}, 2.0f);
    check(s1.size() == 1 && s1[0].in == 3 && s1[0].out == 1,
          "peer planner excludes res0, pend0, and < min_u");
}

void test_heat_blend_and_rebalance() {
    using namespace strata::core::expert_pool;

    std::vector<float> u = {10.0f, 0.0f};
    const std::vector<float> pf = {100.0f, 50.0f};
    blend_prefill_heat(u, pf, /*pf_toks=*/100);
    // u[0] = 10*0.72 + 100*(18/100) = 7.2 + 18 = 25.2
    // u[1] = 0 + 50*(18/100) = 9.0
    check(std::fabs(u[0] - 25.2f) < 1e-4f && std::fabs(u[1] - 9.0f) < 1e-4f, "prefill heat blend exact");

    check(idle_rebalance_cap(48, 256, /*has_arena=*/true) == 256, "arena allows full idle_swaps");
    check(idle_rebalance_cap(48, 256, /*has_arena=*/false) == 96, "non-arena caps idle_swaps at 96");
    check(idle_rebalance_cap(128, 256, /*has_arena=*/false) == 128, "never shrinks below base_swaps");

    // Boosted rebalance restores adapt_swaps unconditionally
    int swaps = 32;
    int seen_swaps = 0;
    int64_t nswaps = 10;
    int apply_calls = 0;
    const auto out = run_boosted_rebalance(
        swaps, 192, nswaps,
        [&]() {
            seen_swaps = swaps;
            nswaps += 7;
            return true;
        },
        [&](bool) { ++apply_calls; });
    check(out.ran && out.ok && out.promoted == 7, "rebalance reports promoted delta");
    check(seen_swaps == 192 && swaps == 32, "adapt_swaps boosted during call and restored after");
    check(apply_calls == 2, "apply_pending called before and after on success");
}

}  // namespace

int main() {
    test_tp2_balanced_swaps();
    test_peer_swaps();
    test_heat_blend_and_rebalance();
    if (g_fail) {
        std::fprintf(stderr, "expert_pool_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::puts("expert_pool_test: PASS");
    return 0;
}
