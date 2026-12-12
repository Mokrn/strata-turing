#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

namespace strata::core {

class ExpertSource;

/// Planned resident-expert swap (promote `in`, evict `out` on `layer`).
struct AdaptSwapItem {
    float gain = 0.0f;
    int32_t layer = 0;
    int32_t in = 0;
    int32_t out = 0;
};

namespace expert_pool {

using ExcludeFn = std::function<bool(int64_t layer, int32_t expert)>;

/// Reads STRATA_ADAPT_MIN_U (default 2.0f).
float adapt_min_u_env();

/// Reads STRATA_ADAPT_IDLE_SWAPS (default 0).
int adapt_idle_swaps_env();

/// TP=2 dual-GPU heat-balancing swap planner (~47% CUDA0 / ~53% CUDA1 per layer).
/// Pure CPU algorithm; `min_u < 0` defaults to `adapt_min_u_env()`.
void plan_tp2_balanced_swaps(
    const std::vector<float>& usage, const std::vector<int32_t>& res0, const std::vector<int32_t>& res1,
    int64_t n_layers, int64_t n_expert, float min_gain, int adapt_swaps,
    std::vector<uint8_t>* fetch_avail, const ExpertSource* srcp, int fetch_admit,
    std::vector<AdaptSwapItem>& swaps0, std::vector<AdaptSwapItem>& swaps1,
    const ExcludeFn& extra_excl = {}, float min_u = -1.0f);

/// Peer-only (CUDA1) swap planner excluding experts already resident on CUDA0 or pending in `pend0`.
void plan_peer_swaps(
    const std::vector<float>& usage, const std::vector<int32_t>& res0, const std::vector<int32_t>& res1,
    const std::vector<std::pair<int32_t, int32_t>>& pend0,
    int64_t n_layers, int64_t n_expert, float min_gain, int adapt_swaps,
    std::vector<AdaptSwapItem>& swaps1, const ExcludeFn& extra_excl = {}, float min_u = 2.0f);

/// Blend prefill prompt routing heat into decode usage vector (`0.72 * usage + (18 / pf_toks) * pf_heat`).
void blend_prefill_heat(std::vector<float>& usage, const std::vector<float>& pf_heat, int64_t pf_toks);

/// Effective swap cap for idle post-turn rebalance (capped at 96 when off-arena).
int idle_rebalance_cap(int base_swaps, int idle_swaps, bool has_arena);

/// RAII-safe boosted rebalance runner: temporarily raises `adapt_swaps_ref` to `boosted_cap`,
/// runs `run_adapt()`, restores `adapt_swaps_ref` unconditionally, and returns promoted count delta.
struct RebalanceOutcome {
    bool ran = false;
    bool ok = false;
    int64_t promoted = 0;
};

RebalanceOutcome run_boosted_rebalance(int& adapt_swaps_ref, int boosted_cap,
                                       const int64_t& adapt_nswaps_ref,
                                       const std::function<bool()>& run_adapt,
                                       const std::function<void(bool)>& apply_pending);

}  // namespace expert_pool
}  // namespace strata::core
