#include "strata/core/expert_pool.hpp"

#include "strata/core/expert_source.hpp"

#include <algorithm>
#include <cstdlib>

namespace strata::core::expert_pool {

float adapt_min_u_env() {
    static const float min_u = [] {
        const char* v = std::getenv("STRATA_ADAPT_MIN_U");
        return (v != nullptr && v[0] != '\0') ? (float) std::atof(v) : 2.0f;
    }();
    return min_u;
}

int adapt_idle_swaps_env() {
    static const int idle_swaps = [] {
        const char* e = std::getenv("STRATA_ADAPT_IDLE_SWAPS");
        return (e != nullptr && e[0] != '\0') ? std::max(0, std::atoi(e)) : 0;
    }();
    return idle_swaps;
}

void plan_tp2_balanced_swaps(
    const std::vector<float>& usage, const std::vector<int32_t>& res0, const std::vector<int32_t>& res1,
    int64_t n_layers, int64_t n_expert, float min_gain, int adapt_swaps,
    std::vector<uint8_t>* fetch_avail, const ExpertSource* srcp, int fetch_admit,
    std::vector<AdaptSwapItem>& swaps0, std::vector<AdaptSwapItem>& swaps1,
    const ExcludeFn& extra_excl, float min_u) {
    swaps0.clear();
    swaps1.clear();
    if (n_layers <= 0 || n_expert <= 0 || adapt_swaps <= 0) return;
    const float eff_min_u = min_u >= 0.0f ? min_u : adapt_min_u_env();

    thread_local std::vector<std::pair<float, int32_t>> cand, v0, v1;
    for (int64_t l = 0; l < n_layers; ++l) {
        const bool fetched = fetch_admit == 2 && fetch_avail != nullptr &&
                             !fetch_avail->empty() && (*fetch_avail)[(size_t) l];
        if (fetch_avail != nullptr && !fetch_avail->empty()) (*fetch_avail)[(size_t) l] = 0;
        cand.clear();
        v0.clear();
        v1.clear();
        float h0 = 0.0f, h1 = 0.0f;
        const float* u = usage.data() + l * n_expert;
        const int32_t* r0 = res0.data() + l * n_expert;
        const int32_t* r1 = res1.data() + l * n_expert;
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            if (r0[e] < 0 && r1[e] < 0) {
                if (u[e] >= eff_min_u && !(extra_excl && extra_excl(l, e)) &&
                    !(fetched && srcp != nullptr && srcp->pinned(l, e))) {
                    cand.emplace_back(u[e], e);
                }
            } else if (r0[e] >= 0) {
                v0.emplace_back(u[e], e);
                h0 += u[e];
            } else {
                v1.emplace_back(u[e], e);
                h1 += u[e];
            }
        }
        if (cand.empty() || (v0.empty() && v1.empty())) continue;
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        std::sort(v0.begin(), v0.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::sort(v1.begin(), v1.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        // Balance active heat ~47% CUDA0 / ~53% CUDA1 per layer (slot share plus CUDA0 shared/dense work)
        const float w0 = 0.96f * (float) v0.size();
        const float w1 = (float) v1.size();
        const float target0 = (w0 + w1 > 0.0f) ? (w0 / (w0 + w1)) : 0.47f;
        size_t i0 = 0, i1 = 0;
        for (size_t ci = 0; ci < cand.size(); ++ci) {
            const float u_in = cand[ci].first;
            const int32_t e_in = cand[ci].second;
            const float g0 = i0 < v0.size() ? (u_in - v0[i0].first) : -1e9f;
            const float g1 = i1 < v1.size() ? (u_in - v1[i1].first) : -1e9f;
            const bool ok0 = g0 >= min_gain;
            const bool ok1 = g1 >= min_gain;
            if (!ok0 && !ok1) break;
            bool pick1 = false;
            if (!ok0) pick1 = true;
            else if (!ok1) pick1 = false;
            else {
                const float frac0 = h0 / (h0 + h1 + 1.0f);
                const float edge1 = (g1 - g0) + 16.0f * (frac0 - target0);
                pick1 = edge1 > 0.0f;
            }
            if (pick1) {
                swaps1.push_back({g1, (int32_t) l, e_in, v1[i1].second});
                h1 += g1;
                ++i1;
            } else {
                swaps0.push_back({g0, (int32_t) l, e_in, v0[i0].second});
                h0 += g0;
                ++i0;
            }
        }
    }
    auto cmp_gain = [](const AdaptSwapItem& a, const AdaptSwapItem& b) { return a.gain > b.gain; };
    std::sort(swaps0.begin(), swaps0.end(), cmp_gain);
    if ((int) swaps0.size() > adapt_swaps) swaps0.resize((size_t) adapt_swaps);
    std::sort(swaps1.begin(), swaps1.end(), cmp_gain);
    if ((int) swaps1.size() > adapt_swaps) swaps1.resize((size_t) adapt_swaps);
}

void plan_peer_swaps(
    const std::vector<float>& usage, const std::vector<int32_t>& res0, const std::vector<int32_t>& res1,
    const std::vector<std::pair<int32_t, int32_t>>& pend0,
    int64_t n_layers, int64_t n_expert, float min_gain, int adapt_swaps,
    std::vector<AdaptSwapItem>& swaps1, const ExcludeFn& extra_excl, float min_u) {
    swaps1.clear();
    if (n_layers <= 0 || n_expert <= 0 || adapt_swaps <= 0) return;

    std::vector<uint8_t> pend0_in((size_t) (n_layers * n_expert), 0);
    for (const auto& pr : pend0) {
        if (pr.first >= 0 && (size_t) pr.first < pend0_in.size()) pend0_in[(size_t) pr.first] = 1;
    }
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < n_layers; ++l) {
        cand.clear();
        vict.clear();
        const float* u = usage.data() + l * n_expert;
        const int32_t* r0 = res0.data() + l * n_expert;
        const int32_t* r1 = res1.data() + l * n_expert;
        const uint8_t* p0 = pend0_in.data() + l * n_expert;
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            if (r1[e] < 0) {
                if (u[e] >= min_u && r0[e] < 0 && !p0[e] && !(extra_excl && extra_excl(l, e)))
                    cand.emplace_back(u[e], e);
            } else {
                vict.emplace_back(u[e], e);
            }
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + min_gain) break;
            swaps1.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
        }
    }
    std::sort(swaps1.begin(), swaps1.end(),
              [](const AdaptSwapItem& a, const AdaptSwapItem& b) { return a.gain > b.gain; });
    if ((int) swaps1.size() > adapt_swaps) swaps1.resize((size_t) adapt_swaps);
}

void blend_prefill_heat(std::vector<float>& usage, const std::vector<float>& pf_heat, int64_t pf_toks) {
    if (pf_toks <= 0 || usage.empty() || pf_heat.empty()) return;
    const float scale = 18.0f / (float) pf_toks;
    const size_t n_u = std::min(usage.size(), pf_heat.size());
    for (size_t i = 0; i < n_u; ++i) {
        usage[i] = usage[i] * 0.72f + pf_heat[i] * scale;
    }
}

int idle_rebalance_cap(int base_swaps, int idle_swaps, bool has_arena) {
    const int eff_idle = has_arena ? idle_swaps : std::min(idle_swaps, 96);
    return std::max(base_swaps, eff_idle);
}

RebalanceOutcome run_boosted_rebalance(int& adapt_swaps_ref, int boosted_cap,
                                       const int64_t& adapt_nswaps_ref,
                                       const std::function<bool()>& run_adapt,
                                       const std::function<void(bool)>& apply_pending) {
    RebalanceOutcome out;
    if (!run_adapt) return out;
    if (apply_pending) apply_pending(true);
    const int saved = adapt_swaps_ref;
    const int64_t sw0 = adapt_nswaps_ref;
    adapt_swaps_ref = std::max(saved, boosted_cap);
    out.ran = true;
    out.ok = run_adapt();
    adapt_swaps_ref = saved;
    if (out.ok && apply_pending) apply_pending(true);
    out.promoted = adapt_nswaps_ref - sw0;
    return out;
}

}  // namespace strata::core::expert_pool
