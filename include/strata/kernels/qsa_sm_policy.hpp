#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::kernels::qsa_sm {

/// Scorer backend chosen for QSA block selection (`qsa_block_scores_tc` / fallback).
enum class QsaSelectBackend {
    WarpFallback = 0,  ///< Pre-SM80 warp kernel fallback (caller runs qsa_block_scores)
    Sm75Tc3Pass,       ///< Turing (SM 7.5) 3xFP16 Tensor Core (FP32-level accuracy)
    Sm75Tc1Pass,       ///< Turing (SM 7.5) 1xFP16 Tensor Core (STRATA_SELECT_SM75_TC=2)
    Simt1,             ///< FP32 tiled SIMT scorer (STRATA_SELECT_SIMT=1)
    Simt2,             ///< FP32 tiled SIMT2 scorer (STRATA_SELECT_SIMT=2)
    AmpereTc,          ///< Ampere+ (SM 8.0+) 3xTF32 Tensor Core scorer
};

/// Prompt-attention SM dispatch profile (`qsa_prompt_attn.cu`).
struct QsaPromptAttnProfile {
    bool supported = false;
    int effective_cc = 0;
    bool volta = false;
    bool turing = false;
    bool t75 = false;
};

inline bool warp_env_matches(const char* w, const char* arm) {
    if (w == nullptr || w[0] == '\0') return false;
    return std::strcmp(w, "1") == 0 || (arm != nullptr && std::strcmp(w, arm) == 0);
}

inline int parse_simt_env(const char* v) {
    if (v == nullptr) return 0;
    if (v[0] == '1') return 1;
    if (v[0] == '2') return 2;
    return 0;
}

inline int parse_sm75_tc_env(const char* v) {
    if (v != nullptr && v[0] != '\0') return std::atoi(v);
    return 1;  // default ON on SM 7.5: 3xFP16 Tensor Core
}

/// Pure-CPU QSA block-scorer backend selector (mirrors qsa_select.cu policy).
inline QsaSelectBackend select_qsa_scorer_backend(
    int real_major, int real_minor, int64_t nq, const char* warp_env, int simt_env, int sm75_tc_env) {
    const int eff_major = warp_env_matches(warp_env, "select") ? 7 : real_major;
    if (eff_major >= 8) return QsaSelectBackend::AmpereTc;
    if (simt_env == 0 && sm75_tc_env > 0 && nq >= 2 && eff_major == 7 && real_minor >= 5) {
        return sm75_tc_env == 2 ? QsaSelectBackend::Sm75Tc1Pass : QsaSelectBackend::Sm75Tc3Pass;
    }
    if (simt_env == 2) return QsaSelectBackend::Simt2;
    if (simt_env == 1) return QsaSelectBackend::Simt1;
    return QsaSelectBackend::WarpFallback;
}

/// Pure-CPU QSA prompt-attention SM profile selector (mirrors qsa_prompt_attn.cu policy).
/// Note: cards below SM 7.5 (e.g. Pascal P100) ignore `STRATA_QSA_WARP=1|attn` because they lack m16n8k8.
inline QsaPromptAttnProfile select_qsa_prompt_attn_profile(
    int real_major, int real_minor, const char* warp_env) {
    QsaPromptAttnProfile p;
    const int real_cc = 10 * real_major + real_minor;
    p.effective_cc = (warp_env_matches(warp_env, "attn") && real_cc >= 75) ? 75 : real_cc;
    p.supported = p.effective_cc >= 70;
    p.volta = p.effective_cc < 75;
    p.turing = p.effective_cc < 80;
    p.t75 = p.effective_cc == 75;
    return p;
}

}  // namespace strata::kernels::qsa_sm
