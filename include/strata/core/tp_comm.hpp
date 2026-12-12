#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>

namespace strata::core {

class TpComm {
public:
    static constexpr size_t kRingSlots = 8;
    static constexpr size_t kP2pDecSlotFloats = 65536;
    static constexpr int64_t kP2pPipeElems = 8LL << 20;
    static constexpr size_t kP2pQsaSlots = 8;
    static constexpr size_t kP2pQsaSelInts = 65536;
    static constexpr int kP2pQsaPfRingSlots = 8;
    static constexpr size_t kP2pQsaPfSlotBytes = 1u << 20;

    TpComm() = default;
    ~TpComm();
    TpComm(const TpComm&) = delete;
    TpComm& operator=(const TpComm&) = delete;

    bool init(int dev0, int dev1, size_t max_floats, std::string& err);
    void release();
    void reset(uint32_t base = 0);
    void allreduce_add(float* local_buf, int n_elems, uint32_t step, int rank, void* stream);
    void allreduce_add_large(float* local_buf, int64_t n_elems, uint32_t& step, int rank, void* stream);
    size_t max_floats() const { return max_floats_; }
    size_t slot_floats() const { return slot_floats_; }
    bool p2p() const { return p2p_; }
    bool p2p_qsa_ready() const { return p2p_ && d_p2p_qsa_sel_[0] != nullptr && d_p2p_qsa_flag_[0] != nullptr; }
    void p2p_push_qsa_sel_dec(const int32_t* src, int slot, int dst_off_ints, int n_ints,
                              uint32_t sig_val, int rank, void* stream);
    void p2p_recv_qsa_sel_dec(int32_t* dst, int slot, int src_off_ints, int n_ints,
                              uint32_t wait_val, bool reset_after, int rank, void* stream);
    void p2p_push_qsa_sel_pf(const int32_t* src, int64_t n_ints, int rank, void* stream);
    void p2p_recv_qsa_sel_pf(int32_t* dst, int64_t n_ints, int rank, void* stream);
    bool p2p_gather_logits_rank0(const float* logits0_dev, const float* logits1_dev,
                                 int T, int64_t half0, int64_t half1, int64_t full_vocab,
                                 float* full_logits_dev0, void* stream0, void* stream1);

    /// Transport selector seam: tries P2P when allowed, otherwise invokes `host_fallback`.
    template <typename TryP2pFn, typename FallbackFn>
    static bool gather_logits_dispatch(bool allow_p2p, TryP2pFn&& try_p2p, FallbackFn&& host_fallback) {
        if (allow_p2p && try_p2p()) return true;
        return host_fallback();
    }

    static bool head_p2p_env_enabled() {
        static const bool v = [] {
            const char* e = std::getenv("STRATA_TP_HEAD_P2P");
            return e == nullptr || std::atoi(e) != 0;
        }();
        return v;
    }

    /// Unified rank-0 logits gather: tries NVLink P2P when enabled & available, else falls back to host copy.
    template <typename FallbackFn>
    static bool gather_logits_rank0(TpComm* tp, const float* logits0_dev, const float* logits1_dev,
                                    int T, int64_t half0, int64_t half1, int64_t full_vocab,
                                    float* full_logits_dev0, void* stream0, void* stream1,
                                    FallbackFn&& host_fallback) {
        const bool allow_p2p = head_p2p_env_enabled() && tp != nullptr && logits1_dev != nullptr;
        return gather_logits_dispatch(
            allow_p2p,
            [&]() {
                return tp->p2p_gather_logits_rank0(logits0_dev, logits1_dev, T, half0, half1,
                                                   full_vocab, full_logits_dev0, stream0, stream1);
            },
            std::forward<FallbackFn>(host_fallback));
    }

private:
    bool ensure_pipe(int rank);
    void release_pipe();

    int dev_[2] = {0, 1};
    size_t max_floats_ = 0;
    size_t slot_floats_ = 0;
    float* h_buf_[2] = {nullptr, nullptr};
    uint32_t* h_flag_[2] = {nullptr, nullptr};
    float* m_buf_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    uint32_t* m_flag_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};

    // NVLink / P2P device buffers (allocated upfront in init() across both GPUs)
    float* d_dec_buf_[2] = {nullptr, nullptr};
    uint32_t* d_flag_[2] = {nullptr, nullptr};
    void* d_p2p_tx_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    int32_t* d_p2p_qsa_sel_[2] = {nullptr, nullptr};
    uint32_t* d_p2p_qsa_flag_[2] = {nullptr, nullptr};
    int32_t* d_p2p_qsa_pf_sel_[2] = {nullptr, nullptr};
    uint32_t* d_p2p_qsa_pf_rdy_[2] = {nullptr, nullptr};
    uint32_t* d_p2p_qsa_pf_ack_[2] = {nullptr, nullptr};
    uint32_t qsa_pf_step_[2][2] = {{0, 0}, {0, 0}};
    uint32_t* d_p2p_logits_flag_[2] = {nullptr, nullptr};
    uint32_t logits_step_ = 0;

    void* d_tx_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    void* d_rx_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    void* s_rx_[2] = {nullptr, nullptr};
    void* ev_bar_[2] = {nullptr, nullptr};
    void* ev_done_[2] = {nullptr, nullptr};
    void* ev_rx_[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    size_t pipe_bytes_ = 0;
    bool pipe_init_[2] = {false, false};
    bool p2p_ = false;
    bool p2p_dec_ = false;
};

/// Lightweight per-capture / per-pass AllReduce step cursor (zero overhead, CUDA Graph safe).
class TpStepCursor {
public:
    TpStepCursor() = default;
    TpStepCursor(TpComm* tp, int rank, uint32_t initial_step = 0)
        : tp_(tp), rank_(rank), step_(initial_step) {}

    void reset(uint32_t base = 0) { step_ = base; }
    uint32_t step() const { return step_; }
    bool active() const { return tp_ != nullptr; }

    void allreduce_add(float* local_buf, int n_elems, void* stream) {
        if (tp_ != nullptr) tp_->allreduce_add(local_buf, n_elems, ++step_, rank_, stream);
    }
    void allreduce_add_large(float* local_buf, int64_t n_elems, void* stream) {
        if (tp_ != nullptr) tp_->allreduce_add_large(local_buf, n_elems, step_, rank_, stream);
    }
    /// Pure protocol-advance helper for CPU unit tests without a live CUDA TpComm.
    uint32_t advance_decode_step() { return ++step_; }

private:
    TpComm* tp_ = nullptr;
    int rank_ = 0;
    uint32_t step_ = 0;
};

/// Pure protocol schedule for a decode QSA Indexer TP=2 exchange (testable without GPU).
struct TpQsaDecodePlan {
    bool active = false;
    bool own_idx = true;
    int slot = 0;
    uint32_t sig = 1;
    bool reset_after = true;
};

/// Value handle encapsulating TP=2 QSA Indexer split activation, ownership, and P2P push/recv.
class TpQsaExchange {
public:
    static TpQsaDecodePlan plan_decode(bool p2p_qsa_ready, bool enabled, bool idx_peer_owned,
                                       int64_t qsa_ordinal, int grp, int n_groups,
                                       size_t total_sel_ints) {
        TpQsaDecodePlan p;
        p.active = enabled && p2p_qsa_ready && total_sel_ints <= TpComm::kP2pQsaSelInts;
        p.own_idx = !p.active || !idx_peer_owned;
        p.slot = (int) ((qsa_ordinal >> 1) & (int64_t) (TpComm::kP2pQsaSlots - 1u));
        p.sig = (uint32_t) (grp + 1);
        p.reset_after = (grp + 1 == n_groups);
        return p;
    }

    static TpQsaExchange for_decode(TpComm* tp, int rank, bool enabled, bool idx_peer_owned,
                                    int64_t qsa_ordinal, int grp, int n_groups,
                                    size_t total_sel_ints) {
        const bool ready = tp != nullptr && tp->p2p_qsa_ready();
        return TpQsaExchange(tp, rank,
                             plan_decode(ready, enabled, idx_peer_owned, qsa_ordinal, grp,
                                         n_groups, total_sel_ints));
    }

    static TpQsaExchange for_prefill(TpComm* tp, int rank, bool split_active, bool idx_peer_owned) {
        TpQsaDecodePlan p;
        const bool ready = tp != nullptr && tp->p2p_qsa_ready();
        p.active = ready && (idx_peer_owned || split_active);
        p.own_idx = !p.active || !idx_peer_owned;
        return TpQsaExchange(tp, rank, p);
    }

    bool active() const { return plan_.active; }
    bool owns_indexer() const { return plan_.own_idx; }
    const TpQsaDecodePlan& plan() const { return plan_; }

    void push_decode(const int32_t* src, int offset_ints, int n_ints, void* stream) const {
        if (plan_.active && tp_ != nullptr)
            tp_->p2p_push_qsa_sel_dec(src, plan_.slot, offset_ints, n_ints, plan_.sig, rank_, stream);
    }
    void recv_decode(int32_t* dst, int offset_ints, int n_ints, void* stream) const {
        if (plan_.active && tp_ != nullptr)
            tp_->p2p_recv_qsa_sel_dec(dst, plan_.slot, offset_ints, n_ints, plan_.sig,
                                      plan_.reset_after, rank_, stream);
    }
    void push_prefill(const int32_t* src, int64_t n_ints, void* stream) const {
        if (plan_.active && tp_ != nullptr)
            tp_->p2p_push_qsa_sel_pf(src, n_ints, rank_, stream);
    }
    void recv_prefill(int32_t* dst, int64_t n_ints, void* stream) const {
        if (plan_.active && tp_ != nullptr)
            tp_->p2p_recv_qsa_sel_pf(dst, n_ints, rank_, stream);
    }

private:
    TpQsaExchange(TpComm* tp, int rank, TpQsaDecodePlan plan)
        : tp_(tp), rank_(rank), plan_(plan) {}

    TpComm* tp_ = nullptr;
    int rank_ = 0;
    TpQsaDecodePlan plan_{};
};

}  // namespace strata::core
