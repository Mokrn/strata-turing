#pragma once

#include <cstddef>
#include <cstdint>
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

}  // namespace strata::core
