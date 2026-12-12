#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_segment_pool.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/layer.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

/// Composite idle-memory budget across two park pools (segment arena first, checkpoint pool second).
/// Giving back reclaims from `primary` first (cheaper to top up), then `secondary` for any remainder.
class CompositeParkBudget final : public SegmentPoolBudget {
public:
    using IdleFn = std::function<size_t()>;
    using ShrinkFn = std::function<size_t(size_t)>;

    CompositeParkBudget() = default;
    CompositeParkBudget(SegmentPoolBudget* primary, IdleFn secondary_idle, ShrinkFn secondary_shrink)
        : primary_(primary),
          secondary_idle_(std::move(secondary_idle)),
          secondary_shrink_(std::move(secondary_shrink)) {}

    void set_primary(SegmentPoolBudget* primary) { primary_ = primary; }

    size_t idle_bytes() const override {
        const size_t p = primary_ ? primary_->idle_bytes() : 0;
        const size_t s = secondary_idle_ ? secondary_idle_() : 0;
        return p + s;
    }

    size_t shrink(size_t want) override {
        size_t given = primary_ ? primary_->shrink(want) : 0;
        if (given < want && secondary_shrink_) given += secondary_shrink_(want - given);
        return given;
    }

private:
    SegmentPoolBudget* primary_ = nullptr;
    IdleFn secondary_idle_;
    ShrinkFn secondary_shrink_;
};

/// Owns the parked-conversation SegmentPool arena, its background filler, and refill allowance.
/// Member order guarantees `filler_` is joined before `allow_` is destroyed; the arena itself
/// stays allocated so buffers created from it may safely outlive the host scope.
class ParkSegmentHost {
public:
    ParkSegmentHost() = default;
    ParkSegmentHost(const ParkSegmentHost&) = delete;
    ParkSegmentHost& operator=(const ParkSegmentHost&) = delete;

    /// Pure sizing rule: never reserve more than a quarter of the cache budget.
    static size_t cap_arena_bytes(size_t want_mib, size_t cache_budget_bytes);

    /// Pure refill permit rule: only refill while idle, bounded by allowance and (floor + 1 GiB) RAM headroom.
    static size_t compute_refill_bytes(bool engine_busy, size_t step, size_t allow,
                                       uint64_t avail_ram, uint64_t floor_bytes);

    bool enable(size_t want_mib, size_t cache_budget_bytes, uint64_t floor_bytes,
                std::function<void()> thread_init);
    void kick(size_t cache_budget_bytes, size_t resident_bytes);

    SegmentPool* pool() const { return pool_; }
    bool active() const { return pool_ != nullptr; }

private:
    SegmentPool* pool_ = nullptr;
    std::atomic<size_t> allow_{0};
    std::unique_ptr<SegmentPoolFiller> filler_;
};

namespace conversation_archive {

struct SaveSessionRequest {
    std::string path;
    SessionFileIdentity identity;
    std::vector<int> live_ids;
    std::vector<ConversationImageKey> live_images;
    std::vector<ConversationCheckpoint> checkpoints;
    bool cvec_cached = false;
    SessionSaveLive save_live;
    uint64_t min_free_disk_bytes = 0;
    std::function<bool(uint64_t, std::string&)> ram_admit;
    SessionProgress progress;
    SessionPhase phase;
};

struct SaveSessionResult {
    bool ok = false;
    size_t kept_checkpoints = 0;
    size_t bytes_written = 0;
    double capture_ms = 0.0;
    bool dir_flush_unsupported = false;
    bool published = false;
    SessionError error_code = SessionError::none;
    std::string error;
};

struct LoadSessionRequest {
    std::string path;
    SessionFileIdentity identity;
    uint64_t max_context = 0;
    uint64_t max_checkpoints = 1;
    std::function<bool(uint64_t, std::string&)> ram_admit;
    SessionProgress progress;
    SessionPhase phase;
    SegmentPoolBudget* park_budget = nullptr;
};

struct LoadSessionResult {
    bool ok = false;
    SavedConversation image;
    size_t bytes_read = 0;
    double read_ms = 0.0;
    SessionError error_code = SessionError::none;
    std::string error;
};

/// Transfer running state (checkpoint or live save+restore) and all owned QSA K/V pools between two sessions.
bool transfer_session_state(SessionState& from, SessionState& to, const ModelGeometry& g,
                            int64_t upto, const std::vector<int>* save_ids,
                            const ConversationCheckpoint* restore_ck, const char* op_name,
                            std::string& error);

/// Transfer MTP draft K/V state between two QsaStates on the current device.
bool transfer_draft_kv(const QsaState& from, const QsaState& to, const ModelGeometry& draft_g,
                       int64_t upto, std::string& error);

/// End-to-end session file save: checkpoint admission -> live state capture -> atomic session_file_write.
SaveSessionResult save_session_file(const SaveSessionRequest& req, const SessionState& ss,
                                    const ModelGeometry& g, const QsaState& mtp_kv);

/// End-to-end session file load: shrink park pools -> read limits -> session_file_read -> validate.
LoadSessionResult load_session_file(const LoadSessionRequest& req, const SessionState& ss,
                                    const ModelGeometry& g, const QsaState& mtp_kv);

}  // namespace conversation_archive
}  // namespace strata::core
