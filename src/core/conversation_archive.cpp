#include "strata/core/conversation_archive.hpp"

#include "strata/core/park_pool_policy.hpp"
#include "strata/core/progress.hpp"

#include <algorithm>
#include <chrono>
#include <new>

#if defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#define strata_archive_device_sync() (hipDeviceSynchronize() == hipSuccess)
#elif !defined(STRATA_GPU_METAL)
#include <cuda_runtime.h>
#define strata_archive_device_sync() (cudaDeviceSynchronize() == cudaSuccess)
#else
#define strata_archive_device_sync() (true)
#endif

namespace strata::core {

size_t ParkSegmentHost::cap_arena_bytes(size_t want_mib, size_t cache_budget_bytes) {
    if (want_mib == 0 || cache_budget_bytes == 0) return 0;
    const size_t want_bytes = want_mib * (1024ull * 1024ull);
    return std::min(want_bytes, cache_budget_bytes / 4);
}

size_t ParkSegmentHost::compute_refill_bytes(bool engine_busy, size_t step, size_t allow,
                                             uint64_t avail_ram, uint64_t floor_bytes) {
    const size_t a = park_pool_permit(engine_busy, std::min(step, allow));
    if (a == 0) return 0;
    const uint64_t headroom = floor_bytes + ((uint64_t) 1 << 30);
    if (avail_ram < headroom || avail_ram - headroom < (uint64_t) a) return 0;
    return a;
}

bool ParkSegmentHost::enable(size_t want_mib, size_t cache_budget_bytes, uint64_t floor_bytes,
                             std::function<void()> thread_init) {
    const size_t bytes = cap_arena_bytes(want_mib, cache_budget_bytes);
    if (bytes == 0) return false;
    auto* candidate = new SegmentPool(segment_pool_os(), bytes);
    if (!candidate->active() || !segment_pool_install(candidate)) {
        // Leave inert object allocated (mirrors legacy lifetime guarantee).
        return false;
    }
    pool_ = candidate;
    filler_ = std::make_unique<SegmentPoolFiller>(
        *pool_,
        [this, floor_bytes](size_t step) -> size_t {
            const auto mem = sample_host_memory();
            if (!mem) return 0;
            const size_t a = compute_refill_bytes(progress().busy.load(), step, allow_.load(),
                                                  mem->available, floor_bytes);
            if (a == 0) return 0;
            allow_.fetch_sub(std::min(a, allow_.load()));
            return a;
        },
        std::move(thread_init));
    return true;
}

void ParkSegmentHost::kick(size_t cache_budget_bytes, size_t resident_bytes) {
    if (pool_ == nullptr || !filler_) return;
    allow_.store(cache_budget_bytes > resident_bytes ? cache_budget_bytes - resident_bytes : 0);
    filler_->kick();
}

namespace conversation_archive {

bool transfer_session_state(SessionState& from, SessionState& to, const ModelGeometry& g,
                            int64_t upto, const std::vector<int>* save_ids,
                            const ConversationCheckpoint* restore_ck, const char* op_name,
                            std::string& error) {
    const std::string tag = op_name != nullptr ? std::string(op_name) : std::string("session transfer");
    if (!strata_archive_device_sync()) {
        error = tag + ": device sync failed";
        return false;
    }
    if (restore_ck != nullptr) {
        if (!conversation_checkpoint_restore(*restore_ck, to, g, error)) return false;
    } else {
        ConversationCheckpoint ck;
        if (save_ids != nullptr) ck.ids = *save_ids;
        if (!conversation_checkpoint_save(ck, from, g, error) ||
            !conversation_checkpoint_restore(ck, to, g, error)) {
            return false;
        }
    }
    for (int64_t j = 0; j < from.qsa_alloc; ++j) {
        ConversationKv img;
        if (!conversation_kv_save(img, from.qsa_states[from.qsa_ord0 + j], g, upto, true, error))
            return false;
        if (!strata_archive_device_sync()) {
            error = tag + ": device sync failed";
            return false;
        }
        if (!conversation_kv_restore(img, to.qsa_states[to.qsa_ord0 + j], g, upto, true, error))
            return false;
    }
    if (!strata_archive_device_sync()) {
        error = tag + ": device sync failed";
        return false;
    }
    return true;
}

bool transfer_draft_kv(const QsaState& from, const QsaState& to, const ModelGeometry& draft_g,
                       int64_t upto, std::string& error) {
    ConversationKv image;
    if (!conversation_kv_save(image, from, draft_g, upto, false, error) ||
        !conversation_kv_restore(image, to, draft_g, upto, false, error)) {
        return false;
    }
    if (!strata_archive_device_sync()) {
        error = "draft kv transfer: device sync failed";
        return false;
    }
    return true;
}

SaveSessionResult save_session_file(const SaveSessionRequest& req, const SessionState& ss,
                                    const ModelGeometry& g, const QsaState& mtp_kv) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    SaveSessionResult res;
    try {
        std::vector<ConversationCheckpoint> disk_checks;
        std::string why;
        if (!session_save_checkpoints(req.checkpoints, req.save_live, req.ram_admit, disk_checks, why)) {
            res.error = why;
            res.error_code = SessionError::memory;
            return res;
        }
        res.kept_checkpoints = disk_checks.size();
        const ConversationView view{req.live_ids, req.live_images, disk_checks, req.cvec_cached};
        SavedConversation meta;
        std::vector<SessionKvSource> sources;
        if (req.phase) {
            req.phase("capture", req.save_live.state_bytes == UINT64_MAX ? 0 : req.save_live.state_bytes);
        }
        if (!conversation_snapshot_sources(meta, sources, view, ss, g, mtp_kv, res.error)) {
            res.error_code = SessionError::io;
            return res;
        }
        res.capture_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        SessionWriteOptions wo;
        wo.min_free_bytes = req.min_free_disk_bytes;
        wo.progress = req.progress;
        wo.phase = req.phase;
        SessionStatus st;
        if (!session_file_write(req.path, meta, sources, req.identity, res.bytes_written, res.error, wo, &st)) {
            res.error_code = st.error;
            res.published = st.published;
            return res;
        }
        res.dir_flush_unsupported = st.dir_flush_unsupported;
        res.ok = true;
        return res;
    } catch (const std::bad_alloc&) {
        res.error = "not enough RAM to save the session";
        res.error_code = SessionError::memory;
        return res;
    }
}

LoadSessionResult load_session_file(const LoadSessionRequest& req, const SessionState& ss,
                                    const ModelGeometry& g, const QsaState& mtp_kv) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    LoadSessionResult res;
    try {
        SessionReadLimits limits;
        limits.progress = req.progress;
        if (req.park_budget != nullptr) req.park_budget->shrink((size_t) -1);
        limits.admit = req.ram_admit;
        if (!conversation_session_read_limits(limits, ss, g, mtp_kv, req.max_context,
                                              req.max_checkpoints, res.error)) {
            res.error_code = SessionError::io;
            return res;
        }
        SessionStatus st;
        if (!session_file_read(req.path, req.identity, res.image, res.bytes_read, res.error, limits, &st)) {
            res.error_code = st.error;
            return res;
        }
    } catch (const std::bad_alloc&) {
        res.error = "not enough RAM to read the session";
        res.error_code = SessionError::memory;
        return res;
    }
    res.read_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (req.phase) req.phase("validate", res.bytes_read);
    if (!conversation_snapshot_validate(res.image, ss, g, mtp_kv, res.error)) {
        res.error_code = SessionError::none;
        return res;
    }
    res.ok = true;
    return res;
}

}  // namespace conversation_archive
}  // namespace strata::core
