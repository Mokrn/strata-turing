// Pure-CPU unit tests for ConversationArchive (CompositeParkBudget, ParkSegmentHost policy,
// and SaveSession/LoadSession error & admission paths). Requires no GPU and no model weights.
#include "strata/core/conversation_archive.hpp"

#include <cstdio>
#include <string>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

class FakePoolBudget final : public strata::core::SegmentPoolBudget {
public:
    explicit FakePoolBudget(size_t bytes) : bytes_(bytes) {}
    size_t idle_bytes() const override { return bytes_; }
    size_t shrink(size_t want) override {
        ++shrink_calls;
        const size_t given = want < bytes_ ? want : bytes_;
        bytes_ -= given;
        return given;
    }
    size_t bytes_ = 0;
    int shrink_calls = 0;
};

void test_composite_park_budget() {
    using strata::core::CompositeParkBudget;

    FakePoolBudget seg(300);
    size_t ck_bytes = 500;
    int ck_shrink_calls = 0;
    CompositeParkBudget budget(
        nullptr,
        [&]() { return ck_bytes; },
        [&](size_t want) {
            ++ck_shrink_calls;
            const size_t given = want < ck_bytes ? want : ck_bytes;
            ck_bytes -= given;
            return given;
        });

    check(budget.idle_bytes() == 500, "secondary-only idle_bytes");
    budget.set_primary(&seg);
    check(budget.idle_bytes() == 800, "primary + secondary idle_bytes");

    // Shrink <= primary: only primary is touched (cheaper to top up)
    check(budget.shrink(200) == 200, "shrink satisfied by primary");
    check(seg.idle_bytes() == 100 && ck_bytes == 500 && ck_shrink_calls == 0,
          "primary shrunk first without touching secondary");

    // Shrink > remaining primary: drains primary then takes remainder from secondary
    check(budget.shrink(250) == 250, "shrink spans primary and secondary");
    check(seg.idle_bytes() == 0 && ck_bytes == 350 && ck_shrink_calls == 1,
          "remainder reclaimed from secondary");

    // Shrink all remaining
    check(budget.shrink((size_t) -1) == 350, "shrink all drains secondary");
    check(budget.idle_bytes() == 0, "fully drained");
}

void test_park_segment_host_policies() {
    using strata::core::ParkSegmentHost;

    constexpr size_t MiB = 1024ull * 1024ull;
    constexpr size_t GiB = 1024ull * MiB;

    // Arena cap: min(want_mib * MiB, budget / 4)
    check(ParkSegmentHost::cap_arena_bytes(0, 8 * GiB) == 0, "0 MiB want -> 0");
    check(ParkSegmentHost::cap_arena_bytes(512, 0) == 0, "0 budget -> 0");
    check(ParkSegmentHost::cap_arena_bytes(512, 8 * GiB) == 512 * MiB, "want < quarter budget");
    check(ParkSegmentHost::cap_arena_bytes(4096, 8 * GiB) == 2 * GiB, "want capped at quarter budget");

    // Refill permit: blocked when engine is busy, bounded by step/allow and (floor + 1 GiB) headroom
    check(ParkSegmentHost::compute_refill_bytes(/*busy=*/true, 64 * MiB, 256 * MiB, 16 * GiB, 2 * GiB) == 0,
          "busy engine refuses refill");
    check(ParkSegmentHost::compute_refill_bytes(false, 64 * MiB, 256 * MiB, 16 * GiB, 2 * GiB) == 64 * MiB,
          "idle engine with headroom grants min(step, allow)");
    check(ParkSegmentHost::compute_refill_bytes(false, 64 * MiB, 16 * MiB, 16 * GiB, 2 * GiB) == 16 * MiB,
          "capped by allow");
    // Available RAM == floor + 1 GiB + 32 MiB -> 64 MiB step refused, 32 MiB step granted
    check(ParkSegmentHost::compute_refill_bytes(false, 64 * MiB, 256 * MiB, 3 * GiB + 32 * MiB, 2 * GiB) == 0,
          "insufficient headroom above floor+1GiB refused");
    check(ParkSegmentHost::compute_refill_bytes(false, 32 * MiB, 256 * MiB, 3 * GiB + 32 * MiB, 2 * GiB) == 32 * MiB,
          "exact headroom above floor+1GiB granted");
}

void test_save_load_admission_and_shrink() {
    using namespace strata::core;
    using namespace strata::core::conversation_archive;

    SessionState ss{};
    ModelGeometry g{};
    QsaState mtp{};

    // 1. Save refused by RAM admission before touching disk/GPU
    {
        SaveSessionRequest req;
        req.path = "/nonexistent/should_not_write.strata";
        req.save_live.state_bytes = 1024;
        req.ram_admit = [](uint64_t, std::string& why) {
            why = "simulated low RAM";
            return false;
        };
        const SaveSessionResult r = save_session_file(req, ss, g, mtp);
        check(!r.ok && r.error_code == SessionError::memory && r.error == "simulated low RAM",
              "save_session_file propagates admission failure as SessionError::memory");
    }

    // 2. Load shrinks park_budget upfront even if subsequent limit/file step fails
    {
        FakePoolBudget park(4096);
        LoadSessionRequest req;
        req.path = "/nonexistent/does_not_exist.strata";
        req.max_context = 4096;
        req.max_checkpoints = 2;
        req.park_budget = &park;
        req.ram_admit = [](uint64_t, std::string&) { return true; };
        const LoadSessionResult r = load_session_file(req, ss, g, mtp);
        check(!r.ok, "missing session file fails load");
        check(park.idle_bytes() == 0 && park.shrink_calls == 1,
              "load_session_file shrinks park_budget before read");
    }
}

}  // namespace

int main() {
    test_composite_park_budget();
    test_park_segment_host_policies();
    test_save_load_admission_and_shrink();
    if (g_fail) {
        std::fprintf(stderr, "conversation_archive_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::puts("conversation_archive_test: PASS");
    return 0;
}
