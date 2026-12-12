# Domain Glossary (`strata-turing`)

Shared domain terms for architecture seams and modules in `strata-turing`.

- **QsaStorage**: Deep storage module encapsulating QSA K/V pool layout (`fp16`, `int8`, `q4`, `k8v4` hybrid, rotation, and host-streamed mirroring), QSA Indexer pooled/tail/dead storage (`fp32` / `fp16`), `IndexerOwnership`, snapshot plane descriptors (`KvPlaneDescriptor`), and zero-overhead K/V append dispatch.
- **KvPlaneDescriptor**: Five-plane storage descriptor (K data, V data, K scales, V scales, Indexer pooled) carrying pointers, byte sizes, per-(cell, head) row widths, and format/rotation/FP16 tags for snapshots, hashing, and validation.
- **IndexerOwnership**: Per-QSA-layer ownership state under TP=2 (`STRATA_TP_QSA_IDX_SPLIT=1`), distinguishing locally owned indexer pools (`idx_peer_owned == false`) from peer-owned layers whose top-k selections arrive over NVLink P2P.
- **TpComm**: Deep TP=2 communication module owning NVLink P2P and host-pinned ring transport (decode/prefill AllReduce, QSA Indexer selection exchange, and rank-0 logits gather with host fallback).
- **TpStepCursor**: Lightweight per-graph-capture / per-prefill-pass cursor owned by callers to advance deterministic `TpComm` AllReduce step counters without exposing raw protocol integers.
- **TpQsaExchange**: Value handle encapsulating TP=2 QSA Indexer split activation, local vs peer ownership, ring slot selection, split-window signal/reset protocol, and decode/prefill P2P push/recv.
- **ConversationArchive**: High-level façade module (`conversation_archive.hpp`) consolidating session slot-to-slot state/KV transfer, atomic session file save/load, and parked-conversation pool budgets (`CompositeParkBudget`, `ParkSegmentHost`) over the low-level `conversation_*` primitives.
- **ExpertPool**: Policy and planning module (`expert_pool.hpp`) encapsulating TP=2 dual-GPU heat-balanced resident-expert swap planning (~47%/53% CUDA0/CUDA1), peer-only swap planning, prefill pre-warm heat blending, and RAII-safe boosted idle/prewarm rebalancing.
- **QsaSmPolicy**: Pure-C++ SM-aware kernel dispatch seam (`qsa_sm_policy.hpp`) unifying QSA block-scorer backend selection (`Sm75Tc3Pass` / `Sm75Tc1Pass` / `Simt1` / `Simt2` / `AmpereTc` / `WarpFallback`) and prompt-attention SM profiling across Turing, Volta, Ampere, Ada, and Blackwell.
