# Domain Glossary (`strata-turing`)

Shared domain terms for architecture seams and modules in `strata-turing`.

- **QsaStorage**: Deep storage module encapsulating QSA K/V pool layout (`fp16`, `int8`, `q4`, `k8v4` hybrid, rotation, and host-streamed mirroring), QSA Indexer pooled/tail/dead storage (`fp32` / `fp16`), `IndexerOwnership`, snapshot plane descriptors (`KvPlaneDescriptor`), and zero-overhead K/V append dispatch.
- **KvPlaneDescriptor**: Five-plane storage descriptor (K data, V data, K scales, V scales, Indexer pooled) carrying pointers, byte sizes, per-(cell, head) row widths, and format/rotation/FP16 tags for snapshots, hashing, and validation.
- **IndexerOwnership**: Per-QSA-layer ownership state under TP=2 (`STRATA_TP_QSA_IDX_SPLIT=1`), distinguishing locally owned indexer pools (`idx_peer_owned == false`) from peer-owned layers whose top-k selections arrive over NVLink P2P.
