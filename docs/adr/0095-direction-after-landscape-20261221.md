# 0095. Direction after the 2026-12-21 landscape read

Status: Accepted (advisor, delegated by the owner 2026-12-21; the owner's go-ahead the same day). Inputs: [docs/notes/landscape-20261221.md](../notes/landscape-20261221.md), [docs/notes/external-reads.md](../notes/external-reads.md) (2026-12-21), [docs/notes/mflashkv-study.md](../notes/mflashkv-study.md).

## Context

- llama.cpp mainline is 1133 commits past our pin b12426. It has MTP and DFlash2 drafting for Qwen4 and qwen35, a reworked MoE cache (in-graph lookup, pipelined direct I/O, pinned experts) and, since 2026-12-17 (#34318, after the v1.2.0 milestone of 12-16), `--moe-cache-fit`, which picks its cache arguments from free VRAM, RAM and CPU count. Our larger-than-RAM ratios (1.37 to 1.44, 2026-11-13) were measured against the b12426 cache.
- Single-model engines (the Strata family, QEngine) lead batch-1 speed on the models they support through drafting, own low-bit packs and per-model kernels. Colibri v2.3 and v2.4 compete in larger-than-RAM. Mantiq calibrates a single machine's tiering; GPUStack schedules engines over hosts from estimates. Placement across hosts stays manual everywhere, llama.cpp RPC included.
- Case S (ADR 0091): 16 session directories from 2026-11-26 to 12-01, about ten rented pairs, no model download, about 5 USD; every stop came from the rented test bed (host properties, availability, link jitter) or our tooling (idle watchdog, call budget), not from the engine. After a box is destroyed its machine often leaves the market for hours.
- MFlashKV's read timing comes from a retrained sparse-attention indexer (layer L selects from layer L-2's state), not from a scheduler; GPU-initiated I/O moves KV only and needs exclusive drive control. One idea transfers: seeding the cache from the prefill tail before decode.

## Decision

1. **Niche.** Placement on mixed hardware and models larger than RAM. No per-model kernels and no chase of batch-1 speed on popular models; drafting is the general part of that gap and comes with the engine pin refresh.
2. **Case S is parked; the M3 gate stays as ADR 0091 wrote it.** Node `bench-phase6-exit-s-2` is parked. It resumes when the owner has two machines of their own, or when the defect nodes `cluster-busy-pattern-phase6` and `cluster-call-budget-start` are fixed and the credit covers two downloads. The 11 USD search floor of 2026-11-29 ends with the park. No ruling on host 43425 while parked.
3. **Baseline pin before engine pin.** `vendor/PIN` keeps the engine pin (`commit`) and the baseline (`baseline_commit`) apart. The baseline moves first, to a `b` tag at or after #34318 (node `bench-baseline-pin-refresh`): an image rebuild, no patch-queue rebase. The re-measure against it (node `bench-moe-cache-fit-pair`) decides what the engine rebase (node `engine-pin-refresh`) is for. Its bar, set before any box: the worst pair at or above 1.0 beyond the noise band and the beyond-RAM claim stands; below it, this ADR is reopened.
4. **NVMe.** No GPU-initiated I/O (it helps small random reads, ours are 1 MiB chunks and whole snapshots, and rented containers allow no kernel module). The prefill-tail warm-up is tried offline in the replay first (node `memory-tail-warm-replay`), under an ADR 0050 addendum that states its threshold before the run.

## Consequences

- Box money goes to one re-measure box before any pair: the new baseline with `--moe-cache-fit` on a small model before the 142 GB download, the busy-pattern check on the same box.
- The engine rebase (ggml 1.3.0, `llama_batch_ext`, six patches) is scoped read-only first and built only after the re-measure; MTP through libllama follows it.
- Multi-node work stops except the two defect fixes, which run when a CI lane is free.
- The survey's "proposed direction" section is superseded by this ADR where they differ.
