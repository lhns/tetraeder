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

## Addendum 2026-12-21: KV cache items rated (advisor, delegated by the owner; the owner asked for the rating)

The tree's `outcome` field stays for measured verdicts; these are priorities.

| Item | Rating | Action |
|---|---|---|
| KV against expert slots (capacity, growth, elastic KV) | High, unproven: the one KV item that is a placement decision; beyond RAM every slot given to KV becomes disk reads | `planner-kv-slot-prize` offline, then `planner-elastic-kv` |
| Low-bit KV formats, `--kv auto` | High, cheap: built, unmeasured; halving KV bytes is the cheapest way to win slots back | a format axis of the prize replay |
| KV in host RAM (`memory-kv-host`) | Medium: the same trade one tier down, and host KV costs RAM slots (node b's RAM cache was 54.70 of 56.98 GB at cut 44) | folded into the elastic design |
| Prefix disk tier (`--cache-disk`) | Medium-low: built, unmeasured | check its restore prices load against recompute like `cluster-remote-kv`; measure on a later session |
| Prefix reuse | Done: TTFT median 0.93 to 0.94, p90 0.84 | none |
| Layout, chunked against paged | Done: paged refuted at its threshold (ADR 0067) | not reopened |
| KV read bandwidth at long context | Low for the niche: beyond-RAM decode is disk-bound, in-VRAM kernels are ggml's | none |
| 3 to 4 bit KV codecs (TurboQuant) | Watch: an own codec is patch-queue work this ADR rules out | take it from ggml if it lands |
| Live KV on NVMe (MFlashKV style) | Parked: dense attention reads the whole cache each step | only for sparse-attention models |
| Remote prefix move | Parked with Case S | none |

Order unchanged: the tail replay, then the prize replay on the same lane, then the baseline pin and its box.
