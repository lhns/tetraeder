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

## Addendum 2026-12-21: what to take from other engines, tuned kernels, the open leads (advisor, delegated by the owner; the owner asked for both ratings)

**Tuned kernels.** No kernel-plugin interface now; decision 1 stands.
- A kernel fits per op, not per engine. Attention, norms and the router sit in VRAM, so a tuned kernel fits there as a ggml backend op; an expert kernel fits only if it reads our slot tensors in their GGUF formats. Strata's kernels read its own packs and cache index and replace its executor and plan, so they cannot sit under our tiering.
- The seam exists: the patch queue (rule 8), with patch 0002 (the IQK kernel from KTransformers) as the precedent. The unit is one op, one format, one backend, keyed by quant format, never by model.
- It does not move the bar today: none of Strata's four families is the 235B, and the one shared model, Qwen3.6-35B-A3B, runs through libllama here.
- What could reopen it: the time shares of one beyond-RAM decode step. ADR 0045 point 4 already bounds read waits at 18% of the builder's decode in the measured regime, so compute is most of the step there; the re-measure box logs the full split (read wait, CPU expert, GPU expert, dense) from the ADR 0054 step parts. A large CPU expert share argues for the ik_llama.cpp CPU MoE kernels as format-keyed patches after the engine rebase.

**What to take, ordered by upkeep:** through the pin first (free), then format-keyed patches (each is rebase work at every pin move; there are six), then ideas proven in replay; never per-model engines. Licenses are the owner's call (owner, 2026-12-21: "ignore the licenses. thats my responsibility"); copied code still gets its `docs/sources.md` row and keeps its copyright notice (rule 8), which records where code came from.

| Source | Take | How | Priority |
|---|---|---|---|
| llama.cpp mainline | drafting, FP8 KV, new architectures, cache work on the libllama path | `engine-pin-refresh` | highest |
| ik_llama.cpp | CPU MoE kernels for experts computed on the CPU; #3060 overlap | patch queue after the rebase | high if the CPU expert share is large |
| llama.cpp #34318, #33698 | the picker's heuristics, pipelined direct I/O | read only: a baseline for the planner, ideas for the reader | medium |
| Colibri v2.3 | CPU and GPU expert overlap | `memory-overlap-study` | high |
| Strata | elastic KV, the EP split, its expert-cache policy | ideas; the cache policy in replay if the parity note specifies it | medium; kernels no |
| MFlashKV | prefill-tail warm-up | `memory-tail-warm-replay` | running |
| Mantiq, Magnitude | first-run calibration | `planner-first-run-calibration` | parked |
| vLLM, SGLang, KTransformers, GPUStack | nothing new | baselines or references | none |
| RustingStrata, Speedy, Unsloth Studio | nothing beyond ideas | RustingStrata's speed claim is unverified, Speedy is a Strata fork with per-model engines, Unsloth's tool-call repair idea is already taken | none |

**The open leads, placed:** `memory-overlap-study` (high, next), `bench-colibri-repin` (high, after the baseline), `bench-planner-vs-manual` (high, after the pair), `memory-prefetch-depth-replay` (medium, next on the replay lane), `memory-prefix-disk-measure` (medium-low, parked; the code read first), `bench-inferssd-pair`, `planner-first-run-calibration`, `bench-gpustack-baseline` (low, parked), `ops-engine-watch` (low, next). The Strata re-pin rides `serving-mtp-libllama`'s judged pairing.

## Correction 2026-12-21 (advisor, delegated by the owner; after the engine rebase scoping pass, ADR 0096)

Three statements above were wrong; this replaces them where they differ.
- **Context bullet 1, decision 1, consequence 2 and the take-table row "llama.cpp mainline":** drafting does not come with the engine pin refresh. The MTP and DFlash C API is already in our pinned `llama.h`; the draft loop is `common/speculative.cpp`, which our build leaves out. `serving-mtp-libllama` needs a draft loop of our own (a Rust port or a C shim; its ADR checks first whether the `common` route of `crates/ggml-sys/shim/schema.cpp` works). Only Qwen4 MTP needs the rebase. It starts after the re-measure: large, and off the niche path.
- **Consequence 2, "ggml 1.3.0, `llama_batch_ext`":** the API port is close to zero. The pin is already llama 1.0.0 (#32190), we already call `llama_batch_ext`, and none of the 316 names our crates use changed at b13489. Three patches are upstream (#34492 for 0001, #32378 for 0003, #33618 for 0004), 0002 needs a `dst->type == F32` guard (#33024), 0005 and 0006 apply unchanged. The cost is the patch queue, re-recorded goldens and two parity boxes.
- **Order:** the rebase's CI part no longer waits for the re-measure. It starts when lane l2 is free after the replay chain, branched from main after the baseline merge (both edit `vendor/PIN`), and stays unmerged until the re-measure session ends.
- **Re-measure bar:** unchanged, with one sentence added: a loss is confounded by kernels the rebase would bring, so a reopen starts with one rerun on the rebased engine. Only ggml backend changes are a real confound (our builders get them); `llama-moe-cache.cpp` changes reach libllama only.
- **FP8 KV:** the CUDA kernels are at the pin, but our `build.rs` flash-attention list (`GGML_CUDA_FA_QUANTS`) leaves out `f8_e4m3`; adding it is a small node independent of the rebase (`engine-fp8-kv-fa`) and a fourth format for the KV prize.
- The weekly rebase job failed its last five runs (2026-11-16 to 12-14): node `ops-rebase-weekly-failing`.

## Correction 2026-12-21, after the overlap study (advisor, delegated by the owner; `docs/notes/overlap-study.md`)

- The kernel addendum and `bench-moe-cache-fit-pair` say the re-measure box logs a "GPU expert compute" share from the ADR 0054 step parts. It cannot: `StepProfile` has no GPU expert field, and the ADR 0050 probe was never built. The share needs new code, node `memory-gpu-group-probe`, testable on the CPU and carried by that box.
- The same study puts CPU experts at about half of a beyond-RAM decode step (about 100 of 200 ms at 10 VRAM slots, inferred from the committed runs). That strengthens the ik_llama.cpp CPU MoE kernel row of the take table (format-keyed patches after the rebase); the box's CPU part of CPU segments decides it.
- ADR 0050 stage 2 is not built as designed (its addendum of this date); the reopen gate is the probe.
