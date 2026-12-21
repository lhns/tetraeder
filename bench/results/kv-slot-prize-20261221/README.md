# Session kv-slot-prize-20261221

- Status: **threshold met for F16 and Q8_0 at 32K rows and for every format at 128K rows; not met for Q8_0/Q4_0 at 32K (7% and 9%).** `planner-elastic-kv` is not parked. Offline, no box; code at the commit that adds this directory.
- Threshold (ADR 0050 addendum 2026-12-21b, set before any run): at least 10% fewer decode synchronous miss bytes per token with the short-context slot count than with the full-reservation one.
- Raw files: `planner-slots.json` (the planner table), `replay-235b-kv-slots.json` (replay of every slot count), `summary.json` (the pairs).

## Commands

Planner table, from `crates/planner/tests/kv_slot_prize.rs`: `KV_PRIZE_OUT=planner-slots.json cargo test -p tetraeder-planner --test kv_slot_prize -- --nocapture`. It reads the committed layout `bench/results/segment-confirm-20261125b/layout.json` (Qwen3-235B-A22B, 94 layers, 4 KV heads, head 128, experts 12.2 MB), sizes the workload as the pool rows with no generation, and takes the planner's fill tier (`feasible_vram_tiers_kv`: the most slots the budget holds, after the CUDA reserve and compute buffers) with the card's nominal GiB as the GPU budget and host RAM not limiting. KV bytes per pool row (all layers): F16 0.

Replay, trace `routing-235b-20261114-041805.trace` (prefetch on, RAM `freq:0.5`, 77 RAM slots):

```
tetraeder-bench replay --trace routing-235b-20261114-041805.trace --vram 9,13,15,16,18,19,30,33,37,39,40,42 --ram 77 \
  --policies freq:0.5 --vram-policy freq,static --decode-window 16 --out replay-235b-kv-slots.json
```

## Planner: VRAM expert slots per layer

| card | KV | 4K rows | 32K rows | 128K rows |
|---|---|---|---|---|
| 24 GiB | F16 | 18 | 13 | none |
| 24 GiB | Q8_0 | 18 | 15 | none |
| 24 GiB | Q8_0/Q4_0 | 18 | 16 | 9 |
| 48 GiB | F16 | 42 | 37 | 19 |
| 48 GiB | Q8_0 | 42 | 39 | 30 |
| 48 GiB | Q8_0/Q4_0 | 42 | 40 | 33 |

"none" is no plan: the dense weights and KV leave room for fewer than the 8 experts of one token. `f8_e4m3` is not in the planner's `KvFormat`, so it is not a row.

## Replay: decode synchronous miss MB per token / disk MB per token (VRAM policy `freq`, the best one)

"Sync saved" is the pair of the 4K-row slot count against the 32K-row or 128K-row slot count (the plan with a full reservation at that pool size), as a share of the full-reservation synchronous bytes.

| card | KV | slots 4K / 32K / 128K | 4K sync / disk | 32K sync / disk | 128K sync / disk | sync saved at 4K vs 32K | vs 128K |
|---|---|---|---|---|---|---|---|
| 24 GiB | F16 | 18 / 13 / 0 | 31.4 / 169 | 39.9 / 216 | no plan | 21% | no plan |
| 24 GiB | Q8_0 | 18 / 15 / 0 | 31.4 / 169 | 35.6 / 196 | no plan | 12% | no plan |
| 24 GiB | Q8_0/Q4_0 | 18 / 16 / 9 | 31.4 / 169 | 33.9 / 186 | 47.2 / 261 | 7% | 33% |
| 48 GiB | F16 | 42 / 37 / 19 | 4.5 / 29 | 6.8 / 39 | 29.2 / 159 | 34% | 85% |
| 48 GiB | Q8_0 | 42 / 39 / 30 | 4.5 / 29 | 5.4 / 33 | 13.3 / 70 | 18% | 66% |
| 48 GiB | Q8_0/Q4_0 | 42 / 40 / 33 | 4.5 / 29 | 4.9 / 31 | 10.0 / 54 | 9% | 55% |

The same with VRAM policy `static` (the engine as built) is in `summary.json`; it gives larger savings at 48 GiB (84% at 32K F16) because `static` at 42 slots is nearly free of misses.

## Verdict

- Against the threshold (at least 10% fewer decode synchronous miss bytes): **met** at 32K rows for F16 (21% at 24 GiB, 34% at 48 GiB) and Q8_0 (12%, 18%), and at 128K rows for every format (33% to 85%, or no plan at all at 24 GiB for F16 and Q8_0). **Not met** at 32K rows for Q8_0/Q4_0 (7% at 24 GiB, 9% at 48 GiB): a 4-bit V cache already returns most of the slots.
- So the prize exists where a deployment reserves a long pool in F16 or Q8_0: slots given to KV that short requests do not use turn into disk reads. `planner-elastic-kv` is not parked. The prize shrinks with KV bytes, which makes the format axis the cheaper first step (Q8_0/Q4_0 recovers about as much as elasticity at 32K), then elasticity for the 128K pools.
- Limits: one trace, one machine shape (77 RAM slots held fixed whatever the VRAM count, and 42 VRAM + 77 RAM slots leave only 9 experts per layer on disk, so the 48 GiB rows are near the floor of misses); nominal card sizes as budgets (a desktop card has less free); the slot count is an upper bound for the elastic design because growing KV takes slots at run time, with the copy cost the replay does not charge. Quality of Q8_0/Q4_0 is not in this prize (ADR 0050 (b)).
- Context-depth weighting: skipped. No per-request context-depth log is available locally; the committed `bench/results/phase4-record/claude-code-proxy/cache_classes.txt` has only totals (74 requests, 1.31 M prompt tokens for llama-server, about 17.6K per request on average, 92 to 93% cached). The mean sits between the 4K and 32K pool sizes; per-request depths would be needed for a share.
