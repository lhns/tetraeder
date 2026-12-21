# 0097. Elastic KV: a validated band table, switched layer by layer at a quiesce point

Status: Proposed (draft 2026-12-21, tags [code] / [doc] / [inferred]; ruling below; gated on three checks). Tree node `planner-elastic-kv`. Builds on ADR 0031, 0055, 0067, 0074, 0086, 0095 (KV addendum). Revisits the order of ADR 0084 step 1. Design rulings: advisor, delegated by the owner 2026-12-21. Build waits for `bench-moe-cache-fit-pair` and `planner-validator-per-layer-sizes`.

Tags: [code] read at main 6f140774, [doc] read in a doc or session README, [inferred] reasoning to confirm when built.

## Context

### What full reservation costs

The planner reserves KV for the whole context before it places slots: `layer_kv = kv_bytes_per_token_per_layer_as(kv) * workload.n_ctx()` (`crates/planner/src/candidate.rs:182`) [code].

In the prize replay, the 4K-row slot count has fewer decode sync miss bytes than the full reservation, as a share of the full reservation's bytes [doc: `bench/results/kv-slot-prize-20261221/README.md`]:

| Pool rows | KV format | Fewer sync miss bytes |
|---|---|---|
| 128K | all formats | 33 to 85% |
| 32K | F16, Q8_0 | 12 to 34% |
| 32K | Q8_0/Q4_0 | 7 to 9% |

On the 235B, one slot per layer is about 1.15 GB (94 x 12.2 MB). Going from 4K to 32K F16 rows adds about 5.4 GB, which is 5 slots (18 to 13 on a 24 GiB card) [doc, arithmetic].

### Can a slot arena release VRAM to the KV pool without a reload?

Not today.

- **Slots share a buffer with the dense weights.** `load_weights` (`crates/model/src/qwen3moe.rs:2650`) builds the dense weights and every layer's `*_exps` slot tensors in one ggml context, with one `alloc_weights` call (`ne[2] = slots`, one count for all layers). That is one backend buffer, and it is freed only whole when its `Context` drops (`crates/ggml-sys/src/ggml/context.rs:58-73, 479`) [code].
- **KV size is fixed at load.** `alloc_kv_layers` (`crates/model/src/attn.rs:188`) puts every layer's K and V, `[n_embd_kv, n_rows]`, in one context and one buffer. The rows and the capacity of `KvPool::new(Chunked::new(kv_rows))` are fixed at load (`qwen3moe.rs:720, 800`; `qwen3.rs:415`) [code].
- **Nothing in the model path can place or free a part of a buffer.** The model's tensors come from `ggml_backend_alloc_ctx_tensors_from_buft` (`backend.rs:374-425`). The raw `buft_alloc_buffer` path (`crates/memory/src/ggml.rs`) serves only the ADR 0031 `Arenas`, which no crate outside `crates/memory` uses (grepped `executor`, `engine`, `tetraeder`) [code].
- **The logical shrink is unused.** `LayerSlots::set_active` and `SlotCache::set_budget` (`slots.rs:217, 639`) narrow slot use, free no VRAM, and have no callers outside `crates/memory` [code].
- **Reusing freed slot tails as KV rows cannot work.** Attention reads rows `[0, n_kv)` of one contiguous tensor per layer (ADR 0067), and a freed tail is a hole in each layer's tensor. It would need a paged gather or a ggml patch [doc, inferred].

### The fallback the ruling names, and its price

`SwitchableEngine::restart` drains, drops the scheduler and loads the plan (ADR 0055) [doc]. On the 235B it would:

- reload the dense weights;
- drop the RAM tier, which is anonymous memory from `alloc_weights(cpu)` (`experts.rs:422`): 77 slots x 1.15 GB, about 88 GB, filled again from disk;
- drop the prefix cache, which lives in the scheduler [code, inferred].

The tiers are exclusive for the hot set: pinned compute-tier experts "never reach the RAM tier" (`freq_pins`, `slots.rs:362`) [code]. So any VRAM refill of the hot set reads from disk. `DRAIN_S = 5` and `RELOAD_S = 10` are estimates (`crates/planner/src/diff.rs:26`) [code].

### Other facts the design relies on

- **Idle sequences hold rows.** Finished sequences stay resident as idle prefixes and keep their pool rows. They can be saved to host RAM and freed (`scheduler.rs:1338, 1452`; ADR 0049/0074) [code].
- **The plan already validates budget variants.** `PhaseBudget` is a validated variant inside fixed arenas, checked once per phase (`validate.rs:946`) [code].
- **Today's validator charges slots at the stage maximum.** It charges `slots x layers x max_expert` (`validate.rs:932`). `planner-validator-per-layer-sizes` will charge each layer at its own largest expert [code, doc].
- **The tensor-parallel 235B path is out of scope.** It refuses `expert_slots` and `ram_slots` (`qwen3moe_shard.rs:54-61`), so bands there would be KV only [code].

## Decision

### 1. Band table in the plan IR (`crates/plan`)

`Stage` gains `kv_bands: Vec<KvBand>`. Empty means one band, which is today's plan.

```rust
pub struct KvBand {
    pub rows: u32,                     // pool rows, multiple of KV_PAD
    pub kv: Vec<DeviceBytes>,          // KV bytes per device at `rows`
    pub expert_cache: Vec<SlotCache>,  // slots per MoE layer, per device and tier
}
```

- **Shape.** Rows strictly ascend. Slots never increase as rows grow, and never fall below `n_expert_used`.
- **Last band.** It equals the stage's `kv` and `expert_cache`, so the full reservation stays the ceiling.
- **Stages.** Band `i` has the same rows in every stage: the pool rows belong to the same sequences in every pipeline stage.
- **KV format.** It stays per plan (`Assign.kv_format`). A per-band format would re-encode live rows, and the prefix cache never restores across formats (`prefix_cache.rs:1-8`) [code].

### 2. Validator

For each band, the validator expands the stage with that band's `kv` and `expert_cache` and runs the existing capacity checks, so rule 5 holds at every band.

- **Slot bytes** are charged per layer, at that layer's largest expert.
- **KV bytes** must be at least `rows` x the format's bytes per row; rotation buffers add to that.
- **Band shape** is checked against section 1.
- **Transition headroom.** The validator charges one layer's largest new tensors as switch headroom (section 4).

### 3. Planner (`crates/planner`)

- **Footprint by rows.** `footprint` takes rows instead of `workload.n_ctx()`, the substitution the prize test made.
- **`build_band_table`.**
  - Row grid: 4096, doubling, then `n_ctx`.
  - Slots per band: the fill tier from `feasible_vram_tiers_kv` at each row count, with RAM slots held fixed.
  - Adjacent bands with equal slots are merged.
  - A band is dropped when its depth-weighted gain over the next band is below its amortized switch cost.
- **Format.** One table is built per format (F16, Q8_0, Q8_0/Q4_0). The cost model scores each table and the lowest expected request time wins, with no fixed order between fewer slots and fewer bits.
  - This replaces ADR 0086's fixed ladder when bands are on, so it needs a superseding ADR. The default stays F16 (rule 3).
  - Quality of the lower-bit formats stays gated by ADR 0050 (b).
- **Cost model inputs.**

| Input | Source |
|---|---|
| Decode sync miss bytes per token at a band's slots | `time_model` disk curve, miss rates calibrated by replay |
| KV read bytes per step at `rows` | device bandwidth |
| Bytes per row | the KV format |
| Depth distribution of high-water rows | none exists locally (prize README); default is `--plan-workload`, later the metric below |
| Rebind cost | measured drain; one D2D copy of surviving slots and live rows; 2 allocations and 2 frees per layer; graph rebuild |
| Restart cost | dense reload, plus RAM tier refill (`ram_slot_bytes` over the disk curve), plus lost prefix cache priced as re-prefill |

- **`explain`** lists the bands, the format chosen and why.

### 4. Runtime switch

**Proposed mechanism: drain and rebind, layer by layer. It needs an advisor ruling, because the ruling named restart.** It needs no ggml patch.

1. **Load.** Each layer's slot tensors and KV tensors get their own context, separate from the dense weights.
2. **Quiesce.** The scheduler stops stepping at a step boundary. Every in-flight prefetch is joined (`finish_prefetch`) and its result discarded, because a read landing in a freed slot would corrupt the new tensor. The kept step graphs and scheduler allocations are dropped.
3. **Growing (slots to KV), per layer.**
   - Allocate the smaller slot tensor.
   - Copy the surviving residents device to device, keeping the pinned hot set first (`set_active` order) and refilling nothing from disk.
   - Free the old slot tensor.
   - Allocate the larger K and V, copy rows `[0, old_rows)`, and free the old ones.
   - Peak above the band: one layer's new tensors, about 0.5 GB [inferred].
   - Live sequences keep their rows, so nothing is snapshotted. `Chunked` gains `set_capacity(rows)` and keeps its runs.
4. **Shrinking (KV to slots).** Only when no sequence is in prefill or decode.
   - Idle sequences beyond the lower band's rows are saved to the prefix cache, or dropped if its budget is full. Losing in-place prefix reuse is the price of the ruling; this ADR reads "live" as prefill or decode.
   - Then the KV is reallocated smaller and the slot tensors larger, per layer. The new slots start empty and fill through misses and prefetch.
   - A dwell, as in the replanner, and a predicted gain above the switch cost prevent flapping.
5. **Who triggers.**
   - **At admission**, when `reserve(prompt + min(max_tokens, GROW))` would return `Full` at the current band but fits a higher one, the request waits in the queue (not 429) and the engine switches up first.
   - **Mid-decode**, a live sequence that hits `Full` makes the next step boundary a switch.
   - **In a pipeline**, stage 0's scheduler triggers and the band index travels ahead of the next step, so every stage rebinds at the same boundary [inferred].
   - **Band axis.** The axis is the Chunked high-water row, not the sum of lengths, because the tensors must cover the highest reserved row [inferred from `chunked.rs`].
6. **Initial band.** Lowest at load. The first admission picks its band while the slots are still empty, so a long first request pays allocation only. The full-context arm of the judge then pays no refill.
7. **Failure.** If an allocation fails, the engine rolls back to the old layer tensors, which are freed only after the new ones exist, and raises the alert.

**Ruled fallback: drain and restart** (ADR 0055) with the band lowered as a plain plan. It is used where rebind does not exist (libllama keeps the full reservation, and so does the tensor-parallel path). The cost model prices it with its reload and RAM tier refill, so on the 235B it will rarely beat the full reservation [inferred].

### 5. ADR 0084 revisited

Host KV is the same trade one tier down. In the band table, a band's `kv` can hold a host entry, with those layers' attention on the CPU, against a lower RAM slot count. Since Qwen3 is all full attention, this only buys fit, for rows where VRAM cannot hold top-k slots: 128K F16 or Q8_0 on 24 GiB has no plan today [doc].

- ADR 0084 step 0 (libllama `--no-kv-offload`) stays independent.
- Step 1 becomes a band option after VRAM bands, behind its read-rate probe and its pairs A and B.
- An addendum to ADR 0084 records the new order; its decision is unchanged.

## Consequences

- **The plan stays static and validated.** The engine moves only between bands the validator checked, at quiesce points.
- **The cost of a switch.** A long request arriving during short traffic waits one rebind. It is priced, measured and alerted.
- **Host memory is not used during growth.** No snapshot is taken. A shrink saves idle sequences inside the prefix cache budget, which the validator already charges [inferred].
- **ADR 0031 arenas stay unwired.** Wiring them is a separate question.
- **Rule 6.** Metric names are inferred and follow `crates/telemetry`.
  - Metrics: `tetraeder.kv.band`, `tetraeder.kv.band_switches` (direction, mechanism, outcome), `tetraeder.kv.band_switch.duration` (by part: drain, copy, alloc, rebuild), `tetraeder.kv.high_water_rows` (histogram per request, the depth distribution), `tetraeder.kv.waiting_for_band`. The existing `tetraeder.memory.used` for `kv` and `slots` follows the band.
  - Panel: "KV bands" in the overview dashboard.
  - Alerts: more than 6 switches in 10 min; a switch taking over twice its predicted time; any rollback.

## Test plan

- **Rule 4.** Band tables are built and validated on every simulated hardware fixture and fault, for each format and both layouts.
- **Rule 5, proptest.**
  - (a) Every band of every planner-built plan fits every device, with per-layer charging.
  - (b) Band shape: rows ascend, slots never increase, the last band is the full reservation, and slots are at or above top-k.
  - (c) Each unit is computed exactly once in every band.
  - (d) A band controller on the fake allocator (`crates/memory/src/fake.rs`), driven by random admit, grow, finish and idle traces:
    - live bytes never exceed capacity at any allocation, including the headroom of one layer;
    - every switch ends in its target band with `KvPool::capacity() == rows`;
    - live sequences' rows and slot residents come out unchanged.
  - (e) No shrink happens while a sequence is in prefill or decode.
- **Rule 2.** Greedy golden sequences with forced up and down switches mid-generation equal the run without switches, on the CPU and on CUDA (label `cuda`).
- **Oracle.** Each band matches an independent footprint oracle at its edges (the pattern from ADR 0086).
- **Judge.** One box in the next 235B session, with no download of its own. The band plan is paired against the full reservation at the same `n_ctx` and format, with repeats interleaved.
  - It must win beyond the noise band on short-context requests.
  - It must be level within the noise band at full context.
  - Switch times are logged against their predictions.

## Work plan

| # | Work | Size |
|---|---|---|
| 1 | Plan IR `KvBand`, per-band validation, properties (a) to (c), after `planner-validator-per-layer-sizes` | S to M |
| 2 | Planner: footprint by rows, `build_band_table`, format tables, switch-cost terms, `explain`, fixture runs | M |
| 3 | Engine: per-layer slot and KV contexts, `rebind` (quiesce, prefetch join, copies, rollback), `Chunked::set_capacity`, golden switch test | M to L |
| 4 | Scheduler band controller: admission and mid-decode triggers, shrink with dwell, pipeline band message, properties (d) and (e) | M |
| 5 | Lowering and serve: `recognize` and `lower` round-trip bands and formats (the plan path is F16 only today); restart fallback | M |
| 6 | Telemetry, in the PRs of items 3 and 4 | S |
| 7 | Box judge, riding the next 235B session | S |
| 8 | Host KV band (ADR 0084 step 1), after its probe | M |

## Open

- **Rebind as the mechanism** instead of restart needs an advisor ruling.
- **CUDA allocation churn.** 94 x 4 allocations and frees per switch, and whether freed per-layer buffers stay usable for the different sizes. Test on the box, with rollback as the guard [inferred].
- **Depth distribution.** Until the metric exists, the band pruning rests on the workload default.

## Ruling 2026-12-21 (advisor, delegated by the owner)

- **Mechanism: rebind.** Per-layer slot and KV tensors in their own contexts, reallocated at a quiesce point with the surviving slots copied device to device. This replaces the earlier fallback ruling: drain-and-restart per band is not built, since a restart that refills an 88 GB RAM tier from disk can never pay for a band on the 235B, and two mechanisms double the test surface.
- **First build scope:** the own MoE builder, one node, slots in use. libllama, tensor-parallel shards and cluster plans keep one band (today's plan); no cross-stage trigger. The KV format stays per plan; pricing a band against a lower-bit format becomes a plan-level comparison later, and ADR 0086 is not superseded here (`--kv auto` quality is unmeasured).
- **Grow first, shrink as a second PR.** Shrink runs only with nothing in prefill or decode, after a dwell, and idle sequences go through the existing prefix-save path first; an unsaved prefix is never dropped. Waiting in the queue during a switch is accepted.
- **Headroom:** the validator charges the exact peak of the ordered procedure (all slot shrinks, then KV growth layer by layer), and the fake-allocator property test asserts that order.
- **Per-layer contexts first, as their own PR with no behavior change:** logits bitwise equal, footprint equal to the validator, load time reported; it changes the judged load path, so it stays unmerged until the re-measure session ends.
- **This ADR stays Proposed until three checks pass:** (1) a standalone ggml-sys CUDA test of the alloc, copy and free sequence at 235B sizes on a nearly full card, 50 switches up and down with no allocation failure and free VRAM back at its start value, run on the re-measure box while the 142 GB download leaves the GPU idle; (2) the switch transient in replay (slots drop a band mid-decode, evictions by policy; evicted experts come back as disk reads because the hot set is exclusive of the RAM tier), on the replay lane after the validator fix; (3) the depth distribution from a high-water-rows metric shipped on its own first (the prize compared 4K of use against 32K and 128K reservations, while the Claude Code replay averages about 17.6K tokens, so the real gain at a 32K reservation is smaller than the prize table).
