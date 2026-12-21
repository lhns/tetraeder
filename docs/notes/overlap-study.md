# Overlap study: CPU and GPU expert work in one beyond-RAM decode step

Node `memory-overlap-study`, 2026-12-21. Read-only.

Tags:
- [code]: read in code.
- [doc]: from docs, papers or the committed result JSON (`decode_profile_per_token`, `decode_overlap`, `host.decode`).
- [inferred]: my own reasoning.

## (a) Where one decode step's time goes today

The runs are `exit-main-overlap*` on the Qwen3-235B Q4_K_M at 10 VRAM slots, about 77 RAM slots, prefetch depth 2. Per token [doc]:

| part | 20261112c | 20261114 | content |
|---|---|---|---|
| total | 201.9 ms | 197.8 ms | |
| seg_compute_cpu | 108.2 ms (78.3 segs) | 106.3 ms (75.2) | segments carrying a CPU group: CPU split, then GPU set_rows, VRAM group, attention L+1, router, syncs |
| seg_compute_gpu | 7.4 ms (16.7 segs) | 6.1 ms (19.8) | GPU-only segments, 0.31 to 0.44 ms each |
| cpu_ready + cpu_landed | 30.3 ms | 29.7 ms | ADR 0054 CPU group graphs |
| read_wait | 28.0 ms | 42.6 ms | main thread blocked on landings |
| rest of streamer | 7.2 ms | 3.2 ms | plan, staging, prefetch issue |
| copy | 1.5 ms | 1.1 ms | |
| alloc + build + readback | 19.0 ms | 8.6 ms | dispatch (ADR 0064) |

- **The overlap path covers a minority of CPU layers.** ADR 0054 takes it only for steps with experts still in flight: 15.7 and 18.8 per token out of about 77 CPU layers [doc]. The other layers compute their RAM group in the CPU split at the head of segment L+1 (`qwen3moe.rs:2048-2097`) [code].
- **GPU-only segments are the overlap steps.** `segs_gpu` is pending steps + 1 (16.7 against 15.66, 19.8 against 18.77, `vramfill` 9.7 against 8.19) [doc]. In those steps the CPU experts ran outside the segment, so `seg_compute_gpu / segs_gpu` is a blocking timing of one layer's GPU part: merge, VRAM group, weighting, attention, router and syncs [inferred].
- **CPU experts are about half the step.** They take about 30 ms in group graphs, plus the CPU split of 108 ms of CPU segments. With the GPU part priced at the GPU-only segment cost, that split is about 75 ms, so about 100 ms in all [inferred].
- **Read waits:** 5 to 18% of the step on the passing boxes (ADR 0045 point 4) [doc], 21 to 28% in `20261114` [doc].
- **Not measured:**
  - GPU expert time apart from attention. `StepProfile` has no such field (`qwen3moe.rs:72-110`) [code].
  - The ADR 0050 probe `TETRAEDER_EXIT_TIME_GPU_GROUP` [code: no match in `crates/` or `scripts/`].
  - The CPU split of a CPU segment apart from that segment's GPU part.

  The `bench-moe-cache-fit-pair` note plans a "GPU expert compute" share from `tetraeder.moe.layer.duration`. That histogram has no GPU part key today (ADR 0054 metrics) [code, doc], so that share needs new code.
- **Serial order today:** segment L (sync) → readback → plan, prefetch → CPU group → VRAM group → attention L+1. The VRAM group's `set_rows` waits for the CPU group's through `acc` (ADR 0050 (a)) [doc, code].

## (b) What the external designs overlap that we do not

- **Colibri v2.3 (#3168, merged 2026-11-29, `63e801db`)** [code].
  - Decode (`deepseek_v41.c` `moe_vk_block`): `XT(issue)` launches the device batch asynchronously, the host thread computes the CPU experts and the shared expert, and `XT(join)` waits on the device.
  - Misses are read by a fetch thread during the join and computed after it (`V41_FETCH_AHEAD`). This is a coarser form of our arrival order.
  - The Vulkan frame waits on an event the host sets when its experts are done (`COLI_VK_HYBRID_EVENTS`) [doc].
  - `COLI_TIER_PF_ASYNC` runs a prompt layer's prefetch on its own thread beside attention, with a wait before the routed experts (`xtier_pf.h`).
  - Their gains are measured against the device reading the host pool over PCIe, so they do not size our lever [inferred].
- **ik_llama.cpp #3060 (merged 2026-12-05)** [code].
  - Order per layer: GPU lookup split → marked GPU cached-expert split → CPU split.
  - After the lookup split, the scheduler copies the CPU split's inputs asynchronously and records an event. The CPU split waits only on that event, so it runs while the GPU computes the cached experts.
  - Reported: GPU experts about 4 ms and CPU experts 5 to 7 ms per token, decode +2.5 to +8.4%. Caches were 28 to 46 GB, so GPU work is comparable to CPU work there [doc].
  - #2883 is the CPU share of misses and #3008 a sweep tuner; neither is about overlap.
- **The same mechanism is at our pin.** `ggml_backend_sched_prefetch_inputs` (from llama.cpp #30966) is in the vendored ggml (`ggml-backend.cpp:2155`, called at `:2244`). `vendor/llama.cpp` HEAD `fc504f91` matches `vendor/PIN` [code].
  - When a split runs, it copies the next split's inputs that come from compute buffers of earlier splits, with an event of its own.
  - ADR 0064's "backport `prefetch_inputs`" was written at b12274 and is out of date.
- **SolidAttention (FAST 2026)** [doc, paper section 6]: a microtask DAG, I/O started by latest start time, merged sync points, one core for I/O. This is the scheduling we already have: ADR 0054's earliest-deadline queue and ADR 0064's sync cuts.
- **Janus** (via mflashkv-study.md) [doc]: prediction plus corrective reads, which is ADR 0038 plus urgent misses.

**Net.** The one overlap we lack is the VRAM expert group running beside the CPU expert group within a layer.
- Reads under compute are covered by ADR 0054, and prefetch beside the decode step by the IoService.
- Colibri's prompt-side prefetch thread maps to our synchronous prefill misses (`memory-prefill-misses`).
- A GPU shared expert beside the CPU's routed experts matters for the GLM, DeepSeek and qwen35moe builders, not for Qwen3-235B [inferred].

## (c) Does ADR 0050 stage 2 capture it?

**Mostly not.**
- It sits on ADR 0054's overlap path, so it reaches only 20 to 25% of CPU layers [doc, code].
- It adds a GPU graph per covered step. Today a graph costs about 0.1 ms alloc and 0.025 ms build (12.8 and 3.2 ms over 133 graphs) [doc].

**A different design could cover every CPU layer** [inferred, unverified]:
- **Order:** each layer's splits run as attention and router (GPU) → VRAM group (GPU) → CPU group (CPU) → merge (GPU). The pinned `prefetch_inputs` would then copy `xn` while the VRAM group runs, which is llama.cpp's cache structure.
- **Why today's segments cannot do it:**
  - `xn` is a state tensor from the previous graph, not a compute-buffer result of an earlier split, so it is not prefetched.
  - A CPU split without inputs synchronizes the previous backend (`ggml-backend.cpp`, `n_inputs == 0`) [code].
  - So segments would need a ggml patch (rule 8).
- **Under ADR 0064 step 2** (one graph per token), `xn` is an in-graph result. But step 2 deliberately keeps CPU experts in the host callback, which blocks the graph.
- **Putting them in the kept graph instead is open on three counts:**
  - The topology must stay fixed while experts are absent.
  - Row counts per expert must stay the same, or the K-quant kernel changes (ADR 0054 Exactness).
  - Nothing yet forces the VRAM group into a split of its own.
- **Across layers:** nothing can overlap without breaking parity, because L+1's routing needs L's output [doc].

## (d) Gain bounds from our numbers

Hiding the VRAM group fully saves at most its own time T_gpu, because the CPU side of each layer is much longer [inferred].
- **Per GPU pair:** the blocking per-layer GPU time barely moves with the VRAM share [doc]:
  - 0.31 ms at share 0.2 and 0.33 ms at 0.4 (`20261114`, `vramfill`);
  - 0.31 against 0.33 to 0.35 (`20261114b`);
  - 0.44 against 0.43 (`20261112c`, `adapt`);
  - 0.36 ms with 8 GPU pairs a layer (`stream-predict-20261124` R arms).

  That is about 0.01 to 0.02 ms per GPU pair [inferred]. It agrees with a bytes estimate: 1.6 pairs × 11.4 MB × 94 layers is about 1.7 GB per token, about 2.5 ms on a 3090. The GPU-busy delta (22 → 36 ms) is too coarse to use [inferred].
- **T_gpu per token:**
  - about 2 to 4 ms at share 0.2 to 0.4, 1 to 3% of a 130 to 200 ms step;
  - at most about 6 to 8 ms at share 0.5 to 0.7, which is what the 26-slot regime reaches (`freq` 0.51 in `tail-warm-replay-20261221`).

  The pipeline restart per layer may add up to 1 to 2 ms the slope does not see [inferred].
- **Stage 2 as designed:** at most 25% of that, below 1 ms, before about 2 ms of extra graphs. **Net zero or negative.**
- **For scale:** read_wait is 28 to 43 ms and dispatch 8 to 19 ms. On the 24 GB beyond-RAM regime, GPU/CPU overlap is the smallest lever. It reaches the ik regime (+3 to 8%) only where VRAM holds most routed pairs, which is not the larger-than-RAM case.

## (e) What to measure on the re-measure box

1. **T_gpu per token** at the slot count the box runs. Add a probe arm, not a timed arm, that runs each layer's VRAM group as a standalone synchronous graph and sums it. This is the ADR 0050 probe, still to write; it can be tested on CPU. Record `vram_pair_share` with it.
2. **The per-layer GPU time of the overlap steps** (`seg_compute_gpu / segs_gpu`) at two VRAM shares. That gives the per-pair slope without new code, a cross-check on item 1.
3. **The CPU split of CPU segments.** Derive it as seg_compute_cpu − segs_cpu × (seg_compute_gpu / segs_gpu), with the formula recorded.
4. **The usual parts,** kept: `read_wait`, `cpu_ready`, `cpu_landed`, pending steps per token, `gpu_busy_pct`.

## (f) Verdict

**Do not build ADR 0050 stage 2 as designed.** It covers 20 to 25% of CPU layers, adds a graph per step, and its bound is about zero. Record it as superseded in an ADR 0050 addendum.

**Do not build a different design now either.**
- On our numbers the whole intra-layer overlap is worth about 2 to 8 ms per token (1 to 3%). That is likely under ADR 0050's own 5 ms gate.
- The candidate design (split order with the pinned `prefetch_inputs` inside ADR 0064 step 2, or a ggml patch for segments) is unverified on three counts: fixed topology, row counts per expert, the split boundary.

**What would reopen it,** set before the box:
- **Gate:** the probe's T_gpu is at least 5 ms **and** at least 3% of the decode step, at the VRAM share the planner picks for that card. That can happen on a larger card, or if the planner moves most pairs to the GPU.
- **Then:**
  - first an ADR that settles the three open counts;
  - a split-count test showing the prefetch event path is taken;
  - logits bitwise equal on CPU and GPU as a precondition;
  - acceptance: a paired decode gain of at least 0.5 × T_gpu, outside the noise band.
- **Below the gate:** close the lever. The levers that move this regime stay read waits (bytes, the first decode window) and dispatch (ADR 0064).

**Corrections to record (recommendations only):**
- ADR 0095's 2026-12-21 addendum and the `bench-moe-cache-fit-pair` note: the step parts do not include GPU expert time; that needs new code (item 1).
- ADR 0064: `prefetch_inputs` is already at the pin.

Sources: [Colibri v2.3.0](https://github.com/JustVugg/colibri/releases/tag/v2.3.0), [Colibri #3168](https://github.com/JustVugg/colibri/pull/3168), [ik_llama.cpp #3060](https://github.com/ikawrakow/ik_llama.cpp/pull/3060), [#2883](https://github.com/ikawrakow/ik_llama.cpp/pull/2883), [#3008](https://github.com/ikawrakow/ik_llama.cpp/pull/3008), [SolidAttention, FAST '26](https://www.usenix.org/conference/fast26/presentation/zheng), docs/notes/mflashkv-study.md (Janus).
