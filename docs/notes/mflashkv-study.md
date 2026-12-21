# MFlashKV study (2026-12-21)

Sources: shallow clone of MiniMax-AI/MFlashKV at `839b452` (2026-12-16), its README, DESIGN.md, API_IOLINK.md, code, and the paper `docs/MFlashKV-MiniMax.pdf` ("MFlashKV: LLM Model and Storage Infrastructure Co-Design for High-Performance Sparse Attention Serving", MiniMax). Tags: **[code]** read in the repo, **[paper]** stated in the PDF, **[inferred]** my reading. Latencies below are microseconds (us); the PDF text extraction drops the micro sign.

## Correction to the premise

MFlashKV has no latency model, no calibration and no adaptive lookahead. The "just in time" part is a **model change**: MiniMax retrained the sparse-attention indexer of layer L to read layer L-2's pre-MoE hidden state, so the exact KV read set of layer L is known 1.5 layers before attention needs it [paper 4.2, 5.1, 5.2]. The schedule is then fixed in the CUDA graph: `issue` right after selection, `finish` right before layer L's attention. A late read simply blocks in `finish`. The repo ships only the transport and the PureLRU cache; it has no indexer, planner or scheduling code (grep for lookahead/prefetch/layer finds nothing) [code].

## 1. Mechanism

- **Kernel module** `target/mflashkv_target.ko` binds the controller itself (`pci_enable_device_mem`, `pci_request_region`, `pci_iomap` of BAR0, `target/mflashkv_target.c:292-296`) after the native `nvme` driver is unbound. It runs its own admin queue (`admin_submit`, :230-251), creates I/O SQ/CQ pairs (:258-270) with one 4 KiB staging slot per SQ entry, and can set WRR arbitration and per-queue priority (:89-122) [code].
- **Local path (CUDA, since 2026-12-10):** the module `mmap`s three regions per QID: SQ/CQ and staging slots (pinned DRAM, or GPU HBM with `hbm=1`), and the BAR0 doorbell page uncached via `vm_iomap_memory` (`target/transport_local.h:54-81`). User space maps them and registers them with `cudaHostRegister`, the doorbell with `cudaHostRegisterIoMemory` (`src/cuda/local_host.cc:80-94`). The GPU writes 64-byte NVMe commands into the SQ and rings the doorbell with `fence.acq_rel.sys; st.global.mmio.relaxed.sys` (`src/cuda/local.cuh:43-69`), a PCIe peer write from GPU to SSD BAR. Completion: one warp polls the CQ phase bit with `ld.acquire.sys`; 16 warps copy staging slots to the caller's pages via `cp.async` (Ampere/Ada) or TMA bulk copies (Hopper+) (`local.cuh:91-133, 212-275`). On pre-Hopper with HBM staging, an extra 1-LBA read orders the SSD's earlier DMA writes (`local.cuh:172-210`) [code].
- **RoCE path (what the paper measures):** the GPU posts one-sided RDMA writes of SQEs and the doorbell to a remote target via DOCA GPUNetIO; no CPU on either side per I/O [paper 7.1; code `src/cuda/rdma.cuh`].
- **API:** `submit_batches` issues up to `depth-1` requests per link (`include/mflashkv/nvme.hpp:60-63`, `src/cuda/batch_kernels.cu:30-44`) and returns; `finish_batches` completes that wave and issues/completes the rest (`batch_kernels.cu:46-78`). One warp owns each queue pair. Counts live in device memory so a captured graph replays with any miss count [code].

## 2. Timing

- **When reads start:** as soon as layer L's selection and cache plan finish, on a side stream beside layer L-2's MoE block (filling its all-to-all gaps) [paper 5.2, Fig. 8].
- **Budget:** `T_sel <= T_MoE(L-2)` and `T_fetch <= T_layer(L-1)` (Eq. 2). This is a sufficient design bound, not a runtime controller [paper 4.2].
- **Lookahead distance:** fixed at 2 layers, chosen by training ablation of three tap points (L-1 pre-attention, L-2 pre-MoE, L-2 pre-attention). L-2 pre-MoE was picked as the best slack versus representation drift [paper 5.2, Table 4]. Untrained, the same tap costs RULER multi-key accuracy (81.8 to 70.2); continued training recovers it [paper 1, 8.4].
- **Because selection is exact,** there are no corrective reads (unlike Janus, which predicts and then fixes misses on the critical path) [paper 1, 8.3].
- **To keep `T_fetch` inside one layer** they shrink the miss count rather than predict better: a global exact-LRU HBM pool, a prefill-tail warm-up and 4 KiB striping across SSDs [paper 6, 7.1].
- **Miss or late read:** `finish` busy-waits on the CQ. The only clock is a per-wave deadline from `%globaltimer`, default 5 s (`include/mflashkv/cuda.hpp:21`, `batch_kernels.cu:21`, `local.cuh:226`). After it the link faults (`TransportError`). Correctness never depends on timing [code; paper 4.2].
- **Deferred finish:** with the reads in flight no GPU threads poll. Deferring `finish` saves 2.8 to 5.6% of a layer's forward time versus finishing immediately [paper 8.5, Fig. 16c].
- **Ablation:** without lookahead a decode step takes 1.30x (64K cache) to 1.59x (8K cache) as long; overlapping only the selection gives 1.23x to 1.52x [paper 8.3].

## 3. Data moved

- KV cache only; no weights or experts.
- Shared-KV MQA in FP8: one 256-dim vector per token, 16 tokens per block = exactly 4096 B, so one missing block is one aligned 4 KiB read and one HBM slot [paper 5.4]. The API hard-codes 4 KiB per request [code, API_IOLINK.md].
- Blocks are striped in 4 KiB units across SSDs, addressed as raw LBAs from namespace start, with no filesystem.
- The index keys (FP4, 4:1 Softmax Pool, 18 B per token and layer) stay resident in HBM.
- Writes reuse the read protocol on separate low-priority queues with bounded outstanding writes and FUA [paper 7.2].

## 4. Results and limits

**Self-reported** [paper 8]:
- Setup: MiniMax-M4 (3T-class, 68 layers) on 32 NVMe SSDs across 4 nodes over RoCEv2. The GPU model is not stated in what I read.
- Against Janus: 1.5 to 1.8x the throughput at 48 to 52% lower median TPOT.
- 95.1 to 97.5% of all-HBM throughput at equal batch.
- Read stall 0.2 to 0.8% of decode time.
- 4 KiB read latency: local QD1 32.3 us, remote 65.6 us, remote batch of 64 in 137 us.
- 8 SSDs give 6.1x the throughput of one SSD.

All measured numbers come from the RoCE cluster. The local direct-doorbell path has no published number [paper; inferred].

**Limits:**
- The drive is exclusive: the controller is taken from Linux, so no filesystem.
- Root and `insmod` are needed, plus `CAP_SYS_RAWIO`.
- The 4 KiB page size is required.
- The local path is Linux x86-64 and CUDA SM80+. Hopper+ is needed for native DMA write ordering into HBM; Ampere/Ada pay an extra read per wave.
- PureLRU needs Hopper.
- HIP and MUSA run over RoCE only.
- The lookahead needs a retrained model with block-sparse attention.

## 5. Relevance to Tetraeder

**What we already have.**
- ADR 0038 pre-gating predicts layer L+1 (and L+2 at `prefetch_depth` 2; default 1, `crates/model/src/qwen3moe.rs:358`) from layer L's residual, untrained. This is the Janus pattern: prediction plus synchronous reads for the misses.
- ADR 0054's `IoService` already orders reads by deadline `(step, layer)` with urgent misses first (`crates/memory/src/io/service.rs:126`).
- Experts are computed in arrival order, so a late expert stalls only itself.

On the timing axis we are where Janus is. MFlashKV's step beyond that (exact early selection) needs retraining the router, which we cannot do for stock GGUFs [inferred].

**GPU-initiated I/O: not useful for us.**
- Its win is CPU-free 4 KiB random IOPS and a graph that needs no host sync per layer. Our expert reads are 1 MiB chunks of multi-MB experts (bandwidth-bound, few IOPS).
- The host is in the loop at every layer anyway: the ids are read back and CPU experts are computed.
- The prefix disk tier (ADR 0087, `crates/scheduler/src/prefix_disk.rs`) reads whole GB-size snapshots sequentially. The brief's ADR 0074 is the pinned RAM save path, not the disk tier.
- Vast containers allow no kernel module, no driver unbind and no raw NVMe. Windows has no equivalent.
- No ggml patch and no ADR are warranted [inferred].

**Ideas that transfer to CPU-side direct reads, ranked:**

1. **Prefill-tail warm-up [paper 6.3].**
   - How it works: before decode, seed the cache with the union of blocks selected by the last `min(new_tokens, 512)` prompt tokens, ordered by the last token that selected each block, capped at the quota. Their step-1 hit rate rises from near 0 to 74% (64-token tail) and 84% (512); the per-turn hit rate goes from 81.6 to 90.5%.
   - Why it fits us: ADR 0050's addendum says our excess disk bytes sit in the first decode window after prefill, and names "tier contents at the switch" as the next cheap lever (`docs/adr/0050-...md:115-116`). This is that lever with a concrete recipe: seed the RAM tier (and maybe the VRAM hot set) from the experts routed by the last N prompt tokens, most recently routed first.
   - Contrast: our `VramPolicy::Prefill` uses counts from the whole prefill, and LRU at the end of prefill is nearly arbitrary, because a 2048-token ubatch touches almost every expert.
   - Cheap first measurement (offline, no box): add a `tail:<N>` seeding policy to the replay (`crates/memory/src/replay/sim.rs`) and run it on `runs/traces/routing-235b-20261114-041805.trace`. The trace stores routed ids token-major per layer step (`crates/memory/src/replay/trace.rs:1-8`), so the tail can be sliced. Compare disk bytes in the first 16-token windows against `lru`, `freq` and `prefill` at 26 VRAM slots.
2. **Window accounting to pick the prefetch depth [paper Eq. 2].** Per layer step, log `T_fetch` (the miss read span) against the compute time between prediction and use, for depth 1 and depth 2. Our `tetraeder.moe.read.hidden` already holds most of this. This tells whether depth 2 (twice the window) or fewer bytes is the lever. It is a profiling run, Linux or Windows, no new I/O path.
3. **Low-priority, bounded writes [paper 7.2; module WRR at `mflashkv_target.c:89-122`].** With `--cache-disk` on the same NVMe as a larger-than-RAM model, spill writes (plain file I/O on their own thread) can compete with expert reads. The CPU-side analog is to rate-limit spills, or route them through `IoService` at the lowest deadline class. Check first whether any box run has both on.
4. **Global pool [paper 6.1]:** their gain is modest (worst layer 85.2 to 89.3%), consistent with our B0 "not built". Nothing new here.

**KV spill and sparse attention.** A dense prefix restore knows its read set before execution, so MFlashKV's lookahead problem does not arise for it. MFlashKV's KV design matters to us only if we serve block-sparse-attention models (DeepSeek V3.2 DSA, GLM-5, MiniMax M3) with KV on disk. Then the lesson is: page-aligned 4 KiB blocks, index in fast memory, reads issued per layer from an earlier-layer prediction [inferred].

## 6. Related work worth a look (just-in-time NVMe streaming)

From the paper's text and references unless marked:
- **SolidAttention** (Zheng et al., FAST 2026): SSD-backed sparse attention on memory-constrained PCs, reusing the previous step's selections. Our hardware class; read first.
- **Janus** (He et al., arXiv 2609.36938, 2026): early indexer prediction plus corrective reads over local SSD. The closest analog to our ADR 0038.
- **Tutti** (Qiu et al., arXiv 2605.03375, 2026): SSD-backed KV for long context, GPU-native object batching.
- **DualDecoder** (Liang et al., 2026): predictive prefetch for long-context decode.
- **Multi-layer indexer** (Dilbaz et al., 2026): lags the DSA indexer by one layer to overlap selection.
- **BaM** (ASPLOS 2023): the original GPU-driven NVMe queues in GPU memory; MFlashKV's local path follows the same pattern.
- **GoFS** (SOSP 2025), **AGILE** (SC 2025), **CoPilotIO** (OSDI 2026): GPU-initiated or asynchronous GPU-SSD I/O, local only.
- **ESS** (arXiv 2512.10576): latent-cache offload for DeepSeek-V3.2.
- GPUDirect Storage / cuFile (cited): CPU-initiated, DMA straight into GPU memory; needs supported filesystems, so on Vast it would run in compatibility mode [from memory].
- Not cited by the paper, from memory and unverified:
  - **Pre-gated MoE** (ISCA 2024): trains a router one layer early, the MoE counterpart of MFlashKV's trained lookahead.
  - **FlashNeuron** (FAST 2021): SSD offload for training.
  - **NVIDIA SCADA**: GPU-initiated storage access. Status unknown.
