# Local inference landscape (2026-12-21)

A survey of other engines, written outside this repo and brought in on 2026-12-21. Tags and last-commit dates were read from each repo on that day. Every speed figure here is self-reported (club-3090's BENCHMARKS.md, the projects' READMEs) and none was run by us; our own paired numbers are in [docs/features.md](../features.md) only. The claims about this repo were checked against it on 2026-12-21 and corrected (status table, Case S spend, node ids, the "Tetraeder" column). What changed in the engines we pin or benchmark since our last reads is in [external-reads.md](external-reads.md), section 2026-12-21; the "proposed direction" section is a proposal under discussion, not a decision.

## Summary

- **Fastest on a given popular MoE model, one request at a time:** engines built for a handful of models. The Strata family (Niko1221/Strata, Project Maya, PolyStrata, Basalt, Speedy) and QEngine run 1.5 to 3x the tok/s of llama.cpp on shared hardware. That gap mixes three things that the published rows do not separate: drafting (MTP, DFlash2), their own low-bit packs, and per-model kernels. Drafting is general and portable; the kernels are not. With four requests at once the lead can vanish (Strata 0.84x of llama-server in Tetraeder's run).
- **Broadest:** llama.cpp, with ik_llama.cpp for CPU-heavy boxes and KTransformers for big-RAM servers. vLLM and SGLang lead batched serving on Linux, and stock vLLM matches Strata on Qwen3.8-Flash-Next when the model fits in VRAM.
- **Tetraeder's niche:** a measured-cost planner meant to choose tensor, pipeline, expert and data parallelism together over VRAM, RAM, NVMe and several machines. Others have pieces of this (Maya's per-expert CPU/PCIe pricing and `--layer-split auto`, ro99/strata's admission plans, llama.cpp's `--fit`, Mantiq's per-machine calibration, GPUStack and prima.cpp for heterogeneous clusters), but none plans across all modes and tiers from measured costs.
- **Recommendation:** keep Tetraeder, aimed at placement on mixed hardware and models larger than RAM, where it already wins, rather than at batch-1 speed on popular models. Port drafting, use llama.cpp and ik_llama.cpp as selectable backends, and set a written bar per phase.

## Benchmarks

No neutral leaderboard covers all engines. The closest is **club-3090** (noonghunna/club-3090, BENCHMARKS.md): two fixed prompts, pinned sampling, 3 warm-up plus 5 measured runs, rig stated per row. Each engine runs its own quant, drafter and KV format, and power caps differ, so rows compare whole configurations, not engines.

Decode tok/s (narrative / code prompt), 2x RTX 3090, one request at a time:

| Model | Engine (quant) | Drafter | KV | Power cap | Decode tok/s | Date |
|---|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | llama.cpp club-3090 MoE-cache fork (UD-Q4_K_XL) | none stated | fp16 | stock | 39.3 / 38.6 | 2026-08-29 (row flagged as no longer the shipping config) |
| | ExLlamaV3, experts on CPU (EXL3 3.05 bpw) | MTP | Q4 | 370 / 420 W | 59.3 / 78.8 | 2026-10-02 |
| | Strata 0.2.11 (UD-IQ4_XS) | DFlash2 | int8 | 230 W | 108.7 / 155.2 | 2026-11-07 |
| | Strata 0.2.11 (UD-IQ3_XXS) | DFlash2 | int8 | 230 W | 122.9 / 181.2 | 2026-11-07 |
| | QEngine 1.3 (own INT4 layout) | MTP | fp8 | 230 W | 164.0 / 170.6 | 2026-10-28 |
| GLM-5.3-Flash (320.76B MoE) | llama.cpp club-3090 MoE-cache fork (UD-IQ3_XXS, thinking on) | DFlash2 | fp16 | stock | 18.1 / 18.5 | 2026-08-31 |
| | Project Maya v1.1.11 (Maya-S) | MTP | fp16 | 370 / 420 W | 48.8 / 51.0 | 2026-10-15 |

For reference, stock vLLM v0.32 runs Qwen3.8-Flash-Next at 122.9 / 170.9 on two 64 GB CMP 170HX cards (model fits, MTP), the same range as Strata.

**Tetraeder's paired results** (docs/features.md, to 2026-12-01; the llama.cpp rows are against pin b12426, whose MoE cache has changed a lot since, see external-reads 2026-12-21):

| Comparison | Result | Date, hardware |
|---|---|---|
| Own MoE builder vs llama.cpp expert cache, Qwen3-235B-A22B larger than RAM | 1.44 and 1.37 mean over mean (range 1.21 to 1.69) | 2026-11-13, RTX 4090 hosts |
| Same vs llama.cpp expert cache on one EPYC 7642 host, 24 threads on a 23 quota | 0.64 to 0.75 | 2026-11-12 |
| Own builder vs KTransformers, default expert slots | level (0.85 to 1.15) | 2026-11-14, RTX 4090 48 GB |
| Same, free VRAM used as expert slots | 1.28 to 1.65 | 2026-11-14 |
| Same on a 0.5 to 0.7 GB/s disk | 0.56 to 0.62 | 2026-11-11, A10 |
| Libllama path vs llama-server (same ggml, parity expected) | 1.01 at 1 request, 1.00 at 4 | 2026-11-23, A40 |
| Strata 0.2.20 (with MTP) vs llama-server (without MTP), Qwen3.6-35B-A3B | 1.50 at 1 request, 0.84 at 4 | 2026-11-23, A40 |

Other benchmark tools: **TokenRace** (ernext/tokenrace, same streaming request against up to 15 OpenAI-compatible servers on your hardware), **LocalScore** (Mozilla; rates hardware, single GPU, llamafile), **local-bench.ai** (quality leaderboard with reviewed manifests), **llm-inference-benchmark** (omarnasirii; A/B harness for vLLM, SGLang, llama.cpp, ExLlama, MLX).

## The two Stratas

| | Niko1221/Strata | ro99/strata |
|---|---|---|
| What it is | Consumer product: installer, desktop app, OpenAI and Anthropic APIs | Research engine: CLI and OpenAI-compatible server |
| Models | One hand-tuned engine per model family (Qwen3.8-Flash-Next, Qwen3.6/Qwen4-35B-A3B, Hy4-Flash, Inkling 2 Mini, Ling, NemoChonk); refuses others | Gemma 4, DeepSeek-V4-Flash, Laguna, Inkling Small, GLM-5.2, GLM-5.3-Flash, Kimi-K3 |
| Hardware | NVIDIA from 4 to 8 GiB cards up, AMD, SYCL, Apple Silicon | NVIDIA + RAM + read-only NVMe |
| Weights | Own packs and GGUF down to about 2 bits | Original safetensors as published, no conversion; never below 4 bits, enforced in code |
| Speed tricks | Learning expert cache, MTP and DFlash2 drafting, fused per-model kernels, low-bit KV | Software FP4 on Ampere (MXFP4 straight into MMA registers, ~88% of a 3090's read ceiling); no lossy shortcuts |
| Placement | Fit helper and per-model profiles | Admission plan printable with `--admission-only --json`, cached plans |
| Honesty stance | Fast numbers on its own packs | Reports models larger than RAM as I/O-bound (GLM-5.3-Flash 3.88 tok/s, Kimi-K3 38.6 s/step) |
| Activity | Very active: v0.2.36.1, commit 2026-12-21 | Quieter: no releases, last commit 2026-09-08 |
| Forks | Project Maya, PolyStrata, Basalt, Speedy; RustingStrata (relation unclear) | none known |
| In Tetraeder | Reference engine in `bench-strata-q36` (0.2.20), ideas only (docs/notes/strata-parity.md) | not referenced |

## Ratings: who is ahead

1. **Big MoE on consumer GPUs, one request at a time:** Niko1221 Strata family (Strata, Project Maya, Speedy). Clear lead on the models they support; narrow model coverage; the lead shrinks or flips under concurrency.
2. **Multi-3090 tensor parallel:** QEngine.
3. **Broad and general:** llama.cpp; ik_llama.cpp for CPU and hybrid; KTransformers for big-RAM servers with one GPU.
4. **Batched and agentic serving, model fits in VRAM:** SGLang, vLLM (Linux; WSL on Windows).
5. **Fits in VRAM, best quality per GB:** ExLlamaV3 with TabbyAPI.
6. **Placement on heterogeneous clusters:** GPUStack (scheduler over existing engines), prima.cpp (research), llama.cpp RPC (manual).
7. **Ideas to watch:** Mantiq (general GGUF tiering with per-machine calibration), Colibri (disk streaming beyond RAM), ro99/strata (exactness rules), MFlashKV (GPU-initiated NVMe I/O).

Most new engines are young, single-author and benchmarked by their authors. Re-measure before trusting any tok/s claim.

## KV cache and memory work

- **MFlashKV** (MiniMax): GPU kernels read and write NVMe in 4 KiB blocks. The local NVMe path (since 2026-12-10) is CUDA only, Ampere or newer, and takes exclusive control of the drive. HIP and MUSA run over RoCEv2 only, and the PureLRU GPU cache needs Hopper or newer. On 3090s only the local read/write path applies.
- **TurboQuant** (3 to 4 bit KV): upstream in vLLM since April 2026; llama.cpp mainline has only the Hadamard rotation, the full codec lives in forks (turboquant_plus and others).
- **LMCache, Mooncake, kvpress, SparseEngine, SGLang HiCache:** offload, reuse and compression layers, mostly for serving.

## Tetraeder: proposed direction

Decided in [ADR 0095](../adr/0095-direction-after-landscape-20261221.md), which supersedes this section where they differ.


**Where it stands (main 1a5a863f, 2026-12-01; tree `docs/roadmap/nodes.yaml`):**

| Status | Parts |
|---|---|
| Built and measured | Memory tiers with expert streaming (wins over llama.cpp's expert cache at pin b12426 when the model is larger than RAM), tensor parallel and layer split on up to 4 GPUs (level with llama.cpp), single-box planner (one pairing: its pick took 3.14 s against 4.52 s for llama.cpp's own `--fit` and 4.67 s for hand tuning, Qwen3-30B-A3B, one RTX 3090, 2026-11-03), own KV cache, continuous batching, OpenAI and Anthropic APIs |
| Built, little or no measurement | Drain-and-restart replanning on drift or SLO alert, automatic KV format, conversation spill to NVMe; multi-node (transport, mTLS, discovery, join and leave, pipeline over nodes, remote KV, replicas, failover: tree nodes done, the judged Case S verdict missing) |
| Planned | Expert-parallel split (`planner-ep-split`), MTP drafting (`serving-mtp-libllama`; `serving-mtp-drafts` for the own builder is parked), live replanning (Phase 7), own `qwen35moe` builder |

**Where others stay ahead:** batch-1 speed on popular models, through drafting, their own low-bit packs and per-model kernels. Of those, drafting is portable: MTP is already a planned node (`serving-mtp-libllama`), llama.cpp mainline has MTP and DFlash2 for Qwen4 since early December, and drafting is likely the largest single share of the gap.

**Where Tetraeder already wins:** models larger than RAM on fast disks (1.37 to 1.44x llama.cpp's expert cache), and using free VRAM as expert slots (up to 1.65x KTransformers).

**Steering:**

1. **Lead with placement and larger-than-RAM.** That is where the measurements favor Tetraeder and where model-specific engines do not go.
2. **Port drafting next.** MTP (and later DFlash-style drafters) closes the share of the gap that is general, without per-model kernels.
3. **Backends: selectable, not placeable.** llama.cpp and ik_llama.cpp expose enough control to be placed by the planner. Strata, Maya and QEngine expose no placement inputs, so at most the planner can pick them for models they support and stay out of the way. The own builder remains necessary for larger-than-RAM.
4. **A written bar per phase.** On the models actually used and on your own mixed hardware: beat the best available configuration, or run a setup nothing else can (multi-node, larger than RAM, mixed GPUs). A phase that does not move the bar is a pivot signal.
5. **Multi-node:** the Case S sessions to 2026-12-01 (16 directories, about ten rented pairs) ended before the download because of Vast pair rental, host properties, link jitter and tooling (about 5 USD spent), not because the approach failed. The open question is whether rented pairs are the right test bed or a homelab pair would be cheaper to get a verdict.
6. **The competitive risk** is a good automatic planner landing in llama.cpp (`--fit`, and since 2026-12-17 `--moe-cache-fit`, which picks the MoE cache arguments from free VRAM, RAM and CPU count), GPUStack or Mantiq. The question for the current numbers: on mixed hardware, how much better are the planner's placements than a well-tuned manual llama.cpp or GPUStack setup?

## How to keep this current

| Method | What it answers |
|---|---|
| Mine Tetraeder's own references (docs/sources.md, docs/notes/*-parity.md and external-reads.md are the curated core) | Which engines you already care about |
| Activity probe: `git clone --depth 1 --filter=blob:none` plus `git ls-remote --tags` per repo | Alive or not, newest tag (used for this document) |
| GitHub release feeds (`/releases.atom`) or newreleases.io | What changed this week |
| club-3090 Announcements, then BENCHMARKS.md | Measured cross-engine numbers, new single-model engines |
| Awesome-LLM-Inference-Engine (sihyeong) | Catalog that catches new names (source of 29 of the engines below) |
| TokenRace, plus Tetraeder's own taxameter bench harness | Speed on your hardware, paired with evidence |
| r/LocalLLaMA, llama.cpp Discussions, Hacker News | New engines surface here first |
| arXiv systems papers (OSDI, SOSP, MLSys, ICLR) | Ideas months before they become engines |

## Engine list

77 projects. "Tetraeder" says how Tetraeder's repo uses the project (vendored, baseline, referenced, idea source); empty means not referenced. Last commit and tag as of 2026-12-21.

### Core engine (9)

| Project | Good for | Hardware | Latest tag | Last commit | Tetraeder | Repo |
|---|---|---|---|---|---|---|
| llama.cpp | The base everything builds on: GGUF, every backend, llama-server. --n-cpu-moe, --fit, an expert cache (--moe-cache-mib, in Tetraeder's pinned baseline) and RPC backend for multi-host | Anything: 1 GPU, multi-GPU, CPU+GPU MoE offload, Apple | v1.2.0 | 2026-12-20 | Vendored + baseline | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) |
| ExLlamaV3 + TabbyAPI | EXL3 (QTIP) quants, best quality per GB of VRAM, tensor and expert parallel; TabbyAPI is its OpenAI server | 1 to 4+ NVIDIA GPUs, model fits in VRAM | v1.7.5 | 2026-12-20 | Referenced | [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) |
| mistral.rs | Rust engine on candle: any HF model with zero config, ISQ, Rust and Python SDKs | 1 GPU, Apple, CPU | v0.9.5 | 2026-12-03 | Referenced | [EricLBuehler/mistral.rs](https://github.com/EricLBuehler/mistral.rs) |
| MLX-LM | Apple's own stack, best on Apple Silicon | Mac only | v0.32.2 | 2026-12-16 | Referenced | [ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) |
| MLC-LLM | Compiled models via TVM: WebGPU, phones, Vulkan | Edge, browser, odd GPUs | v0.26.dev0 | 2026-12-12 |  | [mlc-ai/mlc-llm](https://github.com/mlc-ai/mlc-llm) |
| llamafile | One-file executable of llama.cpp plus tinyBLAS CPU kernels | Portable, CPU | 0.10.7 | 2026-12-17 | Referenced | [Mozilla-Ocho/llamafile](https://github.com/Mozilla-Ocho/llamafile) |
| Reflex | GGUF Rust/CUDA engine optimized for cold start (launch to first token), AOT-compiled kernels | NVIDIA | v0.2.19-runpod-hub | 2026-12-14 |  | [lateos-ai/reflex](https://github.com/lateos-ai/reflex) |
| RAI | CPU-only Rust engine, 4-bit models on hand-written AVX2 kernels, one-step installers and chat UI | CPU only | v0.2.6 | 2026-11-17 |  | [Classevelabs/rai](https://github.com/Classevelabs/rai) |
| bitnet.cpp | Microsoft's engine for 1.58-bit BitNet models on CPU | CPU | none | 2026-07-27 |  | [microsoft/BitNet](https://github.com/microsoft/BitNet) |

### Core engine (fork) (4)

| Project | Good for | Hardware | Latest tag | Last commit | Tetraeder | Repo |
|---|---|---|---|---|---|---|
| ik_llama.cpp | Fastest llama.cpp fork for CPU and hybrid MoE: IQ_K quants, fused MoE kernels, Q8_KV KV cache, GLM-5 support | CPU-heavy boxes, CPU+CUDA big MoE (CPU and CUDA only) | rolling (no releases) | 2026-12-20 | Baseline + kernel source | [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) |
| Lucebox (DFlash fork) | llama.cpp fork with DFlash speculative decoding | NVIDIA | none | 2026-12-20 |  | [Luce-Org/lucebox-hub](https://github.com/Luce-Org/lucebox-hub) |
| PrismML llama.cpp | llama.cpp fork for ternary PQ2_0 quants that mainline cannot run | 1 GPU | v0.0.2-prism | 2026-12-14 |  | [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) |
| llmash | Ollama-compatible server on a llama.cpp fork: each speculative draft round as one CUDA graph, MTP head drafting from a 4-bit copy | NVIDIA | v.0.6.2-alpha | 2026-12-06 |  | [omgitsbase/llmash](https://github.com/omgitsbase/llmash) |

### Serving engine (8)

| Project | Good for | Hardware | Latest tag | Last commit | Tetraeder | Repo |
|---|---|---|---|---|---|---|
| vLLM | Throughput king: PagedAttention, continuous batching, prefix cache, spec decode; TurboQuant KV dtype merged Apr 2026 | Linux multi-GPU, model in VRAM; WSL on Windows | v0.36.0rc1 | 2026-12-21 | Referenced | [vllm-project/vllm](https://github.com/vllm-project/vllm) |
| SGLang | RadixAttention prefix cache, strong on agentic and big MoE, day-0 model support, HiCache KV tiers | Linux multi-GPU | v1.0.1 | 2026-12-20 | Referenced | [sgl-project/sglang](https://github.com/sgl-project/sglang) |
| TensorRT-LLM | Peak NVIDIA performance, heavy build and setup | NVIDIA data-center, Linux | v1.4.0rc7 | 2026-12-20 | Referenced | [NVIDIA/TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) |
| LMDeploy | TurboMind engine, strong quantized serving | NVIDIA, Linux | v0.18.0 | 2026-12-18 |  | [InternLM/lmdeploy](https://github.com/InternLM/lmdeploy) |
| HyperQwen | vLLM derivative (patch series) for Qwen3.8-27B on one 24 GB card | 1x 24 GB NVIDIA | none | 2026-12-14 |  | [syv-ai/HyperQwen](https://github.com/syv-ai/HyperQwen) |
| LightLLM | Python serving framework with token-level KV management | NVIDIA, Linux | v1.2.0 | 2026-12-20 |  | [ModelTC/lightllm](https://github.com/ModelTC/lightllm) |
| TGI | Hugging Face's server; quiet since March | NVIDIA, Linux | v3.3.7 | 2026-03-21 |  | [huggingface/text-generation-inference](https://github.com/huggingface/text-generation-inference) |
| MAX (Modular) | Modular's Mojo-based engine and serving stack | NVIDIA, AMD, CPU | mojo/v24.5.0 | 2026-12-18 |  | [modular/modular](https://github.com/modular/modular) |

### MoE offload (19)

| Project | Good for | Hardware | Latest tag | Last commit | Tetraeder | Repo |
|---|---|---|---|---|---|---|
| KTransformers | Attention and KV on GPU, experts on CPU (AMX/AVX-512); GLM-5.x, Kimi, DeepSeek; also MoE fine-tuning | 1 GPU + big-RAM server CPU | v0.7.2 | 2026-12-19 | Baseline + kernel source | [kvcache-ai/ktransformers](https://github.com/kvcache-ai/ktransformers) |
| Colibri | Pure C, experts streamed VRAM/RAM/NVMe, dual-SSD striping, GLM-5.2 744B on ~25 GB RAM, web dashboard | Consumer box + fast NVMe | v2.4.0 | 2026-12-06 | Baseline | [JustVugg/colibri](https://github.com/JustVugg/colibri) |
| Strata (Niko1221) | Per-model-family engines (Qwen3.8-Flash-Next, Qwen3.6/Qwen4-35B-A3B, Hy4-Flash, Inkling 2 Mini, Ling, NemoChonk), learning expert cache, low-bit packs, MTP/DFlash2 drafting; OpenAI and Anthropic APIs. The Strata benchmarked in `bench-strata-q36` | NVIDIA from 4 to 8 GiB cards up, AMD (HIP), SYCL, Apple Silicon | v0.2.36.1 | 2026-12-21 | Reference engine (bench) | [Niko1221/Strata](https://github.com/Niko1221/Strata) |
| Strata (ro99) | Different project, same name: one safetensors checkpoint split across VRAM/RAM/NVMe, never below 4 bits | NVIDIA + RAM + NVMe | none | 2026-09-08 |  | [ro99/strata](https://github.com/ro99/strata) |
| RustingStrata | Pure Rust GGUF engine, no ggml; claims beating tuned llama.cpp on a 3060 (author's claim, not verified; restrictive license) | 12 GB class NVIDIA, Vulkan | v1.8.7 | 2026-12-21 |  | [RustingStudio/RustingStrata](https://github.com/RustingStudio/RustingStrata) |
| Basalt | Strata fork with own kernels, 4 models in .basalt format | Blackwell only (RTX 50, DGX Spark) | v0.10.0 | 2026-12-20 | Referenced | [jesdga95/basalt](https://github.com/jesdga95/basalt) |
| InferSSD | llama.cpp/ggml fork focused on SSD streaming | Consumer box + NVMe | v0.1.5 | 2026-12-21 | Referenced (comparison note) | [wici-ai/inferssd](https://github.com/wici-ai/inferssd) |
| Magnitude | Own Rust compiler and runtime (Seismic), VRAM expert bank ranked by routing history and lookahead | NVIDIA | desktop 0.0.39 | 2026-12-20 | Referenced | [magnitudedev/magnitude](https://github.com/magnitudedev/magnitude) |
| Kinetic | Rust GGUF engine, Warm Start prompt-state reuse, MoE experts on GPU with rest mmapped | Single GPU (CPU, CUDA, Vulkan) | v0.1.1-rc.2 | 2026-12-15 | Referenced | [Veloresearch/kinetic](https://github.com/Veloresearch/kinetic) |
| QuixiInfer | One model (DeepSeek-V4.1-Flash) on one RTX 5090, own CUDA kernels via CubeCL | RTX 5090 + AVX-512 VNNI CPU | none | 2026-11-20 | Referenced | [QuixiAI/QuixiInfer](https://github.com/QuixiAI/QuixiInfer) |
| PowerInfer | Hot/cold neuron split CPU/GPU; slowed down | Consumer GPU + CPU | none | 2026-05-11 | Referenced | [Tiiny-AI/PowerInfer](https://github.com/Tiiny-AI/PowerInfer) |
| Mantiq | Standalone C++/CUDA engine for big MoE GGUFs: VRAM/RAM/NVMe expert tiering, per-machine calibration, dashboard. Author's one test: ~1.9x llama.cpp decode on a 3070 8 GB (with drafting); llama.cpp faster at prefill. Closest match to Tetraeder's idea | NVIDIA 7.0+, 32 GB RAM, fast NVMe; Windows and ROCm experimental | v2.4.0 | 2026-12-20 |  | [dahanco/mantiq](https://github.com/dahanco/mantiq) |
| Project Maya | Strata fork: GLM-5.3-Flash plus DeepSeek-V4.1-Flash, MiniMax-M3.1-Flash, Hy4-Flash, Inkling-2-Mini, Qwen4-35B-A3B; own quants, VRAM expert pool + RAM tier priced per expert at start, --layer-split auto placement search. club-3090: 49 to 51 tok/s on GLM-5.3-Flash, 2x 3090 | 1, 2 or 4 NVIDIA GPUs (per club-3090); AMD and Windows experimental | v1.2.35 | 2026-12-20 |  | [mw00/project-maya](https://github.com/mw00/project-maya) |
| PolyStrata | Strata plus a second CUDA engine for more MoE GGUFs (GLM 5.3 Flash, Qwen3.6-35B-A3B, Gemma 4 26B-A4B); GPU caches hot experts, CPU does the rest | NVIDIA + RAM | v0.2.20-poly.16-rc.3 | 2026-12-20 |  | [VecSzn/PolyStrata](https://github.com/VecSzn/PolyStrata) |
| QEngine | Own C++/CUDA engines for Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B with MTP (and DFlash2), tuned for 2 to 4 RTX 3090 tensor parallel over PCIe; Qwen4-35B-A3B about 360 to 550 tok/s on 2x 3090 | 2 to 4 RTX 3090 | v2.5.0 | 2026-12-19 |  | [bpx03/QEngine](https://github.com/bpx03/QEngine) |
| bucko-vllm | vLLM derivative for Qwen3.8-Flash-Next with experts and PLE table in host RAM, own expert cache, MTP3 | 2x RTX 3090 | v0.5.0 | 2026-10-15 |  | [DominikBucko/qwen38-flash-next-2x3090](https://github.com/DominikBucko/qwen38-flash-next-2x3090) |
| Torch (Jetson) | CUDA engine for one board, Jetson AGX Orin 64 GB, Qwen4-35B-A3B and Qwen3.8-Flash-Next, 262K context | Jetson AGX Orin | v0.8.19 | 2026-12-19 |  | [skipauthenticate/torch](https://github.com/skipauthenticate/torch) |
| deepseek-v4-flash-in-c | Single-model engine for DeepSeek-V4-Flash in C | CPU/GPU | v0.3.1 | 2026-09-10 |  | [shyringo/deepseek-v4-flash-0731-in-c](https://github.com/shyringo/deepseek-v4-flash-0731-in-c) |
| Speedy | Strata fork: Qwen3.8-Flash-Next on one or two RTX 3080 10 GB with experts in RAM; reports ~187 tok/s decode on two GPUs (Tetraeder external-reads note) | 1 or 2 consumer NVIDIA + RAM | v0.7.4 | 2026-12-13 | Referenced (external reads) | [DevDock-AI/Speedy](https://github.com/DevDock-AI/Speedy) |

### Other engine (1)

| Project | Good for | Hardware | Latest tag | Last commit | Tetraeder | Repo |
|---|---|---|---|---|---|---|
| Surogate | C++/CUDA; see Tetraeder's comparison note | RTX 5090, H100, DGX Spark | v1.5.19 | 2026-12-20 | Referenced (comparison note) | [invergent-ai/surogate](https://github.com/invergent-ai/surogate) |

### Distributed (7)

| Project | Good for | Hardware | Latest tag | Last commit | Tetraeder | Repo |
|---|---|---|---|---|---|---|
| Mesh LLM | Discovery, split serving across machines, Flash-MoE SSD plugin | Several boxes | v0.81.0-rc.2 | 2026-12-20 | Referenced | [Mesh-LLM/mesh-llm](https://github.com/Mesh-LLM/mesh-llm) |
| distributed-llama | Tensor parallel across CPU nodes over Ethernet | Several CPU boxes | v0.17.1 | 2026-12-16 | Referenced | [b4rtaz/distributed-llama](https://github.com/b4rtaz/distributed-llama) |
| exo | Pool Macs and other devices into one cluster | Several Macs/devices | vv0.0.10-alpha | 2026-11-06 | Referenced | [exo-explore/exo](https://github.com/exo-explore/exo) |
| NVIDIA Dynamo | Disaggregated prefill/decode orchestration over vLLM/SGLang/TRT-LLM | Data-center clusters | v1.8.0-qwen4-35B-dev.1 | 2026-12-20 | Referenced | [ai-dynamo/dynamo](https://github.com/ai-dynamo/dynamo) |
| GPUStack | Cluster manager that schedules llama.cpp/vLLM/others across heterogeneous GPUs and hosts; nearest product to a placement planner | Mixed GPUs, several hosts | v2.3.1rc1 | 2026-12-20 |  | [gpustack/gpustack](https://github.com/gpustack/gpustack) |
| prima.cpp | llama.cpp-based engine for heterogeneous home clusters with the Halda layer-assignment scheduler (paper arXiv 2504.08791); repo activity not checked | Mixed home devices |  |  |  | [arXiv 2504.08791](https://arxiv.org/abs/2504.08791) |
| Petals | BitTorrent-style swarm serving of big models across volunteers; dormant since 2024 | Many hosts over WAN | v2.2.0 | 2024-08-25 | Referenced (plan.md) | [bigscience-workshop/petals](https://github.com/bigscience-workshop/petals) |

### KV and memory (6)

| Project | Good for | Hardware | Latest tag | Last commit | Tetraeder | Repo |
|---|---|---|---|---|---|---|
| MFlashKV | GPU kernels read/write NVMe directly in 4 KiB blocks. Local NVMe path: CUDA only (Ampere+), takes the controller away from Linux. HIP and MUSA: RoCEv2 only. PureLRU GPU cache: Hopper+. On 3090s only the local path applies | Ampere+ and a dedicated NVMe; RDMA path needs RoCE NIC | none | 2026-12-16 |  | [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) |
| LMCache | KV offload and reuse across requests (CPU, disk, remote) for vLLM/SGLang | Serving boxes | v0.6.0rc2-xpu | 2026-12-20 | Referenced | [LMCache/LMCache](https://github.com/LMCache/LMCache) |
| Mooncake | KV-centric disaggregated serving and transfer engine (Kimi) | Clusters | v0.3.14-rc1 | 2026-12-20 | Referenced | [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) |
| kvpress | Library of KV cache compression/eviction methods for HF transformers | Research | v0.5.5 | 2026-12-07 |  | [NVIDIA/kvpress](https://github.com/NVIDIA/kvpress) |
| TurboQuant+ | 3 to 4 bit KV (TurboQuant). In vLLM upstream; llama.cpp mainline only has Hadamard rotation, full codec in forks | Any | v0.3.2.3 | 2026-07-20 |  | [TheTom/turboquant_plus](https://github.com/TheTom/turboquant_plus) |
| SparseEngine | Long-context engine with method-specific KV layouts and sparse attention kernels | NVIDIA | none | 2026-12-10 |  | [CURRENTF/SparseEngine](https://github.com/CURRENTF/SparseEngine) |

### Kernels (2)

| Project | Good for | Hardware | Latest tag | Last commit | Tetraeder | Repo |
|---|---|---|---|---|---|---|
| FlashInfer | Attention and sampling kernels used by vLLM and SGLang | NVIDIA | v0.7.8rc5 | 2026-12-19 | Referenced | [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) |
| candle | Rust ML framework (base of mistral.rs) | Any | 0.11.0 | 2026-12-12 | Referenced | [huggingface/candle](https://github.com/huggingface/candle) |

### App / server (5)

| Project | Good for | Hardware | Latest tag | Last commit | Tetraeder | Repo |
|---|---|---|---|---|---|---|
| Ollama | Easiest daemon and model manager, OpenAI and Anthropic API | Any | v0.40.25-rc0 | 2026-12-18 |  | [ollama/ollama](https://github.com/ollama/ollama) |
| KoboldCpp | llama.cpp in one binary with a writing-focused UI | Any | v1.126.2 | 2026-12-06 |  | [LostRuins/koboldcpp](https://github.com/LostRuins/koboldcpp) |
| Lemonade | Local server tuned for AMD (Ryzen AI NPU, ROCm) | AMD | v2026.51.5 | 2026-12-20 |  | [lemonade-sdk/lemonade](https://github.com/lemonade-sdk/lemonade) |
| llama-swap | Proxy that hot-swaps llama-server/vLLM/etc. per requested model | Any | v285 | 2026-12-20 |  | [mostlygeek/llama-swap](https://github.com/mostlygeek/llama-swap) |
| LocalAI | OpenAI drop-in with many backends (llama.cpp, vLLM, diffusers, audio) | Any | v5.3.0 | 2026-12-20 |  | [mudler/LocalAI](https://github.com/mudler/LocalAI) |

### UI (6)

| Project | Good for | Hardware | Latest tag | Last commit | Tetraeder | Repo |
|---|---|---|---|---|---|---|
| Unsloth Studio | Train, run and export in one web UI; llama.cpp inside, self-healing tool calls, API for Claude Code | NVIDIA for training, CPU/Mac for chat | v0.1.939-beta | 2026-12-20 | Idea source (AGPL, no code) | [unslothai/unsloth](https://github.com/unslothai/unsloth) |
| Open WebUI | The common chat front end for any OpenAI-compatible server | Any (Docker) | v0.14.3 | 2026-12-18 |  | [open-webui/open-webui](https://github.com/open-webui/open-webui) |
| Jan | Desktop app, local models plus remote APIs | Desktop | v0.8.8 | 2026-11-18 |  | [janhq/jan](https://github.com/janhq/jan) |
| AnythingLLM | Workspace with RAG and agents | Desktop / Docker | v1.21.0 | 2026-12-20 |  | [Mintplex-Labs/anything-llm](https://github.com/Mintplex-Labs/anything-llm) |
| text-generation-webui | Classic multi-backend web UI; quieter lately | Any | v4.9 | 2026-08-17 |  | [oobabooga/text-generation-webui](https://github.com/oobabooga/text-generation-webui) |
| LM Studio | Polished desktop app with headless server; closed source, no repo to track | Desktop |  |  |  |  |

### Apple engine (10)

| Project | Good for | Hardware | Latest tag | Last commit | Tetraeder | Repo |
|---|---|---|---|---|---|---|
| Espetero | From-scratch C++20/Metal server: MLX and GGUF, OpenAI/Anthropic/Ollama APIs, paged prefix-shared KV, MTP, MoE experts from SSD | Apple Silicon | v0.3.3 | 2026-12-20 |  | [JarJarFran/espetero](https://github.com/JarJarFran/espetero) |
| Kapitsa | C++ engine on hand-written Metal kernels plus the Neural Engine, own spec decoding | Apple Silicon | v0.2.45 | 2026-12-14 |  | [nace-ai/kapitsa](https://github.com/nace-ai/kapitsa) |
| raceline | Agent runtime and engine for Qwen3.5/3.8 on Metal 4 neural accelerators, native FP4 | Apple Silicon (M5 class) | v0.8.1 | 2026-11-17 |  | [audenvenn/raceline](https://github.com/audenvenn/raceline) |
| RawMetal | C++20/Metal and ANE engine, zero-copy mmaps all GGUF formats and MLX quants | Apple Silicon | v0.9.0-beta | 2026-12-06 |  | [anarh1st47/rawmetal](https://github.com/anarh1st47/rawmetal) |
| roton | Experimental Rust/Metal GGUF engine with no external crates | Apple Silicon | v0.6.0 | 2026-12-02 |  | [chainhelen/roton](https://github.com/chainhelen/roton) |
| TurboFieldfare | Swift/Metal engine running Gemma 4 26B-A4B on 8 GB Macs by streaming experts from SSD | Apple Silicon, even 8 GB | v0.1 | 2026-11-24 |  | [drumih/turbo-fieldfare](https://github.com/drumih/turbo-fieldfare) |
| Rapid-MLX | Faster MLX server, included in TokenRace | Apple Silicon | v1.2.2 | 2026-12-20 |  | [raullenchai/Rapid-MLX](https://github.com/raullenchai/Rapid-MLX) |
| oMLX | MLX server, included in TokenRace | Apple Silicon | v0.8.7 | 2026-12-18 |  | [jundot/omlx](https://github.com/jundot/omlx) |
| Locals | MLX server for running many agents at once, OpenAI/Anthropic/Ollama APIs | Apple Silicon | v0.2.2 | 2026-12-21 |  | [Generated-Computers/Locals](https://github.com/Generated-Computers/Locals) |
| DeeWaanAI Serve | Research MoE server on MLX measuring when hot-expert pinning beats llama.cpp | Apple Silicon | v0.1.0 | 2026-11-02 |  | [DeeWaanAI/deewaanai-serve](https://github.com/DeeWaanAI/deewaanai-serve) |

## Sources

- club-3090: https://github.com/noonghunna/club-3090 (BENCHMARKS.md, docs/engines/README.md)
- Awesome-LLM-Inference-Engine: https://github.com/sihyeong/Awesome-LLM-Inference-Engine
- TokenRace: https://github.com/ernext/tokenrace
- Niko1221/Strata README: https://github.com/Niko1221/Strata
- ro99/strata README: https://github.com/ro99/strata
- Tetraeder: https://github.com/lhns/tetraeder (README.md, docs/features.md, docs/sources.md, docs/notes/strata-parity.md)
- MFlashKV README: https://github.com/MiniMax-AI/MFlashKV
- Mantiq README: https://github.com/dahanco/mantiq
- TurboQuant status: https://github.com/TheTom/turboquant_plus and https://www.morphllm.com/turboquant
- Project Maya on r/LocalLLaMA (via mirror): https://docs.4allapi.com/en/news/2026-10-11-glm5-3-flash-%E7%89%88strata%E5%B7%B2%E5%90%91%E9%83%A8%E5%88%86%E7%94%A8%E6%88%B7%E5%BC%80%E6%94%BE-project-maya/
- Unsloth Studio licensing: https://github.com/unslothai/unsloth
- LocalScore: https://localscore.ai
