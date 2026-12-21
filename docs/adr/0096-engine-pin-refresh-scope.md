# 0096. Engine pin refresh to b13489: scope

Status: Proposed (read-only scoping pass 2026-12-21; tags [V] verified in code, [I] inferred; nothing built). Node `engine-pin-refresh`, ADR 0095 decision 3. Target b13489 (`b4db4ebf8`, 2026-12-18), the tag `bench-baseline-pin-refresh` moves the baseline to. Nothing was compiled: [V] = verified in code, header diff, `git apply --check` or git log of a blobless llama.cpp clone; [I] = inferred, needs a build or a run.

## Context

- Pin b12426 (`fc504f91`) to b13489 is 1063 commits; b13489 to b13559 is 70 more. [V]
- **The brief overstated the C API work.** The pin is already llama 1.0.0 (#32190, 2026-11-13, so the 35 removals and `llama_set_warmup` are absorbed) and ggml 1.0.0; the target is llama 1.2.0, ggml 1.3.0. `crates/ggml-sys/src/llama/context.rs:199-295,506` already uses `llama_batch_ext_*` and `llama_process`; the old `llama_batch` / `llama_decode` are only *deprecated* at the target (#32306), and bindgen does not turn C deprecation into Rust warnings. `llama-ext.h` is in `src/`, not in `wrapper.h`, so #33305 (which is "refactor decision model api", not a batch rename) does not touch us. #30565 is "llama : prune", before the pin, not a speculative API. [V]
- **Three of six patches are obsolete upstream; the other three apply unchanged.** [V]
- **Drafting is not binding-only.** The MTP/DFlash C API (`LLAMA_CONTEXT_TYPE_MTP`, `llama_dflash_variant`, `ctx_other`, `llama_set_embeddings_nextn*`) is already in the pin's `llama.h`; our crates use none of it. The draft driver is `common/speculative.cpp` (3817 lines, C++) and `--moe-cache-fit` is `common/common.cpp` + `src/llama-ext.h` (C++ linkage); `build.rs` builds with `LLAMA_BUILD_COMMON=OFF`. [V]
- What the rebase is for [I]: once the baseline is b13489, `bench-moe-cache-fit-pair` pits our builders on pin kernels against the target's CUDA MoE kernel work (#34173, #34805, #34769, #33019, #33618) as well as the reworked cache; a loss there may be kernels the rebase gives us for free, not placement.
- The node headline ("35 deprecated functions and the old llama_batch are gone") and ADR 0095's consequence line ("ggml 1.3.0, llama_batch_ext, six patches") are stale; the real cost is the patch queue, re-recorded goldens and box parity runs.

## 1. Patch queue at b13489

| Patch | At b13489 | Upstream | Action | Tests that cover it |
|---|---|---|---|---|
| 0001 MSVC AVX-512 VBMI define | fails to apply [V] | obsolete: #34492 (`ea4175472`, 2026-12-14) adds `__AVX512VBMI__ GGML_AVX512_VBMI` in the MSVC branch, `ggml-cpu/CMakeLists.txt:302` [V] | drop | `crates/ggml-sys/tests/cpu_dispatch.rs:18` `cpu_backend_reports_variant` (Windows CI) |
| 0002 IQK AVX-512 Q4_K/Q6_K decode | applies [V]; hook lands after the tiled check in `ggml_compute_forward_mul_mat_id` [V] | no equivalent: `ggml_vec_dot_q4_K_q8_K` / `q6_K_q8_K` in `arch/x86/quants.c` have no AVX-512 branch; the tiled path (`tiled/tiled.cpp:1206`) needs >= 8 rows per expert; x86 repack has Q4_K 8x8 (AVX2, AVX-VNNI GEMM #33343) only for weights in the repack buffer and the Q6_K branch has NEON entries only, no AVX2 (`repack.cpp:5019,5074-5084`). ik_llama.cpp main still feeds Q4_K/Q5_K/Q6_K with `Q8_2_X4` activations (`iqk_gemm_kquants.cpp:3174-3181`), so still no newer Q8_K kernel to re-copy [V] | **rework, small**: add `dst->type == GGML_TYPE_F32` to the hook guard, because #33024 lets MUL_MAT_ID write BF16 (`ggml-cpu.c` asserts `F32 || BF16`) and the hook writes floats [V]. Quant scales (#28898) are applied after the loop by `ggml_compute_forward_mul_mat_id_scale`, so the hook result still gets scaled [V] | `tests/iqk_kernels.rs` (4 tests, CI job `avx512-sde`), `tests/expert_matmul.rs` on a box |
| 0003 `ggml_threadpool_pause` in CPU registry | fails [V] | obsolete: #32378 (`d3c257a49`) adds the same `strcmp` branch, `ggml-cpu.cpp:792` [V] | drop | `crates/model/tests/prefetch.rs:274` `cpu_pool_pause_is_exact_and_counts_pauses` (bitwise logits with pauses on, pause count > 0; CPU) |
| 0004 CUDA mul_mat_id skips id -1 | fails (ggml-cuda.cu, mmid.cu/.cuh, mmvf.cu) [V] | obsolete: #33618 (`d27064223`, 2026-12-07) "skip the slots with id -1 in MUL_MAT_ID and ADD_ID", all paths, test-backend-ops exclusion removed [V] | drop; replace `PATCH_0004` (`ggml-sys/src/lib.rs:11`, `build.rs:47-62`) by an always-true capability, else `qwen3moe_shard.rs:431` rejects EP on GPU ranks [V] | `tests/mul_mat_id_skip.rs:278,285` (correctness), `:302` timing: upstream's implementation differs (capped zeroing blocks, "fix performance regression"), so ADR 0070's "time follows the local experts" must be re-measured on a box [I] |
| 0005 `ggml_graph_view_new` | applies [V]; `ggml_graph_view` still internal (`ggml-impl.h:407`), `ggml_graph_next_uid`, `ggml_new_object` present [V] | none | keep as is | `tests/exec_bindings.rs:46,281,371` (range graphs, fusion in ranges) |
| 0006 `ggml_graph_set_no_capture` | applies [V] (ggml-cuda.cu shrank to 4388 lines after #34725; hunk lands at `ggml_backend_cuda_graph_compute`); the other `is_enabled()` uses (`any_cuda_graph_enabled`, `graph_optimize`) exist at the pin too [V] | none | keep as is | `tests/exec_bindings.rs:435,477` |

Applied together on an LF checkout, 0002, 0005, 0006 apply cleanly at b13489 [V]; at b13559 each passes `git apply --check` alone [V], together not tried. Patch count goes 6 to 3, `docs/sources.md` loses three rows. The last five `rebase-weekly` runs (2026-11-16 to 12-14) failed; cause not read from the logs [V for the failures only].

## 2. C API breaks in our bindings

Method: every `llama_*`/`ggml_*`/`gguf_*` token in `crates/**/*.rs` (316) checked against the public headers bindgen reads, pin vs target, plus a declaration diff. [V]

- **Removed or signature-changed: none.** Only `ggml-sys` calls `sys::` directly; `crates/memory/src/ggml.rs` uses `raw::ggml_backend_dev_*` (unchanged). `engine`, `model`, `executor` go through ggml-sys wrappers. [V]
- **Deprecated, still present:** `llama_decode` (named only in comments), `llama_batch*` (unused). [V]
- **Enum growth:** `GGML_TYPE_COUNT` 44 to 144 (`GGML_TYPE_PTQ1_0 = 143`). `Type::from_id` / `from_name` (`ggml-sys/src/ggml/mod.rs:61-78`) loop to it and filter by null name and zero block size, so the gap stays harmless [V for code, I that the traits table is zero for 44-142]. New ops `GGML_OP_SLEEP`, `GGML_OP_SIGMOID_BACK` appended [V].
- **Struct growth:** `llama_model_quantize_params` gains 10 fields; we start from `llama_model_quantize_default_params()` (`quantize.rs:122`) [V]. `ggml_backend_dev_caps` gains `fast_async_host_input` (read-only for us) [V]. `ggml_init_params`, which we build as literals, is unchanged [V].
- **Proc-address contracts (bindgen cannot check):** `ggml_backend_comm_init/free/allreduce_tensor` (`comm.rs:44-46`), `ggml_backend_dev_get_extra_bufts`, `ggml_backend_set_n_threads`, `ggml_backend_cpu_set_threadpool`, `ggml_threadpool_new/free/pause`, `ggml_backend_cpu_set_use_ref`, `ggml_backend_get_features` (`cpu.rs:283,353-378`): CPU-side signatures identical (`ggml-cpu.h`, `ggml-cpu.cpp`) [V]; the comm function types `ggml_backend_comm_*_t` (`ggml-backend.h:215-229`) are outside the header diff, so unchanged [V], and `ggml_backend_cuda_comm_init` is byte-identical [V]. The NCCL allreduce now reduces F16/BF16 in their own type [V]; `allreduce.cu/.cuh` (internal 2-GPU path) also changed and was not read [I].
- **Rust mirrors of internals:** `ggml_gen_hadamard` (`ggml/mod.rs:129`) unchanged; `ggml_backend_cuda_comm_init` path logic (`comm.rs:97`) unchanged; `LLAMA_ATTN_ROT_DISABLE` still read (`llama-kv-cache.cpp:303`) [V].
- **Schema shim** (`shim/schema.cpp`): the five `common/` files exist; `json-schema-to-grammar.cpp`, `json-schema.cpp`, `trie.cpp/.h` changed (117 lines), same includes; `string_join/split/repeat` still declared in `common.h:867-869`; the new `<sys/mman.h>` is `__APPLE__`-only [V]. Compiles [I].
- **Behaviour change on the libllama path:** after #32378 libllama pauses its own threadpool after a multi-split graph (`llama-context.cpp`, `graph_compute`), which our `Threadpool` attached via `llama_attach_threadpool` inherits. Likely benign, changes libllama-engine timing on CPU+GPU splits [I].

## 3. What arrives on the libllama path

| Item | At the pin already | New by b13489 | Usable with binding work only? |
|---|---|---|---|
| MTP context, nextn embeddings, `ctx_other`, DFlash variants | yes [V] | `llama_model_n_embd_nextn`, d2t vocab trim for qwen35 MTP (#29143), Qwen4 MTP (#33702), DFlash2 fix for Qwen4-35B-A3B (#33695), draft context shares target compute buffers internally (#34202) [V] | the primitives yes; the draft loop no (`common/speculative.cpp`) |
| Recurrent rollback for drafts | snapshot mode | replay of pending GDN tokens (#31669, `delta-net-base.cpp:268`, `ggml_gated_delta_net_ext`), `rs_max` moves with the sequence [V] | no binding work; whether `seq_rm` now cuts up to `rs_max` tokens on qwen35moe needs a test [I] |
| FP8 KV | CUDA FA vec kernels for `f8_e4m3` and upstream default `GGML_CUDA_FA_QUANTS` include `f8_e4m3-f8_e4m3` at the pin [V] | Metal/Vulkan/CPU-RVV work only | yes, and now: our `build.rs` override list omits `f8_e4m3-f8_e4m3`; adding it plus `type_k/v` is independent of the rebase [V] |
| Reworked MoE cache | `moe_cache_size`, `moe_cache_cpu_share` in context params [V] | in-graph lookup (#33963), pipelined direct I/O reads of uploaded experts (#33698), direct I/O with the cache (#34038), pinned experts (#33612), borrowed prefill scratch (#33473), CPU share in graph (#34267) [V] | yes: setting the two params (crates/engine sets neither today [V]); `LLAMA_LOAD_MODE_DIRECT_IO` is already at the pin and bound (`ggml-sys/src/llama/model.rs:60,71`) [V]; the `--moe-cache-fit` picker is C++ in `common/` + `llama-ext.h`: port to Rust or shim [V] |
| Qwen4, qwen4exp, DeepSeek-V4/4.1, Mistral NemoChonk | DeepSeek-V4 HC ops already present [V] | `qwen4` (#33626), qwen4exp fixes, deepseek41 PP work [V] | yes, through libllama's loader; no own builder |

`serving-mtp-libllama` after the rebase still needs: (a) a draft loop over the C API, either a Rust port of the MTP part of `common/speculative.cpp` or a C shim over libcommon (building libcommon pulls its deps; the shim route is how `schema.cpp` works); (b) the rollback answer for Qwen3.6 (row above); (c) scheduler integration (draft and verify batches, acceptance metrics, rule 6 panel); (d) the judged pairing against llama-server with its own MTP, plus the Strata re-pin. Most of the node is (a) to (d); the rebase only removes the "pin too old for qwen35 d2t / Qwen4" blocker. [I]

## 4. ik_llama.cpp kernels as patches after the rebase

ik pin `b25c3fd2` is 316 commits behind ik main (`578feec6`, 2026-12-20) [V].

- **Keyed by quant format, patch candidates:** the K-quant GEMM/GEMV kernels for mainline formats (`iqk_gemm_kquants.cpp`: Q2_K..Q6_K, IQ4_XS; `iqk_gemm_legacy_quants.cpp`: Q4_0, Q8_0, ...; `iqk_gemm_iquants.cpp`) and the CPU flash-attention kernels (`iqk_flash_attn.cpp`, keyed by KV type). Constraint: current ik feeds Q4_K/Q5_K/Q6_K with `Q8_2_X4` (and `Q8_K32` for the repacked types) [V], which mainline ggml does not produce; 0002 got away with mainline's own Q8_K rows from `wdata` because KTransformers froze the older Q8_K kernel. A new ik kernel patch therefore also adds an activation quantization step (and its ggml type or a private buffer); size each format family above 0002, medium to large, plus rebase upkeep [I].
- **Tied to ik's graph, scheduler or API, ideas only:** #3060 overlap (in `ggml_backend_sched_compute_splits`, keyed on `GGML_OP_MOE_FUSED_UP_GATE` and ik's MoE-cache copy callback; +6.3% DeepSeek-V4.1, +2.5% Qwen3.8 decode per its PR) [V, diff read]. From file lists only: #3059 (`llama-build-context.cpp`), #3043 (`ggml.c`), #3127 (`iqk_mul_mat.cpp`, fused up/gate tails) [V for files, I for coupling]; #3072 and #3008 from titles only [I]. #3060's idea belongs to `memory-overlap-study`, not the patch queue.
- **ik-only formats** (IQ*_K, *_R4/_R8 repacks, IQ4_NT #2978, NT codecs): need new `ggml_type` ids and GGUF conversion; out of scope under ADR 0095 decision 1. [V]

## 5. Risks

- **Numerics of our builders** (`qwen3moe.rs`, `qwen3.rs`; ops wrapped in `ggml-sys/src/ggml/context.rs`: mul_mat, mul_mat_id, flash_attn_ext, rms_norm, rope_ext, soft_max, argsort_top_k, swiglu_split, get_rows/set_rows, cpy, concat, ...). No signature changed [V]. Kernel changes that can move low bits [I]: CUDA MMQ stream-k order (#32921), MoE MMQ tiles (#34805, #34769 Blackwell), q8_1 rows written by the RMS_NORM*w fusion (#34122), rms_norm_mul_rope fusion rules (#34163), MMVF for few-row F32 (#34348), one-thread soft_max/sum_rows (#33187), FA data-loading refactor (#32901), MMVQ gate/up split (#33019); CPU tiled FA for quantized KV (#33664, ADR 0050 formats), MUL_MAT chunk rounding (#33541). Expect greedy goldens to need re-recording per OS and parity tolerances (ADR 0065/0066 suites) to hold [I]. libllama's own Qwen3 reference graphs changed only in plumbing (`.scale` tensors applied automatically #32669, iSWA branch) [V], so the reference side is stable for Q4_K files.
- **Graph APIs:** `ggml_backend_sched_new` now treats `graph_size` as an initial size and grows in place (#34398); `ggml_backend_sched_new_child` / `can_reuse` added [V]. Our executor's whole-step graphs and ranges rely on 0005/0006 and fusion use counts, covered by `exec_bindings.rs` [V for tests].
- **Windows MSVC:** 0001 goes away; 0002 stays excluded on MSVC (`iqk-mm.h:10`). No CMake, C++ or CUDA standard bump in the diff [V]. Builds [I].
- **Vulkan:** #33639 builds Shaderc, glslang and SPIRV-Tools from source via FetchContent (`ggml-vulkan/cmake/shaderc/sources.json`, codeload.github.com) at configure time [V]. The CI `vulkan-build` job and docker lanes need network and get much slower; likely a `docs/sources.md` note [I].
- **Box image:** `docker/box/Dockerfile` builds the engine-pin tools, ik and the baseline separately from `vendor/PIN`; CUDA 12.8.1 base, no toolkit bump needed [V]. Rebuild time grows with the extra CUDA template instances [I].
- **Between b13489 and b13559** (70 commits): no public header change [V]. CUDA MMQ re-quantizes Q2_K, Q3_K, IQ2_XS, IQ2_S to Q8_0 on load (#35103, #35144, #35243, #35307) and a new pre-tokenizer regex engine (#35021) [V]: both could move libllama-engine goldens and Q3_K numerics [I]. None changes the patch answer; b13489 stays the target so engine and baseline match.

## Decision options

- **A. Rebase to b13489 now, as scoped (recommended once `bench-moe-cache-fit-pair` passes its bar).** Three patches dropped, one guarded, two carried; no binding port; goldens re-recorded; two box runs. Engine and baseline on the same tag.
- **B. Rebase to b13559 or later.** Same work plus the MMQ re-quant and tokenizer changes; moves the engine past the baseline, so paired runs compare different kernels. Only if the re-measure picks a later baseline tag.
- **C. Stay on b12426.** No cost now; keeps three dead patches, the failing weekly job, and blocks Qwen4/qwen35-d2t drafting.
- Independent of A to C: add `f8_e4m3-f8_e4m3` to `GGML_CUDA_FA_QUANTS` in `build.rs` if FP8 KV joins the KV format axis of `planner-kv-slot-prize`.

## Consequences (option A)

- Patch queue 6 to 3; `docs/sources.md`, `patches/series`, ADRs 0052/0061/0070 get a superseded note; `vendor/PIN` `commit`, `tag`, `image_tag` move; `ik_commit` may move separately.
- ADR 0095's consequence line and the node headline need correcting: the C API port is near zero; drafting needs a driver.
- Two box sessions (1 GPU with AVX-512, 2 GPUs) for parity, `expert_matmul`, `mul_mat_id_skip` timing, all-reduce and EP; never during a judged session.

## Work plan (option A)

| # | Item | Size | Gate | Parallel? |
|---|---|---|---|---|
| 1 | Move submodule and `vendor/PIN` to b13489; drop 0001, 0003, 0004 from `series`; replace `PATCH_0004` cfg with an always-true constant, keep `qwen3moe_shard.rs:431` passing | small | `patches/apply.sh` clean from the pin; `cargo build/test/clippy/fmt` on Linux lane | no, first |
| 2 | 0002: failing test first (MUL_MAT_ID with a BF16 `dst` via `ggml_set_compute_type`, Q4_K, one row per expert), then guard `dst->type == F32`; regenerate patch (CRLF rule in sources.md); ADR 0053 addendum (rules 1, 8) | small | new test + `iqk_kernels` under `avx512-sde`; keep-or-drop by a paired `expert_matmul` run at the target, `GGML_CPU_IQK_MM=0` against default (item 6) | with 3 |
| 3 | Bindings: rebuild bindgen, fix fallout (expected none), shim compile | small | `cargo test -p tetraeder-ggml-sys` incl. `exec_bindings`, `schema`, `llama` | with 2 |
| 4 | Windows MSVC and Vulkan CI | small to medium (Vulkan network/time) | `ci` workflow both OSes, `vulkan-build` | after 1 |
| 5 | Re-record greedy goldens per OS (`record_golden`), compare old vs new, commit | small | ADR rule 2 golden check | after 3 |
| 6a | Box, 1 GPU + AVX-512 host: GPU parity suites per split point (dense, MoE, multi-seq), `mul_mat_id_skip` incl. timing, `exec_bindings` GPU tests, paired `expert_matmul` IQK on/off | medium | ADR 0065/0066 parity thresholds; ADR 0070 timing property; IQK ratio | after 5 |
| 6b | Box, 2 GPUs: `comm.rs` all-reduce (NCCL and internal path), EP on GPU ranks (`qwen3moe_shard`, the former `PATCH_0004` consumer), multi-GPU parity | medium | ADR 0069 parity; EP exit tests | parallel with 6a (second box) |
| 7 | Box image rebuild (`box-image.yml` on merge) | small | provision log `cuda: ok` | after merge |
| 8 | Docs: sources.md rows, superseded notes, tree node and features.md | small | `tests/test_sources.py`, tech-tree `check.py` | with 7 |
| later | `serving-mtp-libllama`: draft driver (Rust port or shim), recurrent rollback test, scheduler wiring, judged pairing | large | its own ADR and pairing | after A |
| later | ik format-keyed CPU kernels as patches (with their activation quantizer) | medium to large per family | only if the re-measure's CPU expert share is large (ADR 0095 addendum) | independent |

Items 1 to 5 are one coherent chunk for one worker on one CI lane (about a day of wall time with CI [I]); 6a and 6b are two boxes for a few hours each, run in parallel.

## History

- 2026-12-21, work plan items 1 to 5 done on branch `engine-pin-refresh` (not merged; stays unmerged until the re-measure session ends). `vendor/PIN` and the submodule at b13489 (`b4db4ebf8`), `image_tag` `b13489-ikb25c3fd2-blb4db4ebf`; `series` is 0002, 0005, 0006 and applies clean with `patches/apply.sh`; 0002 guarded to an f32 `dst` with a test (ADR 0053 addendum); `PATCH_0004` replaced by the constant `CUDA_MMID_SKIPS_NEGATIVE_IDS = true`; the `GGML_VULKAN_SHADERC_SOURCE_DIR` environment variable is passed to cmake for offline Vulkan builds (#33639 downloads Shaderc, glslang and SPIRV-Tools while building). `f8_e4m3-f8_e4m3` stays out of `GGML_CUDA_FA_QUANTS` (node `engine-fp8-kv-fa`). Status stays Proposed until the two parity boxes (items 6a, 6b) ran; not measured.
- 2026-12-21, CI on the branch. The BF16 `dst` test failed red under the `avx512-sde` job and the native-static job before the guard (iqk wrote f32 bits into the BF16 buffer: `q4_K[0]` read -9.9e-11 against -15.29, then heap corruption). New at b13489: `ggml-cuda.cu` includes `nvml.h` (CUDA jobs failed with it missing), so the `cuda-build` job installs the `nvml-dev` (Linux) and `nvml_dev` (Windows) toolkit packages; the box image (CUDA devel base) has the header. The Vulkan compile-only job passed (it downloads the Shaderc sources, adding build time).
