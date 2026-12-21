# External sources

Everything in this repo or its builds that comes from another project: where it comes from, the exact version, its license, and how to update it. `tests/test_sources.py` checks that every patch in `patches/series` and every key in `vendor/PIN` has a row here. Rust crates and Python packages are pinned by `Cargo.lock` and `uv.lock` and are not listed.

## Vendored code (part of the engine)

| What | Source | Version | License | Update |
|---|---|---|---|---|
| ggml and libllama (`vendor/llama.cpp`, submodule) | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | `vendor/PIN` `tag`, `commit` | MIT | Pinned at b12426 (fc504f91d, 2026-11-15), moved from b11976 (2e0d86beb) for the c4 decode step (ADR 0073). Weekly rebase job (`rebase-weekly.yml`) tries upstream master with the patch queue. To bump: set `tag`, `commit` and `image_tag`, move the submodule, rerun `patches/apply.sh` (rebase patches that fail), re-record the goldens per OS (`ci` workflow with `record_golden`, commit both artifacts after comparing old and new values), CI on both OSes, the GPU parity suites on a box, and the box image (`box-image.yml` builds on the merge to main) |
| JSON schema to GBNF (`crates/ggml-sys/shim/schema.cpp`, built by `crates/ggml-sys/build.rs`) | Compiled from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) `common/json-schema-to-grammar.cpp`, `json-schema.cpp`, `json.cpp`, `trie.cpp`, `unicode.cpp` (read from `vendor/llama.cpp`, not copied); the shim copies `string_join`, `string_split` and `string_repeat` from `common/common.cpp` with the copyright line in its header | `vendor/PIN` `commit` | MIT (Copyright (c) 2023-2026 The ggml authors) | Follows the engine pin: after a pin move, rebuild and run `crates/ggml-sys/tests/schema.rs`; if the converter's files or their includes change, adjust the file list in `build_schema_shim` (ADR 0088) |

## Patch queue (`patches/`)

One row per patch in `patches/series`. A patch with code from another project names that project, the file and commit it was copied from, and its license; copied code keeps its copyright notice.

| Patch | Origin | Copied from (repo, path, commit) | License | ADR |
|---|---|---|---|---|
| `0001-msvc-avx512-vbmi-score.patch` | Own fix (one line; mirrors the non-MSVC branch of the same file; upstream commit not checked) | none | MIT (llama.cpp) | 0052 |
| `0002-iqk-avx512-q4k-q6k-decode.patch` | Copied from KTransformers (kernel by Iwan Kawrakow, ik_llama.cpp) plus our wrapper and hook | [kvcache-ai/ktransformers](https://github.com/kvcache-ai/ktransformers) `third_party/llamafile/iqk_mul_mat.inc` at `a02efe36b5802e7ca79a6b29146e01cf3b97d305` (v0.7.2), sha256 `9bef4f7bdd6c4ce4703a72f99944703d47a9bbd789349e1865310e868d148264`. The same Q4_K/Q6_K AVX-512 kernel is in [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) `ggml/src/iqk/iqk_gemm_kquants.cpp` at `ed868d928cf98f83589798b2b73416d42f3e6e2e` (MIT) | Apache-2.0 (Copyright 2024 Iwan Kawrakow, Copyright 2024 KVCache.AI; header kept in the file) | 0053 |
| `0003-cpu-registry-threadpool-pause.patch` | Own change (three lines: one `strcmp` branch in the CPU registry); not upstreamed | none | MIT (llama.cpp) | 0061 |
| `0004-cuda-mul-mat-id-skip-negative.patch` | Own change (CUDA `mul_mat_id` treats expert id -1 as no expert, matching the CPU kernel). Not a backport: checked upstream at b12274 (`202c1a229`), master (`de32b268c`, 2026-11-15) and b12426 (`fc504f91d`), whose generic path still asserts `expert_to_use >= 0` and whose MMVQ, MMQ and MMF paths leave id -1 rows unwritten. Rebased onto b12426, where MMQ and MMF read a stream-k `tile_spec` table (zeroed by the patch) | none | MIT (llama.cpp) | 0070 |
| `0005-graph-view-new.patch` | Own change (eleven lines: `ggml_graph_view_new` exports the internal `ggml_graph_view` as a graph object in a context, with a fresh graph uid on request, ADR 0069 History 2026-11-19). Not a backport: at b12426 (`fc504f91d`) `ggml_graph_view` is declared only in `ggml-impl.h` | none | MIT (llama.cpp) | 0075 |
| `0006-graph-no-capture.patch` | Own change (`ggml_graph_set_no_capture` and a `no_capture` field on `ggml_cgraph`; ggml-cuda skips capture and warm-up for a flagged graph, ADR 0081). Not a backport: checked at b12426 (`fc504f91d`), where only the `GGML_CUDA_DISABLE_GRAPHS` env var turns capture off, for the whole process | none | MIT (llama.cpp) | 0081 |

Updating `0002`: the copied file is frozen (ik moved Q4_K/Q6_K to `Q8_2_X4` activations on 2025-06-13, b7768e20, so there is no newer `Q8_K` kernel and no ik upstream path). To re-copy: clone the new `KT_VERSION` tag of kvcache-ai/ktransformers (shallow, read only); diff its `third_party/llamafile/iqk_mul_mat.inc` against `vendor/llama.cpp/ggml/src/ggml-cpu/iqk/iqk_mul_mat.inc` after `patches/apply.sh`; copy it over byte for byte (it has CRLF line endings); update the sha256 in `ggml/src/ggml-cpu/iqk/README` and here; regenerate the patch with `git -C vendor/llama.cpp -c core.autocrlf=false diff` (run `git add -N` on new files first, and diff only the files 0002 touches, since 0001 is staged); rerun `iqk_kernels` under SDE (CI job `avx512-sde`) and `expert_matmul` on a box.

## Baselines built into the box image or on the box

| What | Source | Version | License | Update |
|---|---|---|---|---|
| llama.cpp at the engine pin (`/opt/llama.cpp`) | ggml-org/llama.cpp | `vendor/PIN` `commit` | MIT | Follows the engine pin |
| llama.cpp baseline (`/opt/llama.cpp-baseline`, expert cache with CPU share #30966 and `--moe-cache-fit` #34318) | ggml-org/llama.cpp | `vendor/PIN` `baseline_tag`, `baseline_commit` | MIT | Pinned at b13489 (b4db4ebf8, 2026-12-18), the first tag with both `--moe-cache-fit` (#34318, the picker, in b13435) and #34577 (the cache's in-graph lookup and fill also for the default mmap load); no moe-cache change after it up to b13559 (`src/llama-moe-cache.cpp` is identical at b13559), so the cache is the build's best, plus the reworked cache (#33473, #33963), #30966, #28392 and #28413 from before. Moved from b12426 (fc504f91d, 2026-11-15) on 2026-12-21, ADR 0095, with no change to the engine pin; 1063 upstream commits, no flag removed in `common/arg.cpp` or `llama-bench.cpp`. The b12426 build stays in the image as `/opt/llama.cpp/bin/llama-server` and `llama-bench` (the engine pin build) for the anchor arm (`llamacpp-cache-anchor`). To bump: set `baseline_tag`, `baseline_commit` and the `-bl<8>` part of `image_tag`, move `bench/spec/phase5.toml` `pins.llama_cpp` with it (a test keeps them equal), diff `common/arg.cpp` and `tools/llama-bench/llama-bench.cpp` flags against the scripts, let `box-image.yml` build; `image_tag` changes with it, so boxes cannot provision until that build is pushed. Bump when upstream improves the expert cache |
| ik_llama.cpp (`/opt/ik_llama`) | [ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | `vendor/PIN` `ik_commit`, `ik_date` | MIT | Bump `ik_commit`; `image_tag` changes with it |
| KTransformers (kt-kernel, sglang-kt) | [kvcache-ai/ktransformers](https://github.com/kvcache-ai/ktransformers) | `KT_VERSION` in `scripts/ktransformers_build.sh` (0.7.2 = a02efe36) | Apache-2.0 | Change `KT_VERSION` |
| Colibri | [JustVugg/colibri](https://github.com/JustVugg/colibri) | `COLIBRI_COMMIT` in `scripts/colibri_build.sh` (v2.1.0 = 704a3f68) | see its repo | Change `COLIBRI_COMMIT` |
| sccache (image build cache) | [mozilla/sccache](https://github.com/mozilla/sccache) | `SCCACHE_VERSION` in `docker/box/Dockerfile` | Apache-2.0 | Change the ARG |
| Strata Terminal 0.2.20 and its CUDA engine 0.1.66 (`strata-engine-0.1.66-linux-x86_64-cuda-cuda13`), a reference engine in `bench-strata-q36` only; not part of any build | [Niko1221/Strata](https://github.com/Niko1221/Strata), release folder `https://github.com/Niko1221/Strata/releases/download/v0.2.20` (tag v0.2.20, commit a34979fc94f3d126b9bb8210f4ad311345688b52), `install.sh` from that folder, the engine package fetched by `strata launch --feed <folder>` into `~/.local/share/strata/components/engine/` on the box; the engine binary has sha256 `a8b072a9b8befd2510df89d448439f61265487a562bf969a5dbc6fed0b9a2ca5` | `strata_feed` in `scripts/strata_q36_box.sh` (v0.2.20, engine 0.1.66) | MIT | Change `strata_feed` to the new release folder and rerun `bench-strata-q36`; ADR 0085 decision 1 says moving the tag means rereading `docs/notes/strata-parity.md` |
| Claude Code (client in the Phase 3b proxy test) | npm `@anthropic-ai/claude-code` | `CLAUDE_CODE_VERSION` in `scripts/claude_code_proxy.sh` | proprietary, used as a client only | Change the variable |

## Tooling

| What | Source | Version | Update |
|---|---|---|---|
| taxameter (Vast box management) | [lhns/taxameter](https://github.com/lhns/taxameter) | tag in `pyproject.toml` | Bump the tag, `uv sync` |
| OpenTelemetry Collector contrib (`otelcol-contrib`, box collector and CI config check, ADR 0060; Apache-2.0) | [open-telemetry/opentelemetry-collector-releases](https://github.com/open-telemetry/opentelemetry-collector-releases), release tarball `otelcol-contrib_<v>_linux_amd64.tar.gz`, installed to `/opt/otelcol` by `scripts/otelcol_install.sh` | `OTELCOL_VERSION` 0.116.1 and its `OTELCOL_SHA256` in `scripts/otelcol_install.sh` (from the release's `opentelemetry-collector-releases_otelcol-contrib_checksums.txt`); the compose image `otel/opentelemetry-collector-contrib` in `deploy/docker-compose.yml` uses the same version | Change both, with the sha256 of the new tarball; check the hostmetrics names `scripts/otlp_host.py` reads against the receiver docs of that version |

## Ideas only (no code taken)

| Project | What we took | Why no code |
|---|---|---|
| [Strata](https://github.com/Niko1221/Strata) | Expert tiering, low-bit KV, checkpoints (plan.md levers table) | Different engine; designs only (its release binary runs as a measured reference, see Baselines) |
| [Unsloth](https://github.com/unslothai/unsloth) | Tool-call repair idea | `studio/` is AGPL-3.0: never copy |
| KTransformers | Parallel faulting I/O as the explanation of its decode speed (ADR 0045 addenda) | Read only |
