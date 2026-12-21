#!/usr/bin/env bash
# Phase 2 exit run (ADR 0035, 0037): Qwen3-235B-A22B Q4_K_M, larger than the box RAM, builder with MissPolicy::Cpu
# (tests/exit_regime.rs) against llama.cpp with expert offload (-ot) on the same box and threads.
# Waits for scripts/fetch_exit_model.sh. Started detached by `taxameter run scripts/exit_run.sh`; ends with
# EXIT_RUN_DONE rc=N in runs/vast/exit_run.log. Every stage has a time limit; a failed smoke gate stops the run.
# Every builder, KTransformers and llama.cpp cache run is sampled by scripts/engine_sample.py (disk reads and queue depth,
# major faults, CPU and GPU busy, RSS and page cache, prefill and decode apart): "host" and the CPU flags in "env" of the
# result JSON. ggml is built once for the native ISA of the box (TETRAEDER_GGML_NATIVE=ON, ADR 0052 addendum
# 2026-11-09: a DL build would compile 14 CPU variants on a fresh box); "ggml_system_info" in each result records
# the ISA. ktransformers-avx2 forces kt-kernel's AVX2 kernels.
# Host and engine metrics also go to a collector (ADR 0060, scripts/otelcol_box.sh) started before the first stage and
# stopped before DONE: the sampler posts to it, the builder exports to it (OTEL_EXPORTER_OTLP_ENDPOINT), hostmetrics
# scrapes the box, all into runs/vast/otel/<start>/; then every result gets "host_otlp" next to "host". OTEL_COLLECTOR=0
# runs without it; ENGINE_OTLP=0 keeps the collector but turns the builder's export off (the overhead pair).
# Session profiles (scripts/session.sh) set RESULTS_DATE, RESUME=1 (skip stages with a result) and DEADLINE (skip stages
# that would end after it).
# Stage order: with STAGES set (session.sh passes B1_STAGES there) the stages run in the order of that list, once
# each; unset, in code order (all stages). The block below runs once per listed stage with ONLY set to its name.
order=""
for _s in ${STAGES:-}; do [[ " $order " == *" $_s "* ]] || order="$order $_s"; done
# kt_variant <stage suffix without -repeat>: the KT_KERNEL_CPU_VARIANT value a ktransformers stage forces, empty for
# kt-kernel's own pick. Its names are in _cpu_detect.py (v0.7.2); "avx512" is not one and is silently ignored.
# avx512_vbmi is what it picks itself on Ice Lake (20261111a) and runs on Sapphire Rapids, whose own pick is amx
# (20261113d); KT_AVX512_VARIANT=avx512_bf16 (or another name) overrides
kt_variant() {
  case "$1" in
    avx512) echo "${KT_AVX512_VARIANT:-avx512_vbmi}" ;;
    repeat) ;;
    *) echo "$1" ;;
  esac
}
# DRY_RUN=1 prints the sequence and stops before any side effect
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "stage order:${order:- (code order, all stages)}"
  for _s in $order; do
    case "$_s" in
      ktransformers*)
        _v=${_s#ktransformers}
        _v=${_v#-}
        echo "$_s forces KT_KERNEL_CPU_VARIANT=$(kt_variant "${_v%-repeat}")"
        ;;
    esac
  done
  exit 0
fi
exec 8> /root/tetraeder_exit_run.lock; flock -n 8 || exit 0
cd "$(dirname "$0")/.." || exit 1
bash scripts/ensure_patches.sh 8>&- || exit 1  # ggml patch queue (ADR 0052)
export TETRAEDER_GGML_NATIVE="${TETRAEDER_GGML_NATIVE:-ON}"
if [ -d /opt/cargo ]; then export RUSTUP_HOME="${RUSTUP_HOME:-/opt/rustup}" CARGO_HOME="${CARGO_HOME:-/opt/cargo}"; fi
export PATH="/opt/cargo/bin:$HOME/.cargo/bin:$PATH" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"
# shellcheck source=scripts/box_libs.sh
. scripts/box_libs.sh
command -v sccache > /dev/null 2>&1 && export RUSTC_WRAPPER=sccache
# start the server with the lock fd closed: one started by cargo inherits fd 8 and keeps the flock (a relaunch
# then exits silently, b1b-levers 2026-11-10)
if [ "${RUSTC_WRAPPER:-}" = sccache ]; then sccache --start-server > /dev/null 2>&1 8>&- || true; fi
# shellcheck disable=SC1091
. "${TAXAMETER_HOME:-/root/.taxameter}/cuda_env.sh"
# RESULTS_DATE (scripts/session.sh) pins the results directory of a session that crosses midnight or resumes
date_dir="$PWD/bench/results/${RESULTS_DATE:-$(date +%Y%m%d)}"
mkdir -p "$date_dir" runs/vast
log=runs/vast/exit_run.log
# REQUIRE_ONE_NUMA=1 (ADR 0091 answer 8): a judged exit run starts only on a host with one NUMA node, as fetch_exit_model.sh
if [ "${REQUIRE_ONE_NUMA:-0}" = 1 ]; then
  lscpu > runs/vast/lscpu.txt 2>&1
  python3 -I scripts/sc_gates.py numa runs/vast/lscpu.txt >> "$log" 2>&1 || { echo "EXIT_RUN_DONE rc=33 (not a one-NUMA-node host)" >> "$log"; exit 33; }
fi
stamp=$(date +%H%M%S)
# this box's GPU only, as moe_check.sh: another arch list rebuilds ggml-cuda for every arch (an hour, no cache hit)
if [ -z "${TETRAEDER_CUDA_ARCHS:-}" ]; then
  archs=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2> /dev/null | tr -d ' .' | grep -E '^[0-9]+$' | sort -un | paste -sd';')
  [ -n "$archs" ] && export TETRAEDER_CUDA_ARCHS="$archs"
fi
model="$PWD/${TETRAEDER_MODELS_DIR:-.hf_cache}/Qwen__Qwen3-235B-A22B-GGUF/Q4_K_M/Qwen3-235B-A22B-Q4_K_M-00001-of-00005.gguf"
threads="${THREADS:-$(bash scripts/kt_threads.sh "${STAGES:-ktransformers}")}"
threads=$(bash scripts/clamp_threads.sh "$threads")
# RAM the container may use: the cgroup limit if set, else MemTotal. The exit test needs a model larger than RAM, but
# Vast's cgroup limit can exceed the offer's RAM (183 GB on a "126 GB" offer, model 142 GB). So a balloon process
# holds the difference to EMULATE_RAM_GB (default 128) as touched anonymous memory (no swap: it stays resident), and
# both engines, page cache included, run within the rest. The RAM tier gets the emulated RAM minus RAM_RESERVE_GB.
# (cgroup v2 memory.max, else v1 limit_in_bytes, which reads as a huge number when unlimited; at most MemTotal)
total=$(awk '/MemTotal/ { print $2 * 1024 }' /proc/meminfo)
mem=$(cat /sys/fs/cgroup/memory.max 2> /dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2> /dev/null)
case "$mem" in '' | max) mem=$total ;; esac
[ "$mem" -gt "$total" ] && mem=$total
emulated=$((${EMULATE_RAM_GB:-128} * 1000000000))
balloon=$((mem - emulated))
# The balloon must outlive the OOM killer: engines get oom_score_adj 1000 (scripts/oom_engine.sh), the balloon -1000 when
# the container allows it. Before and after every stage balloon_pre/balloon_post check it (scripts/balloon_guard.py);
# a dead or shrunken balloon is restarted and the stage's result gets balloon_ok false and the reason, because the run
# had no memory pressure (20261112f: killed during the dio cache stage, later stages ran with the model resident).
start_balloon() {
  python3 -c "
import sys, time
n = int(sys.argv[1])
b = bytearray(n)
b[::4096] = b'\x01' * len(range(0, n, 4096))
print('balloon holds', n, 'B', flush=True)
time.sleep(10**9)
" "$balloon" >> runs/vast/exit_run.log 2>&1 &
  balloon_pid=$!
  if echo -1000 > /proc/$balloon_pid/oom_score_adj 2> /dev/null; then
    echo "[$(date +%T)] balloon pid $balloon_pid: oom_score_adj -1000"
  else
    echo "[$(date +%T)] balloon pid $balloon_pid: oom_score_adj -1000 not allowed (no CAP_SYS_RESOURCE); engines run at 1000"
  fi
  sleep 60  # touching the pages takes a while; the run must not start before
}
balloon_note=""
# balloon_pre: restart a balloon that died between stages; the next balloon_post records it
balloon_pre() {
  balloon_note=""
  [ "$balloon" -gt 0 ] || return 0
  local why
  why=$(python3 -I scripts/balloon_guard.py check --pid "$balloon_pid" --target "$balloon") && return 0
  balloon_note="before stage: $why"
  echo "[$(date +%T)] BALLOON PROBLEM $balloon_note; restarting"
  start_balloon
}
# balloon_post <stage> <json>: check after the stage; record balloon_ok in its JSON (a sidecar when it is no object).
# It also records cotenant_ok (scripts/cotenant_guard.py, from the host block); that never fails the run.
balloon_post() {
  python3 -I scripts/cotenant_guard.py merge --json "$2" || true
  [ "$balloon" -gt 0 ] || return 0
  local why ok=true
  if ! why=$(python3 -I scripts/balloon_guard.py check --pid "$balloon_pid" --target "$balloon"); then
    balloon_note="${balloon_note:+$balloon_note; }after stage: $why"
    echo "[$(date +%T)] BALLOON PROBLEM in $1: $why; restarting"
    start_balloon
  fi
  [ -z "$balloon_note" ] || ok=false
  python3 -I scripts/balloon_guard.py merge --json "$2" --ok $ok --reason "$balloon_note" || true
  [ "$ok" = true ] || rc=31
}
if [ "$balloon" -gt 0 ]; then
  start_balloon
  trap 'kill $balloon_pid 2> /dev/null' EXIT
  mem=$emulated
  # ADR 0092 section 4: the planner's RAM budget under the balloon is measured, not the nominal EMULATE_RAM_GB. Wait
  # until the balloon holds its full target (not 90%), then read the cgroup with the samplers running and before the
  # engine starts: memory.max - memory.current + inactive_file - 1 GiB. env.json gets it with its inputs; a node
  # graph named in RAM_BUDGET_HW gets it as cpu0 capacity_bytes (each node of a cluster before `cluster profile`).
  python3 -I scripts/balloon_guard.py wait --pid "$balloon_pid" --target "$balloon" --timeout "${BALLOON_FULL_WAIT_S:-1800}" \
    || echo "[$(date +%T)] balloon not at its full target; the budget below is read anyway"
  python3 -I scripts/balloon_guard.py budget --cgroup "${CGROUP_DIR:-/sys/fs/cgroup}" --env-json "$date_dir/env.json" \
    ${RAM_BUDGET_HW:+--hw "$RAM_BUDGET_HW"} || echo "[$(date +%T)] RAM budget not measured; plan against the nominal size"
fi
# The builder reads with direct I/O (no page cache): besides the tiers it holds the bounce buffers (1.3 GB) and about
# 1 GB of process memory (peak RSS 72.75 GB with a 70.8 GB RAM tier, 2026-11-02), so 8 GB is left for the rest.
ram_bytes=$((mem - ${RAM_RESERVE_GB:-8} * 1000000000))
# expert VRAM: VRAM_SLOT_BYTES if set, else what llama.cpp's tuned -ot puts on the GPU (stage llama-fit), else 5.5 GB
vram_bytes="${VRAM_SLOT_BYTES:-5500000000}"
. scripts/vramfill.sh
# bytes the KV frees against F16/F16 (2048 B per token per layer): 94 layers x 33024 positions x (2048 - per-token bytes)
kv_free() { echo $((94 * 33024 * (2048 - $1))); }
vramfill_bytes=$(vramfill_from_smi "$vram_bytes")
# OT_FIT: the tuned llama.cpp -ot when the llama-fit stage is skipped
ot_fit="${OT_FIT:-blk\.[0-3]\.ffn_.*_exps=CUDA0;exps=CPU}"
ik_bench="${IK_BENCH:-/opt/ik_llama/bin/llama-bench}"
bench="${LLAMA_BENCH:-/opt/llama.cpp/bin/llama-bench}"
# natural text for the prompt (random token ids spread routing pessimistically), frozen: it was built from the
# checkout's AGENTS.md and ADRs, so every ADR edit changed the 32K prompt (ADR 0038, "Correction and default on (2026-11-03)"). Copied for the scripts
# that read /root/exit_prompt.txt (Colibri, KTransformers).
prompt=/root/exit_prompt.txt
cp bench/prompts/exit_prompt.txt "$prompt"
rc=0
# shellcheck source=scripts/stage_budget.sh
. scripts/stage_budget.sh
# Minutes a stage takes on the 91 GB / 3090 class (docs/sessions.md has the sources); the deadline guard uses them.
stage_min() {
  case "$1" in
    smoke) echo 3 ;;
    disk-curve) echo 2 ;;
    dispatch-floor) echo 3 ;;
    anchors-builder-short) echo 12 ;;
    gpu-tests) echo 20 ;;
    drift-ref*) echo 9 ;;
    drift-*) echo 4 ;;
    llama-fit) echo 10 ;;
    main-prefetch-gpugroup) echo 15 ;; # the timed GPU group is slower than main-prefetch; last in its session, so no measured time
    main-prefetch | main-repeat) budget_min 26 "$LAST_BUILDER_SEC" ;; # measured 20 to 26 min on the 235B at 32K
    main-overlap* | main-prefetch*) budget_min 10 "$LAST_BUILDER_SEC" ;; # builder 32K stages: measured
    ktransformers) echo 25 ;;
    ktransformers-*) echo 20 ;;
    llamacpp-cache*) budget_min 30 "$LAST_CACHE_SEC" ;; # per share: 29 to 30 min with load and warmup on 20261111c and 20261111g
    moe-tune) echo 45 ;;
    reference) echo 15 ;;
    trace) echo 20 ;; # 15 plus about 4 min of gbelady (24 s per RAM size at 4 of 16 ubatches, timed on a synthetic 235B trace)
    kv-quality) echo 30 ;;
    levers-snap) echo "${SNAP_STAGE_MIN:-90}" ;; # 26 min prefill, then 15 arm-rounds of reload, first ubatch, restore, 80 tokens
    exit-*) echo 40 ;;
    colibri-*) echo 60 ;;
    *) echo 10 ;;
  esac
}
# DEADLINE (epoch seconds, from scripts/session.sh): a stage that would end after it is skipped, so the box cap holds
fits() {
  [ -n "${DEADLINE:-}" ] || return 0
  local m
  m=$(stage_min "$1")
  [ $(($(date +%s) + m * 60)) -le "$DEADLINE" ] && return 0
  echo "[$(date +%T)] skip $1: needs about $m min, deadline $(date -d "@$DEADLINE" +%T)"
  return 1
}
# RESUME=1: a stage whose result file (exit-<name>-<stamp>.json) with numbers is already in date_dir is not rerun
stage_done() {
  [ "${RESUME:-0}" = 1 ] || return 1
  python3 -I - "$date_dir" "$1" << 'EOF'
import glob, json, os, re, sys
d, name = sys.argv[1:3]
for f in glob.glob(os.path.join(d, f"exit-{name}-*.json")):
    if not re.fullmatch(rf"exit-{re.escape(name)}-\d+\.json", os.path.basename(f)):
        continue
    try:
        j = json.load(open(f))
    except ValueError:
        continue
    if j.get("ok") is True or any(r.get("decode_tok_s") for r in j.get("runs") or []):
        sys.exit(0)
sys.exit(1)
EOF
}
# STAGES (space list of stage names, default all) lets a relaunch skip stages that already ran
want() {
  [ -z "${ONLY:-}" ] || [ "$ONLY" = "$1" ] || return 1
  [ -z "${STAGES:-}" ] || [[ " $STAGES " == *" $1 "* ]] || return 1
  if stage_done "$1"; then
    echo "[$(date +%T)] skip $1: result in $date_dir"
    return 1
  fi
  fits "$1"
}
# KTransformers installs while the model downloads (its own log and lock)
if want ktransformers || want ktransformers-avx2 || want ktransformers-repeat || want ktransformers-avx512 || want ktransformers-avx512-repeat; then
  bash scripts/ktransformers_build.sh 8>&- &
  kt_build_pid=$!
fi
# Colibri builds while the model downloads (its own log and lock; fd 8 is this script's lock)
if want colibri-short || want colibri-deep; then
  bash scripts/colibri_build.sh 8>&- &
  colibri_build_pid=$!
fi
{
  echo "[$(date +%T)] start: threads $threads, memory $mem B (balloon ${balloon} B), ram tier $ram_bytes B, vram slots $vram_bytes B, vramfill slots $vramfill_bytes B"
  nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm,clocks_throttle_reasons.active --format=csv
  # build while the model downloads
  cargo test --release -p tetraeder-model --features tetraeder-ggml-sys/cuda --test exit_regime --no-run || rc=21
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo)"
  echo "avx512 flags: $(grep -o -w 'avx512[a-z_0-9]*' /proc/cpuinfo | sort -u | tr '\n' ' ')"
  if want gpu-tests; then
    # GPU checks on the synthetic fixtures (no model needed): logits against RAM slots and prefetch (ADR 0045)
    echo "[$(date +%T)] start gpu-tests"
    TETRAEDER_REQUIRE_GPU=1 timeout -k 30 20m cargo test --release -p tetraeder-model --features tetraeder-ggml-sys/cuda --test cpu_experts       -- gpu_ --nocapture --test-threads 1 > "$date_dir/gpu-tests-$stamp.log" 2>&1
    # ADR 0054: the service and arrival-order compute give the serial logits on the GPU builder
    TETRAEDER_REQUIRE_GPU=1 timeout -k 30 20m cargo test --release -p tetraeder-model --features tetraeder-ggml-sys/cuda --test overlap       -- gpu_ --nocapture --test-threads 1 >> "$date_dir/gpu-tests-$stamp.log" 2>&1
    # ADR 0059: decode admission into VRAM slots stays within the GPU tolerance of the static tier
    TETRAEDER_REQUIRE_GPU=1 timeout -k 30 20m cargo test --release -p tetraeder-model --features tetraeder-ggml-sys/cuda --test admit       -- gpu_ --nocapture --test-threads 1 >> "$date_dir/gpu-tests-$stamp.log" 2>&1
    echo "[$(date +%T)] done gpu-tests rc=$?"
    tail -20 "$date_dir/gpu-tests-$stamp.log"
  fi
  # a session that lists KT stages exists for the KT pairing: a failed KT build ends it before the model download
  # finishes, instead of running builder-only stages (20261113h: no kt-kernel wheel for the RTX 5090). KT_OPTIONAL=1
  # keeps the old behaviour
  if [ -n "${kt_build_pid:-}" ] && [ "${KT_OPTIONAL:-0}" != 1 ]; then
    wait "$kt_build_pid"
    kt_rc=$?
    kt_build_pid=
    if [ "$kt_rc" != 0 ]; then
      echo "[$(date +%T)] KT_BUILD_FAILED rc=$kt_rc: ending the session (see runs/vast/ktransformers_build.log)"
      cp -p runs/vast/ktransformers_build.log "$date_dir/" 2> /dev/null
      touch "$date_dir/DONE"
      echo "EXIT_RUN_DONE rc=32"
      exit 0
    fi
  fi
  echo "[$(date +%T)] waiting for the model"
  for _ in $(seq 1 1440); do bash scripts/log_done.sh runs/vast/fetch_exit.log FETCH_DONE && break; sleep 5; done
  grep FETCH_DONE runs/vast/fetch_exit.log | tail -1
  grep -q "FETCH_DONE rc=0" runs/vast/fetch_exit.log || { echo "model fetch failed"; rc=20; }
} >> "$log" 2>&1

# MAJ:MIN of the model's block device, probed once (a 2 GB direct read)
ensure_disk() {
  [ -n "${HOST_DISK_DEV:-}" ] || HOST_DISK_DEV=$(python3 scripts/engine_sample.py probe-disk "$model")
}

# membw_probe <name>: 10 s copy-bandwidth probe at the stage's threads, JSON to membw-<name>-<stamp>.json (MEMBW_PROBE=0
# skips it); sets $membw_json (empty when skipped or failed)
membw_probe() {
  membw_json=""
  [ "${MEMBW_PROBE:-1}" = 0 ] && return 0
  local f="$date_dir/membw-$1-$stamp.json"
  TETRAEDER_STAGE="$1" python3 scripts/engine_sample.py membw --seconds 10 --threads "$threads" > "$f" || { echo "membw probe failed for $1"; rm -f "$f"; return 0; }
  membw_json=$f
}

# exit_regime <name> <minutes> [ENV=VALUE...]: one harness run, JSON to exit-<name>-<stamp>.json, sampled alongside
exit_regime() {
  local name=$1 min=$2
  shift 2
  want "$name" || return 0
  # RANDOM_PROMPT=1: pseudo-random token ids instead of the prompt text, as llama-bench uses
  local text=(TETRAEDER_EXIT_PROMPT_FILE="$prompt")
  [[ " $* " == *" RANDOM_PROMPT=1 "* ]] && text=()
  # deep builder stages decode in 4 windows, so a warm-up after the prefill shows (run-level decode_tok_s, decode_io and
  # profile stay whole-run aggregates); a caller's own TETRAEDER_EXIT_DECODE_WINDOWS in "$@" comes later and wins
  case "$name" in main-overlap* | main-prefetch* | main-repeat) text+=(TETRAEDER_EXIT_DECODE_WINDOWS=4) ;; esac
  echo "[$(date +%T)] start $name"
  balloon_pre
  local t0=$SECONDS json="$date_dir/exit-$name-$stamp.json" samples="runs/vast/samples-$name-$stamp.jsonl"
  # the builder's own metrics to the collector every second (ADR 0060), with the stage as a resource attribute
  local otel=() attrs="tetraeder.stage=$name"
  if [ -n "${TETRAEDER_HOST_OTLP:-}" ] && [ "${ENGINE_OTLP:-1}" = 1 ]; then
    [ -n "${TETRAEDER_SESSION:-}" ] && attrs="$attrs,tetraeder.session=$TETRAEDER_SESSION"
    otel=(OTEL_EXPORTER_OTLP_ENDPOINT="$TETRAEDER_HOST_OTLP" OTEL_METRIC_EXPORT_INTERVAL=1000
      OTEL_RESOURCE_ATTRIBUTES="$attrs,host.id=${CONTAINER_ID:-$(hostname)}")
  fi
  ensure_disk
  membw_probe "$name"
  env "${text[@]}" "${otel[@]}" TETRAEDER_EXIT_GGUF="$model" TETRAEDER_EXIT_GPU=1 TETRAEDER_EXIT_THREADS="$threads" \
    TETRAEDER_EXIT_VRAM_SLOT_BYTES="$vram_bytes" TETRAEDER_EXIT_RAM_SLOT_BYTES="$ram_bytes" \
    TETRAEDER_EXIT_OUT="$json" \
    TETRAEDER_EXIT_MACHINE="vast $(hostname)" "$@" \
    bash scripts/oom_engine.sh timeout -k 30 "${min}m" cargo test --release -p tetraeder-model --features tetraeder-ggml-sys/cuda \
    --test exit_regime -- --ignored --nocapture &
  local pid=$!
  TETRAEDER_STAGE="$name" python3 scripts/engine_sample.py sample --pid "$pid" --disk "$HOST_DISK_DEV" --out "$samples" 8>&- &
  local spid=$!
  wait "$pid"
  local r=$?
  wait "$spid"
  if [ -s "$json" ]; then
    python3 scripts/engine_sample.py summarize --samples "$samples" --threads "$threads" --builder-json "$json" \
      --out "$samples.summary" --merge-into "$json" ${membw_json:+--membw "$membw_json"} > /dev/null || echo "host summary failed for $name"
  fi
  [ -s "$json" ] && record_stage_sec "$name" $((SECONDS - t0))
  balloon_post "$name" "$json"
  echo "[$(date +%T)] done $name rc=$r"
  return $r
}

# levers_snap <env...>: the multi-arm harness (tests/exit_regime.rs exit_regime_arms): one process prefills the frozen
# prompt once, saves the KV, then reloads the model per arm and round, restores the KV and times 64 decode tokens, so the
# arms of a pairing sit minutes apart on the same host. Result per arm and round: exit-<arm>-r<k>-<stamp>.json, plus
# exit-levers-snap-<stamp>.json (shared prefill and snapshot numbers, greedy equality). Opt in through STAGES only.
# SNAP_ARMS ("name:ENV=V,ENV=V;name2:...") and SNAP_ROUNDS (3) replace the arms and rounds. The RAM tier is
# SNAP_HEADROOM_GB (7) smaller than in the other stages: restoring the 6 GB snapshot (on disk, read back whole) must fit
# beside it, so pair these arms only with each other. SNAP_REPLAY_LAST=1 recomputes the last ubatch after each restore
# (about 2 min per arm and round) to refill the RAM tier like the prefill's end did.
levers_snap() {
  local name=levers-snap min=${SNAP_STAGE_RUN_MIN:-120}
  want "$name" || return 0
  local arms=${SNAP_ARMS:-"main-overlap:;poll50:TETRAEDER_EXIT_CPU_POLL=50;pause50:TETRAEDER_EXIT_CPU_POLL=50,TETRAEDER_EXIT_POOL_PAUSE=1;ramfreq:TETRAEDER_EXIT_RAM_POLICY=freq:0.5;thp:TETRAEDER_EXIT_RAM_HUGEPAGES=1"}
  echo "[$(date +%T)] start $name: $arms"
  balloon_pre
  local t0=$SECONDS json="$date_dir/exit-$name-$stamp.json" samples="runs/vast/samples-$name-$stamp.jsonl"
  local otel=() attrs="tetraeder.stage=$name"
  if [ -n "${TETRAEDER_HOST_OTLP:-}" ] && [ "${ENGINE_OTLP:-1}" = 1 ]; then
    [ -n "${TETRAEDER_SESSION:-}" ] && attrs="$attrs,tetraeder.session=$TETRAEDER_SESSION"
    otel=(OTEL_EXPORTER_OTLP_ENDPOINT="$TETRAEDER_HOST_OTLP" OTEL_METRIC_EXPORT_INTERVAL=1000
      OTEL_RESOURCE_ATTRIBUTES="$attrs,host.id=${CONTAINER_ID:-$(hostname)}")
  fi
  ensure_disk
  membw_probe "$name"
  env TETRAEDER_EXIT_PROMPT_FILE="$prompt" TETRAEDER_EXIT_DECODE_WINDOWS=4 "${otel[@]}" TETRAEDER_EXIT_GGUF="$model" \
    TETRAEDER_EXIT_GPU=1 TETRAEDER_EXIT_THREADS="$threads" TETRAEDER_EXIT_VRAM_SLOT_BYTES="$vram_bytes" \
    TETRAEDER_EXIT_RAM_SLOT_BYTES=$((ram_bytes - ${SNAP_HEADROOM_GB:-7} * 1000000000)) \
    TETRAEDER_EXIT_MACHINE="vast $(hostname)" "$@" \
    TETRAEDER_EXIT_ARMS="$arms" TETRAEDER_EXIT_ARM_ROUNDS="${SNAP_ROUNDS:-3}" TETRAEDER_EXIT_ARM_WARMUP=16 \
    TETRAEDER_EXIT_ARM_REPLAY_LAST="${SNAP_REPLAY_LAST:-0}" TETRAEDER_EXIT_ARMS_DIR="$date_dir" \
    TETRAEDER_EXIT_ARMS_STAMP="$stamp" TETRAEDER_EXIT_SNAP_DIR="$PWD/runs/vast" \
    bash scripts/oom_engine.sh timeout -k 30 "${min}m" cargo test --release -p tetraeder-model --features tetraeder-ggml-sys/cuda \
    --test exit_regime -- --ignored --nocapture --exact exit_regime_arms &
  local pid=$!
  TETRAEDER_STAGE="$name" python3 scripts/engine_sample.py sample --pid "$pid" --disk "$HOST_DISK_DEV" --out "$samples" 8>&- &
  local spid=$!
  wait "$pid"
  local r=$?
  wait "$spid"
  # one host block per arm result, cut from the shared sample file by the arm's own decode windows
  local f
  for f in "$date_dir"/exit-*-r[0-9]*-"$stamp".json; do
    [ -s "$f" ] || continue
    python3 scripts/engine_sample.py summarize --samples "$samples" --threads "$threads" --builder-json "$f" \
      --out "$samples.$(basename "$f" .json).summary" --merge-into "$f" ${membw_json:+--membw "$membw_json"} > /dev/null \
      || echo "host summary failed for $f"
  done
  if [ -s "$json" ]; then
    python3 -I -c 'import json, sys; d = json.load(open(sys.argv[1])); print("greedy_equal_all:", d["greedy_equal_all"], "snapshot:", d["snapshot"]["bytes"], "B", d["snapshot"]["storage"], "prefill_s:", round(d["snapshot"]["prefill_s"]))' "$json" || true
  fi
  balloon_post "$name" "$json"
  echo "[$(date +%T)] done $name rc=$r after $((SECONDS - t0)) s"
  return $r
}

# baseline <engine-bin> <name> <minutes> <args...>: llama-bench JSON to <name>-<stamp>.json
baseline() {
  local bin=$1 name=$2 min=$3
  shift 3
  want "$name" || return 0
  [ -x "$bin" ] || { echo "skip $name: $bin missing"; return 0; }
  echo "[$(date +%T)] start $name"
  membw_probe "$name"
  balloon_pre
  bash scripts/oom_engine.sh timeout -k 30 "${min}m" "$bin" -m "$model" -ngl 99 -fa 1 -t "$threads" -r 1 -o json "$@" > "$date_dir/$name-$stamp.json"
  local r=$?
  balloon_post "$name" "$date_dir/$name-$stamp.json"
  echo "[$(date +%T)] done $name rc=$r"
}

# colibri <short|deep>: the Colibri baseline (scripts/colibri_exit.sh), same model, threads and RAM as the builder
colibri() {
  want "colibri-$1" || return 0
  [ -n "${colibri_build_pid:-}" ] && wait "$colibri_build_pid"
  colibri_build_pid=
  echo "[$(date +%T)] start colibri-$1"
  balloon_pre
  bash scripts/oom_engine.sh bash scripts/colibri_exit.sh "$model" "$threads" "$ram_bytes" "$date_dir/exit-colibri-$1-$stamp.json" "$1" 8>&-
  local r=$?
  balloon_post "colibri-$1" "$date_dir/exit-colibri-$1-$stamp.json"
  echo "[$(date +%T)] done colibri-$1 rc=$r"
}

# ktransformers [avx2|avx512|avx512-repeat|repeat]: the KTransformers baseline (scripts/ktransformers_exit.sh), deep profile, same threads
# and RAM; with avx2 (stage ktransformers-avx2) kt-kernel is forced to its AVX2 kernels, as our portable ggml build
# runs; avx512 forces avx512_vbmi (the script marks the result invalid if kt-kernel logs another variant); repeat (stage ktransformers-repeat) is the second default run of a noise-band pair
ktransformers() {
  local name=ktransformers${1:+-$1} variant=${1:-}
  variant=${variant%-repeat}
  [ "$variant" = repeat ] && variant=
  variant=$(kt_variant "$variant")
  want "$name" || return 0
  [ -n "${kt_build_pid:-}" ] && wait "$kt_build_pid"
  kt_build_pid=
  echo "[$(date +%T)] start $name"
  ensure_disk
  balloon_pre
  # KT_KERNEL_CPU_VARIANT only for a variant: set but empty is not the same as kt-kernel's own pick
  TETRAEDER_STAGE="$name" HOST_DISK_DEV="$HOST_DISK_DEV" ${variant:+env KT_KERNEL_CPU_VARIANT=$variant} \
    bash scripts/oom_engine.sh bash scripts/ktransformers_exit.sh "$model" "$threads" "$ram_bytes" "$date_dir/exit-$name-$stamp.json" deep 8>&-
  local r=$?
  balloon_post "$name" "$date_dir/exit-$name-$stamp.json"
  echo "[$(date +%T)] done $name rc=$r"
}

# llamacpp_cache [suffix]: llama.cpp's tuned expert cache with a CPU share of the misses (#30966, baseline build, ADR
# 0021 pairing), one llama-server run per share in CPU_SHARES at the builder's expert bytes (vram_bytes as the cache
# size). Stage llamacpp-cache; with suffix "repeat", stage llamacpp-cache-repeat for the second pass of the pairs; with
# suffix "dio", stage llamacpp-cache-dio: the same shares with --load-mode dio, the pair that shows whether mmap
# streams or thrashes in this regime (m1-open item 1); "dio-repeat" is the second pass of that pair (opt in via STAGES).
# Beyond-RAM pairing at the refreshed baseline (ADR 0095, node bench-moe-cache-fit-pair), all opt in via STAGES: plain
# llamacpp-cache is the hand-tuned arm on /opt/llama.cpp-baseline (b13489 or later); "fit" runs it with --moe-cache-fit
# (the picker chooses placement, cache, load mode, ubatch; one run, CPU_SHARES and the tuner's pick do not apply);
# "anchor" is the b12426 build at /opt/llama.cpp (the engine pin) with the same tuned arguments, the old cache the
# earlier ratios were measured against. Each has a "-repeat". The bar: docs/sessions.md, "Beyond-RAM pairing".
llamacpp_cache() {
  local name=llamacpp-cache${1:+-$1} s mode=${LOAD_MODE:-auto} shares=${CPU_SHARES:-0 0.5 0.9} tuned t0 rc_c extra=(env)
  [[ "${1:-}" == dio* ]] && mode=dio
  # variants: poll0 passes POLL=0 (sleeping ggml threads); fp8 passes KV_TYPE (the cache script's knob; set
  # LLAMACPP_FP8_KV_TYPE, default f8_e4m3, the type llama.cpp #28392 adds)
  case "${1:-}" in
    poll0* | dio-poll0*) extra+=(POLL=0) ;;
    fit*) extra+=(MOE_CACHE_FIT=1) ;;
    anchor*) extra+=(LLAMA_BASELINE_SERVER=/opt/llama.cpp/bin/llama-server) ;;
    # fp8 runs at poll 0 too: the tuned baseline of the point-1 verdict (20261113b, ADR 0045)
    fp8*) extra+=(KV_TYPE="${LLAMACPP_FP8_KV_TYPE:-f8_e4m3}" POLL=0) ;;
  esac
  want "$name" || return 0
  local mib=$((vram_bytes / 1048576))
  # Pairing: FP8 cache pairs with main-overlap-kvq8-slots (both spend the VRAM their smaller KV frees on experts);
  # F16 cache pairs with main-overlap. FP8 frees 1024 of 2048 B per token per layer (94 layers, 33024 positions).
  if [[ "${1:-}" == fp8* ]]; then
    mib=$(((vram_bytes + 94 * 33024 * 1024) / 1048576))
    echo "[$(date +%T)] $name: fp8 cache $mib MiB (vram_bytes $vram_bytes + freed KV)"
  fi
  # the tuner's pick from this session (stage moe-tune) replaces the session's shares and cache size
  tuned=$(python3 -I -c '
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    sys.exit()
if d.get("cpu_share") is not None and d.get("cache_mib"):
    print(d["cache_mib"], d["cpu_share"])' "$date_dir/moe-cache-tune/tune.json")
  # the picker's run has no share or size to give: one run, whatever the tuner found
  [[ "${1:-}" == fit* ]] && { tuned=""; shares=0; }
  if [ -n "$tuned" ]; then
    read -r mib shares <<< "$tuned"
    echo "[$(date +%T)] $name: tuner picked cache $mib MiB, cpu share $shares"
  fi
  ensure_disk
  for s in $shares; do
    stage_done "llamacpp-cache-s$s${1:+-$1}" && { echo "[$(date +%T)] skip $name s$s: result in $date_dir"; continue; }
    fits "$name" || continue
    echo "[$(date +%T)] start $name s$s: cache $mib MiB, load mode $mode"
    membw_probe "llamacpp-cache-s$s${1:+-$1}"
    balloon_pre
    t0=$SECONDS
    TETRAEDER_STAGE="llamacpp-cache-s$s${1:+-$1}" HOST_DISK_DEV="$HOST_DISK_DEV" LOAD_MODE=$mode "${extra[@]}" bash scripts/oom_engine.sh timeout -k 30 75m bash scripts/llamacpp_cache.sh "$model" "$threads" "$mib" "$s" 33024 "$prompt" \
      "$date_dir/exit-llamacpp-cache-s$s${1:+-$1}-$stamp.json" 8>&-
    rc_c=$?
    # a fit arm that did not load, was OOM-killed or timed out is a failed arm, never a pass (docs/sessions.md, Bar)
    [[ "${1:-}" == fit* ]] && python3 -I scripts/fit_failed.py "$date_dir/exit-llamacpp-cache-s$s${1:+-$1}-$stamp.json" "$rc_c"
    [ -s "$date_dir/exit-llamacpp-cache-s$s${1:+-$1}-$stamp.json" ] && record_stage_sec "$name" $((SECONDS - t0))
    balloon_post "llamacpp-cache-s$s${1:+-$1}" "$date_dir/exit-llamacpp-cache-s$s${1:+-$1}-$stamp.json"
    echo "[$(date +%T)] done $name s$s rc=$rc_c"
  done
}

# moe_tune: llama.cpp's cache tuner (#30966) on the 235B under this script's balloon, cache capped at the builder's
# VRAM slot bytes; llamacpp_cache then runs the tuner's pick ("as its tuner picks them", m1-open item 1)
moe_tune() {
  want moe-tune || return 0
  [ "${RESUME:-0}" = 1 ] && [ -s "$date_dir/moe-cache-tune/tune.json" ] && {
    echo "[$(date +%T)] skip moe-tune: result in $date_dir"
    return 0
  }
  echo "[$(date +%T)] start moe-tune: max $((vram_bytes / 1048576)) MiB"
  # CTX 8192: the tuner's first probe takes 10% of the expert bytes (13 GB on the 235B) whatever --max-mib says,
  # which with the f16 KV of 32K OOMs a 24 GB card (20261111c); its pick stays capped at MAX_MIB and runs at 32K
  balloon_pre
  GGUF="$model" MAX_MIB=$((vram_bytes / 1048576)) THREADS="$threads" TUNE_MIN="${TUNE_MIN:-40}" CTX="${TUNE_CTX:-8192}" RESULTS_DATE="$(basename "$date_dir")" bash scripts/oom_engine.sh bash scripts/moe_cache_tune.sh 8>&-
  local r=$?
  balloon_post moe-tune "$date_dir/moe-cache-tune/tune.json"
  echo "[$(date +%T)] done moe-tune rc=$r"
}

# disk_curve: the model disk's read rate by queue depth, idle and beside quota-1 spinning threads (ADR 0056; about 2
# min). The largest shard, random 1 MiB chunks through the I/O service, direct I/O. disk-curve-loaded-<stamp>.json
# is the session's nvme0 curve for the graph; its decode sampler check: `read_mb_s` at `disk_queue_depth_mean` of a
# builder stage should lie within 20% of the loaded curve at that depth (reported, not gated)
disk_curve() {
  want disk-curve || return 0
  echo "[$(date +%T)] start disk-curve"
  local shard load=$((threads > 1 ? threads - 1 : 1))
  shard=$(ls -S "$(dirname "$model")"/*.gguf | head -1)
  cargo build --release -p tetraeder-bench --bin tetraeder-bench || { echo "bench build failed"; return 0; }
  target/release/tetraeder-bench disk-curve --file "$shard" --seconds 4 --out "$date_dir/disk-curve-idle-$stamp.json" \
    || echo "disk-curve idle failed"
  target/release/tetraeder-bench disk-curve --file "$shard" --seconds 4 --load-threads "$load" \
    --out "$date_dir/disk-curve-loaded-$stamp.json" || echo "disk-curve loaded failed"
  local k
  for k in idle loaded; do
    [ -s "$date_dir/disk-curve-$k-$stamp.json" ] && TETRAEDER_STAGE=disk-curve \
      python3 scripts/engine_sample.py emit-curve "$date_dir/disk-curve-$k-$stamp.json" --kind $k
  done
  echo "[$(date +%T)] done disk-curve"
}

# anchors_builder_short: the builder anchors that fit (two on the 91 GB class) at pp512 tg32 and this session's builder stages (main, main-prefetch,
# ...), written as a planner fixture directory ledger-<session>/ (layout.json, candidates.json, <variant>.r1.json) that
# `tetraeder-plan ledger` reads like a fixture (ADR 0056). Opt in: STAGES names it, or ANCHORS_BUILDER_SHORT=1. About
# 8 to 12 min on the 235B: two to four runs of 2 min and the planner build (4 min the first time)
anchors_builder_short() {
  [[ " ${STAGES:-} " == *" anchors-builder-short "* || "${ANCHORS_BUILDER_SHORT:-0}" = 1 ]] || return 0
  want anchors-builder-short || return 0
  local session=${TETRAEDER_SESSION:-$stamp} d id kv free_mib saved=${STAGES:-} st saved_only=${ONLY:-}
  d="$date_dir/ledger-$session"
  mkdir -p "$d"
  echo "[$(date +%T)] start anchors-builder-short: $d"
  cargo build --release -p tetraeder -p tetraeder-planner --features tetraeder-ggml-sys/cuda \
    || { echo "planner build failed"; return 0; }
  free_mib=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  target/release/tetraeder plan layout "$model" --out "$d/layout.json" || return 0
  local stage_args=()
  while read -r st; do
    [ -n "$st" ] && stage_args+=(--stage "$st")
  done < <(python3 scripts/ledger_stages.py "$date_dir" main main-prefetch main-repeat main-iosvc main-overlap \
    main-overlap-d2 main-overlap-ram --copy-to "$d")
  target/release/tetraeder-plan ledger-dir --layout "$d/layout.json" --gpu-bytes $((free_mib * 1048576)) \
    --ram-bytes "$ram_bytes" --threads "$threads" --prompt 512 --gen 32 --model-key moe235 \
    --hf "Qwen/Qwen3-235B-A22B-GGUF:Q4_K_M" "${stage_args[@]}" --out "$d/candidates.json" || return 0
  while IFS=$'\t' read -r id kv; do
    [ -s "$d/$id.r1.json" ] && continue
    # exit_regime asks want() for its name: let the anchor runs through a STAGES filter
    STAGES="${saved:+$saved }ledger-$id"
    ONLY="ledger-$id"
    # shellcheck disable=SC2086  # kv is a KEY=VALUE list without spaces inside
    exit_regime "ledger-$id" 10 $kv && cp "$date_dir/exit-ledger-$id-$stamp.json" "$d/$id.r1.json"
  done < <(python3 scripts/ledger_stages.py --anchors "$d/candidates.json")
  STAGES=$saved
  ONLY=$saved_only
  echo "[$(date +%T)] done anchors-builder-short"
}

# llama_fit: the most layers' experts llama.cpp keeps on the GPU at ubatch 2048 and llama-bench's context for
# -p 2048 -n 32 -d 32768 (34848; at 33024 eight layers fit llama-server but not llama-bench) (scripts/llama_fit.sh); the
# builder then gets the same expert bytes as VRAM slots (from the smoke run's per-layer expert sizes), so both engines
# use the same VRAM for experts
llama_fit() {
  want llama-fit || return 0
  echo "[$(date +%T)] start llama-fit"
  local f="$date_dir/exit-llama-fit-$stamp.json"
  FIT_MAX="${FIT_MAX:-9}" bash scripts/llama_fit.sh "$model" "$threads" 2048 34848 "$f" || return 0
  local n
  n=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['layers'])" "$f") || return 0
  [ "$n" -ge 0 ] || return 0
  ot_fit=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['ot'])" "$f")
  if [ -z "${VRAM_SLOT_BYTES:-}" ] && [ "$n" -gt 0 ]; then
    vram_bytes=$(python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(sum(d['expert_bytes_per_layer'][:int(sys.argv[2])]) * int(sys.argv[3]))" "$(ls -t "$date_dir"/exit-smoke-*.json | head -1)" "$n" 128)
  fi
  echo "[$(date +%T)] done llama-fit: $n layers, -ot $ot_fit, builder vram slots $vram_bytes B"
}

# dispatch_floor: the CPU dispatch floor of a graph compute at the box's threads (ADR 0064; about 3 min with the build):
# the floor part of tests/cpu_bench.rs segment_overhead on a CPU-only scheduler, 1-node and 6-node graphs, spin gaps 0,
# 100 and 500 us, threads 1, n/2 and n, poll 0 and 50, pool pause on and off. Opt in through STAGES only; writes
# dispatch-floor-<stamp>.json (kickoff and barrier cost per configuration in "per_kickoff_and_barrier")
dispatch_floor() {
  [ -n "${STAGES:-}" ] || return 0
  want dispatch-floor || return 0
  echo "[$(date +%T)] start dispatch-floor: $threads threads"
  TETRAEDER_OVERHEAD_PARTS=floor TETRAEDER_OVERHEAD_THREADS="$threads" TETRAEDER_BENCH_OUT="$date_dir/dispatch-floor-$stamp.json" \
    timeout -k 30 10m cargo test --release -p tetraeder-model --features tetraeder-ggml-sys/cuda --test cpu_bench \
    -- --ignored --nocapture --exact segment_overhead 8>&-
  local r=$?
  echo "[$(date +%T)] done dispatch-floor rc=$r"
  return 0
}

run_stages() {
if [ $rc = 0 ]; then
  {
    # smoke gate: real header, the full KV (a VRAM OOM shows here), direct I/O, the backend split, memory
    exit_regime smoke 20 TETRAEDER_EXIT_PREFILL=8 TETRAEDER_EXIT_UBATCH=8 TETRAEDER_EXIT_DECODE=2 \
      TETRAEDER_EXIT_CTX=33024 TETRAEDER_EXIT_OP_OFFLOAD=1 || rc=22
    # the smoke summary prints with the smoke stage only
    if [ -z "${ONLY:-}" ] || [ "$ONLY" = smoke ]; then
    python3 - "$date_dir/exit-smoke-$stamp.json" << 'EOF'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as e:
    sys.exit(f"smoke json: {e}")
print("smoke:", {k: d.get(k) for k in ("io_backend", "slot_bytes_all_layers", "options")})
for r in d.get("runs") or []:
    print("  run:", {k: r.get(k) for k in ("max_splits", "rss_bytes", "peak_rss_bytes", "decode_tok_s")})
    for m in r.get("memory") or []:
        print("  memory:", m)
EOF
    fi
    if [ $rc = 0 ]; then
      disk_curve
      dispatch_floor
      llama_fit
      # ubatch 2048: a pair group passes one row per (token, expert) pair to CUDA's mul_mat_id, whose id helper
      # needs 4 B of shared memory per row (about 25k rows on Ampere); ubatch 4096 at top-8 is 32k (abort, 2026-11-02)
      deep=(TETRAEDER_EXIT_PREFILL=32768 TETRAEDER_EXIT_UBATCH=2048 TETRAEDER_EXIT_DECODE=64 TETRAEDER_EXIT_CTX=33024
        TETRAEDER_EXIT_OP_OFFLOAD=1)
      # logit drift against libllama at 2K (ADR 0045): prefetch off and on, a smaller RAM tier, CUDA fusion off
      short=(TETRAEDER_EXIT_PREFILL=2048 TETRAEDER_EXIT_UBATCH=2048 TETRAEDER_EXIT_DECODE=8 TETRAEDER_EXIT_CTX=4096
        TETRAEDER_EXIT_OP_OFFLOAD=1)
      exit_regime drift-ref 15 "${short[@]}" TETRAEDER_EXIT_ENGINE=libllama TETRAEDER_EXIT_REF_OT="$ot_fit"
      exit_regime drift-off 15 "${short[@]}" TETRAEDER_EXIT_PREFETCH=0
      exit_regime drift-on 15 "${short[@]}" TETRAEDER_EXIT_PREFETCH=1
      exit_regime drift-small 15 "${short[@]}" TETRAEDER_EXIT_PREFETCH=0 TETRAEDER_EXIT_RAM_SLOT_BYTES=30000000000
      exit_regime drift-nooffload 15 "${short[@]}" TETRAEDER_EXIT_PREFETCH=0 TETRAEDER_EXIT_OP_OFFLOAD=0
      exit_regime drift-nooffload-on 15 "${short[@]}" TETRAEDER_EXIT_PREFETCH=1 TETRAEDER_EXIT_OP_OFFLOAD=0
      # the RAM groups on the CPU (exact over slot counts on the synthetic fixtures) with the smaller RAM tier: equal
      # to drift-nooffload unless an expert's bytes depend on the slot count
      exit_regime drift-nooffload-small 15 "${short[@]}" TETRAEDER_EXIT_PREFETCH=0 TETRAEDER_EXIT_OP_OFFLOAD=0         TETRAEDER_EXIT_RAM_SLOT_BYTES=30000000000
      exit_regime drift-nofuse 15 "${short[@]}" TETRAEDER_EXIT_PREFETCH=0 GGML_CUDA_DISABLE_FUSION=1
      # libllama's own sensitivity to how the same tokens are batched: the yardstick for the builder's drift
      exit_regime drift-ref-ub512 15 "${short[@]}" TETRAEDER_EXIT_UBATCH=512 TETRAEDER_EXIT_ENGINE=libllama         TETRAEDER_EXIT_REF_OT="$ot_fit"
      exit_regime drift-ref-nofuse 15 "${short[@]}" TETRAEDER_EXIT_ENGINE=libllama TETRAEDER_EXIT_REF_OT="$ot_fit"         GGML_CUDA_DISABLE_FUSION=1
      # prefetch off and on (ADR 0038), paired
      exit_regime main 60 "${deep[@]}" TETRAEDER_EXIT_PREFETCH=0 || rc=23
      exit_regime main-prefetch 60 "${deep[@]}" TETRAEDER_EXIT_PREFETCH=1 || rc=26
      # Low-bit KV (ADR 0050 b), paired with `main-prefetch` right before: the same VRAM slot bytes, then the slot
      # bytes raised by the freed KV (94 layers x 33024 positions x the per-token bytes saved; F16/F16 is 2048 B,
      # Q8_0/Q8_0 1088 B, Q8_0/Q4_0 832 B at n_embd_kv 512)
      exit_regime kv-q8 60 "${deep[@]}" TETRAEDER_EXIT_PREFETCH=1 TETRAEDER_EXIT_KV=q8_0 || rc=29
      exit_regime kv-q8-slots 60 "${deep[@]}" TETRAEDER_EXIT_PREFETCH=1 TETRAEDER_EXIT_KV=q8_0         TETRAEDER_EXIT_VRAM_SLOT_BYTES=$((vram_bytes + $(kv_free 1088))) || rc=29
      exit_regime kv-q8q4 60 "${deep[@]}" TETRAEDER_EXIT_PREFETCH=1 TETRAEDER_EXIT_KV=q8_0/q4_0 || rc=29
      exit_regime kv-q8q4-slots 60 "${deep[@]}" TETRAEDER_EXIT_PREFETCH=1 TETRAEDER_EXIT_KV=q8_0/q4_0         TETRAEDER_EXIT_VRAM_SLOT_BYTES=$((vram_bytes + $(kv_free 832))) || rc=29
      # ADR 0054, paired with main-prefetch on the same box: the persistent I/O service alone, with experts computed
      # in arrival order, at prefetch depth 2, and with the RAM tier sized to the container (4 GB reserve instead of 8)
      exit_regime main-iosvc 60 "${deep[@]}" TETRAEDER_EXIT_PREFETCH=1 TETRAEDER_EXIT_IO_SERVICE=1 || rc=30
      exit_regime main-overlap 60 "${deep[@]}" TETRAEDER_EXIT_PREFETCH=1 TETRAEDER_EXIT_IO_SERVICE=1 TETRAEDER_EXIT_OVERLAP=1 || rc=30
      exit_regime main-overlap-d2 60 "${deep[@]}" TETRAEDER_EXIT_PREFETCH=1 TETRAEDER_EXIT_PREFETCH_DEPTH=2 TETRAEDER_EXIT_IO_SERVICE=1 TETRAEDER_EXIT_OVERLAP=1 || rc=30
      exit_regime main-overlap-ram 60 "${deep[@]}" TETRAEDER_EXIT_PREFETCH=1 TETRAEDER_EXIT_IO_SERVICE=1 TETRAEDER_EXIT_OVERLAP=1 TETRAEDER_EXIT_RAM_SLOT_BYTES=$((mem - 4000000000)) || rc=30
      # Hidden share levers (ADR 0054), each paired with main-overlap: misses submitted before the next layers'
      # prefetch; fewer workers, so deadline order applies (the disk curve is flat from depth 4); idle ggml threads
      # that sleep instead of spinning while the main thread waits for a read. Opt in: only when STAGES names them
      # (about 10 min each), never in a full run
      if [ -n "${STAGES:-}" ]; then
        # The GPU-group probe (ADR 0050 stage 2, ADR 0095 box brief): main-prefetch with the GPU expert group timed
        # (slower, logits unchanged). Its tok/s is not a result and pairs with nothing; read gpu_group_ms and
        # gpu_group_pair_share in the step profile. Own JSON, so it never stands in for main-prefetch.
        exit_regime main-prefetch-gpugroup 25 "${deep[@]}" TETRAEDER_EXIT_PREFETCH=1 TETRAEDER_EXIT_TIME_GPU_GROUP=1 || rc=26
        ovl=(TETRAEDER_EXIT_PREFETCH=1 TETRAEDER_EXIT_IO_SERVICE=1 TETRAEDER_EXIT_OVERLAP=1)
        exit_regime main-overlap-uf 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_URGENT_FIRST=1 || rc=30
        exit_regime main-overlap-w4 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_IO_WORKERS=4 || rc=30
        exit_regime main-overlap-uf-w4 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_URGENT_FIRST=1 TETRAEDER_EXIT_IO_WORKERS=4 || rc=30
        exit_regime main-overlap-w8 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_IO_WORKERS=8 || rc=30
        exit_regime main-overlap-poll0 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_CPU_POLL=0 || rc=30
        # ggml's default polling, explicit: since ADR 0061 main-overlap polls at 0 on a quota box, so this is its pair
        exit_regime main-overlap-poll50 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_CPU_POLL=50 || rc=30
        exit_regime main-overlap-poll50-repeat 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_CPU_POLL=50 || rc=30
        # Diagnostic arms for point 3 (ADR 0045 13o), not paired against a baseline: the iqk AVX-512 kernels off
        # (patch 0002 reads GGML_CPU_IQK_MM), and the free VRAM filled with expert slots (13o used 22 of 48 GB;
        # free VRAM minus a reserve, scripts/vramfill.sh; VRAMFILL_EXTRA bytes on top of the KT-matched slots overrides)
        exit_regime main-overlap-noiqk 60 "${deep[@]}" "${ovl[@]}" GGML_CPU_IQK_MM=0 || rc=30
        vramfill_bytes=$(vramfill_from_smi "$vram_bytes")
        echo "[$(date +%T)] vramfill slots $vramfill_bytes B"
        exit_regime main-overlap-vramfill 60 "${deep[@]}" "${ovl[@]}" \
          TETRAEDER_EXIT_VRAM_SLOT_BYTES=$vramfill_bytes || rc=30
        exit_regime main-overlap-vramfill-repeat 60 "${deep[@]}" "${ovl[@]}"           TETRAEDER_EXIT_VRAM_SLOT_BYTES=$vramfill_bytes || rc=30
        exit_regime main-overlap-vramfill-poll50 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_CPU_POLL=50           TETRAEDER_EXIT_VRAM_SLOT_BYTES=$vramfill_bytes || rc=30
        exit_regime main-overlap-vramfill-poll50-repeat 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_CPU_POLL=50           TETRAEDER_EXIT_VRAM_SLOT_BYTES=$vramfill_bytes || rc=30
        # vramfill slots with the hot set rebuilt from the whole prefill, at the default poll
        exit_regime main-overlap-vramfill-hot 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_REFRESH_HOT=1           TETRAEDER_EXIT_VRAM_SLOT_BYTES=$vramfill_bytes || rc=30
        exit_regime main-overlap-vramfill-hot-repeat 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_REFRESH_HOT=1           TETRAEDER_EXIT_VRAM_SLOT_BYTES=$vramfill_bytes || rc=30
        # Q8_0 KV with the freed VRAM spent on expert slots: the builder's counterpart of llamacpp-cache-fp8
        exit_regime main-overlap-kvq8-slots 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_KV=q8_0           TETRAEDER_EXIT_VRAM_SLOT_BYTES=$((vram_bytes + $(kv_free 1088))) || rc=30
        exit_regime main-overlap-kvq8-slots-repeat 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_KV=q8_0           TETRAEDER_EXIT_VRAM_SLOT_BYTES=$((vram_bytes + $(kv_free 1088))) || rc=30
        # Polling at 50 with the pool paused while the main thread waits, and the RAM tier by access frequency (the
        # engine switches land on other branches; the variables are ignored until then). Each has a repeat
        exit_regime main-overlap-pause50 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_CPU_POLL=50 TETRAEDER_EXIT_POOL_PAUSE=1 || rc=30
        exit_regime main-overlap-pause50-repeat 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_CPU_POLL=50 TETRAEDER_EXIT_POOL_PAUSE=1 || rc=30
        exit_regime main-overlap-ramfreq 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_RAM_POLICY=freq:0.5 || rc=30
        exit_regime main-overlap-ramfreq-repeat 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_RAM_POLICY=freq:0.5 || rc=30
        exit_regime main-overlap-poll0-repeat 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_CPU_POLL=0 || rc=30
        # four threads fewer than the quota (min 1): leaves cores to the I/O workers; the repeat is the second pass
        tq4=$((threads > 4 ? threads - 4 : 1))
        exit_regime main-overlap-tq4 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_THREADS="$tq4" || rc=30
        exit_regime main-overlap-tq4-repeat 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_THREADS="$tq4" || rc=30
        # Huge pages on the RAM tier (ADR 0035 addendum), paired with main-overlap; the repeat is the second pass
        exit_regime main-overlap-thp 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_RAM_HUGEPAGES=1 || rc=30
        exit_regime main-overlap-thp-repeat 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_RAM_HUGEPAGES=1 || rc=30
        # Adaptive compute tier (ADR 0059), paired with main-overlap: decode uploads a share of the CPU misses into
        # VRAM slots (LRU seeded by the hot set); the repeat is the second pass of the pair. Other shares via VARIANTS
        exit_regime main-overlap-adapt 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_ADMIT_SHARE=0.1 || rc=30
        exit_regime main-overlap-adapt-repeat 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_ADMIT_SHARE=0.1 || rc=30
        # poll0 combined with the other levers (m1-open item 1): huge pages; the hot set rebuilt from the whole
        # prefill (replay: VRAM share 0.253 against 0.178, no upload cost); a 0.05 admit share. Each has a repeat
        exit_regime main-overlap-poll0-thp 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_CPU_POLL=0 TETRAEDER_EXIT_RAM_HUGEPAGES=1 || rc=30
        exit_regime main-overlap-poll0-thp-repeat 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_CPU_POLL=0 TETRAEDER_EXIT_RAM_HUGEPAGES=1 || rc=30
        exit_regime main-overlap-poll0-hot 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_CPU_POLL=0 TETRAEDER_EXIT_REFRESH_HOT=1 || rc=30
        exit_regime main-overlap-poll0-hot-repeat 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_CPU_POLL=0 TETRAEDER_EXIT_REFRESH_HOT=1 || rc=30
        exit_regime main-overlap-poll0-adapt 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_CPU_POLL=0 TETRAEDER_EXIT_ADMIT_SHARE=0.05 || rc=30
        exit_regime main-overlap-poll0-adapt-repeat 60 "${deep[@]}" "${ovl[@]}" TETRAEDER_EXIT_CPU_POLL=0 TETRAEDER_EXIT_ADMIT_SHARE=0.05 || rc=30
        # One prefill, a KV snapshot and the lever arms (main-overlap auto, poll50, pause50, ramfreq, thp) interleaved
        # for 3 rounds in one process (docs/sessions.md, B1b); results exit-<arm>-r<k>-<stamp>.json
        levers_snap "${deep[@]}" "${ovl[@]}" || rc=30
      fi
      # the same on random token ids, the pair of llama-bench (random ids route differently from text)
      exit_regime main-prefetch-random 60 "${deep[@]}" TETRAEDER_EXIT_PREFETCH=1 RANDOM_PROMPT=1 || rc=26
      # routing trace for the RAM-tier replay (ADR 0050 (c)): the prefetch levers of ADR 0038 (depth 2, so the trace
      # carries both predictions), 256 decode tokens on the frozen prompt; then the replay on the box. The trace (tens
      # of MB) stays in runs/vast/ on the box; only the replay JSON goes to bench/results/<date>/replay-235b.json.
      # ADR 0050 (c) addendum 2026-11-14: 16-token decode windows in the run (to compare with the replay's), the RAM
      # policies across layers at 83 GB (77 slots) and 128 GB (96) into replay-235b-ram.json, and a zstd copy of the
      # trace in the results dir (fetched with it, git-ignored; keep it in the main checkout's runs/traces/)
      if want trace; then
        trace="$PWD/runs/vast/routing-235b-$stamp.trace"
        exit_regime trace 90 "${deep[@]}" TETRAEDER_EXIT_DECODE=256 TETRAEDER_EXIT_DECODE_WINDOWS=16 TETRAEDER_EXIT_PREFETCH=1 TETRAEDER_EXIT_PREFETCH_DEPTH=2           TETRAEDER_EXIT_ROUTING_OUT="$trace" || rc=29
        # the copy first, so a cut replay cannot lose the trace again
        if [ -s "$trace" ]; then
          zstd -q -f -T2 -10 "$trace" -o "$date_dir/$(basename "$trace").zst" || rc=29
        fi
        cargo run --release -p tetraeder-bench --bin tetraeder-bench -- replay --trace "$trace"           --vram 10,12,13 --ram 48,64,77,79,81,83,96,110 --vram-policy static,prefill,lru,lru:0.5,freq --out "$date_dir/replay-235b.json" || rc=29
        cargo run --release -p tetraeder-bench --bin tetraeder-bench -- replay --trace "$trace" --vram 10 --ram 77,96           --policies lru,freq:0.5,glru,gfreq:0.5,gfreq:1,belady,gbelady --decode-window 16 --out "$date_dir/replay-235b-ram.json" || rc=29
      fi
      # VARIANTS: extra builder runs at the same depth, "name:ENV=V,ENV=V name2:..." (stage names exit-<name>)
      for v in ${VARIANTS:-}; do
        IFS=',' read -ra extra <<< "${v#*:}"
        exit_regime "${v%%:*}" 60 "${deep[@]}" "${extra[@]}" || rc=27
      done
      # KL acceptance of the KV formats on Qwen3-30B-A3B Q4_K_M (scripts/kv_quality.sh fetches it if missing)
      if want kv-quality; then
        echo "[$(date +%T)] start kv-quality"
        bash scripts/kv_quality.sh "$date_dir/kv-quality-$stamp.json" 8>&- || rc=29
        echo "[$(date +%T)] done kv-quality"
      fi
      # llama.cpp on the same prompt tokens through libllama (exit_regime's reference engine): logit parity of the
      # builder at 32K (greedy, first-token top-10, margins) and the tuned -ot baseline on real text
      exit_regime reference 60 "${deep[@]}" TETRAEDER_EXIT_ENGINE=libllama TETRAEDER_EXIT_REF_OT="$ot_fit" || rc=28
      # The verdict: KTransformers and llama.cpp's expert cache (mmap, then dio: does mmap stream or thrash) after the
      # builder; then the builder and KTransformers again, a second pair for the noise band; the diagnosis stages
      # (KT on AVX2) and the cache repeat last, so a deadline cuts them first
      moe_tune
      ktransformers
      llamacpp_cache
      llamacpp_cache dio
      exit_regime main-repeat 60 "${deep[@]}" TETRAEDER_EXIT_PREFETCH=1 || rc=26
      exit_regime main-overlap-repeat 60 "${deep[@]}" TETRAEDER_EXIT_PREFETCH=1 TETRAEDER_EXIT_IO_SERVICE=1 TETRAEDER_EXIT_OVERLAP=1 || rc=30
      ktransformers repeat
      ktransformers avx2
      # opt-in: kt-kernel forced to avx512 (on Sapphire Rapids its own pick is amx, 20261113d), with its repeat
      for _v in avx512 avx512-repeat; do
        [[ " ${STAGES:-} " == *" ktransformers-$_v "* ]] && ktransformers "$_v"
      done
      llamacpp_cache repeat
      # the second pass of the dio pair, only when STAGES names it
      [[ " ${STAGES:-} " == *" llamacpp-cache-dio-repeat "* ]] && llamacpp_cache dio-repeat
      # opt-in cache variants: sleeping ggml threads, low-bit KV (see llamacpp_cache); each with its repeat
      for _v in poll0 poll0-repeat dio-poll0 dio-poll0-repeat fp8 fp8-repeat fit fit-repeat anchor anchor-repeat; do
        [[ " ${STAGES:-} " == *" llamacpp-cache-$_v "* ]] && llamacpp_cache "$_v"
      done
      # the ledger's view of this session: the anchors at pp512 tg32 and the builder stages above (ADR 0056)
      anchors_builder_short
      # llama-bench, tuned -ot (random tokens; llama-bench takes ',' as alternative configs, so overrides in one config
      # are joined with ';'), then ik_llama.cpp with the same overrides (it was OOM-killed at 128 GB with mmap)
      baseline "$bench" exit-llama-ot-fit-d32k 40 -ub 2048 -p 2048 -n 32 -d 32768 -ot "$ot_fit"
      # (ik's llama-bench has no -d: -gp 32768,32 is decode after a 32K prompt)
      # (and its -ot takes ',' between overrides)
      baseline "$ik_bench" exit-ik-ot-fit-d32k 40 -ub 2048 -p 2048 -n 0 -gp 32768,32 -ot "${ot_fit//;/,}"
      # other tracks' stages (speculative decoding) go here
      # Colibri last; 32K deep is out of reach (2046 tokens took 895 s), so only the short profile by default
      colibri short
      [ -n "${STAGES:-}" ] && colibri deep
    fi
  } >> "$log" 2>&1
fi
}
# the collector for every stage alike (ADR 0060); without it the run goes on with the sampler's JSONL alone
unset TETRAEDER_HOST_OTLP
if [ $rc = 0 ] && [ "${OTEL_COLLECTOR:-1}" = 1 ]; then
  if bash scripts/otelcol_box.sh start "$PWD/runs/vast/otel/$(date +%Y%m%d)-$stamp" >> "$log" 2>&1 8>&-; then
    export TETRAEDER_HOST_OTLP=http://127.0.0.1:4318
  fi
fi
if [ -n "$order" ]; then
  for ONLY in $order; do run_stages; done
  ONLY=
else
  run_stages
fi
# stop before DONE so the files are complete when fetch packs them, then derive host_otlp from all of this box's files
if [ -n "${TETRAEDER_HOST_OTLP:-}" ]; then
  {
    bash scripts/otelcol_box.sh stop 8>&-
    bash scripts/otelcol_box.sh compress 8>&-
    python3 scripts/engine_sample.py otlp-merge --otel-dir runs/vast/otel --results "$date_dir" || echo "otlp-merge failed"
  } >> "$log" 2>&1
fi
# the fetch takes $date_dir: copy this run's otel (.zst), samples and server logs in, the log last (20261113b and c
# lost them otherwise and the drivers copied them by hand)
mkdir -p "$date_dir/otel" "$date_dir/samples" "$date_dir/llamacpp_cache"
cp -p runs/vast/otel/*"$stamp"*/*.zst "$date_dir/otel/" 2> /dev/null
cp -p runs/vast/samples-*"$stamp"*.jsonl "$date_dir/samples/" 2> /dev/null
cp -p runs/vast/llamacpp_cache/*"$stamp"* "$date_dir/llamacpp_cache/" 2> /dev/null
touch "$date_dir/DONE"
echo "EXIT_RUN_DONE rc=$rc" >> "$log"
cp -p "$log" "$date_dir/exit_run.log" 2> /dev/null
# the exit status is the session's, not sccache's (stop fails when no server runs: rc=2 on box 60072027)
command -v sccache > /dev/null 2>&1 && timeout 30 sccache --stop-server > /dev/null 2>&1
exit 0
