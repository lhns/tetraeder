#!/usr/bin/env bash
# Phase 6 exit, Case S (ADR 0091, answers 6 to 8, ADR 0092 rerun rules): Qwen3-235B-A22B Q4_K_M on two boxes (one RTX 3090 each, a
# 64 GB RAM budget by balloon), one segment per node, pp2048 and tg128 within 15% of a prediction frozen before the first judged run.
# Runs on the DRIVER machine and works on the boxes through `taxameter ssh --id`; the calibration is scripts/sc_box.sh on each box
# (its stages, with its gates), the verdict is scripts/phase6_exit_s_summary.py. No Rust, no cargo locally.
#
# Two invocations, with a commit between them (the frozen prediction goes to git before any judged run):
#   STAGES="gates setup dryrun budget plan linkgate fetch calib predict" bash scripts/phase6_exit_s.sh   ... commit predictions/, link/, plans/, calib/
#   FROZEN_SHA=<FROZEN.sha256> STAGES="judged aalast linkend summary" bash scripts/phase6_exit_s.sh
# Stages:
#   gates     both boxes, before any download: power, idle, one NUMA node, co-tenant by engine_sample.py (both boxes at once). A miss ends the session
#   bulk      the bulk screen right after the gates (ADR 0091 History 2026-11-26): 64 MiB each way over raw TCP between the boxes, three repeats of each
#             direction interleaved (scripts/phase6_bulk.py); fails a pair whose bulk rate would move the frozen prediction by more than 0.08 at that
#             rate's spread (link/bulk.json; the threshold and its derivation are in that script's header and in the ADR). The fetch refuses without it
#   setup     build on both boxes, then certificates (they need the binary), cluster.toml after create, the node daemons. No
#             download yet (`create` went through scripts/sc_offers.sh: real --download-gb 150, disk_gb 230, --ports 7000)
#   dryrun    MANDATORY before `fetch` (the driver refuses the download without it, on both boxes): EVERY stage of the judged flow below (budget, plan,
#             link gate with a short gap, fetch and model-id install of the tiny model, the RAM budget measured again and the pick checked again,
#             calibration, `predict --cluster --judged` with the freeze and the hashes, judged rounds with the early A/A, the A/A last, the link end
#             probe, the summary) on a tiny sharded MoE with the real binaries, on the boxes themselves, in a work dir of its own (/root/p6-dry,
#             wiped after, pass or fail), before the balloon is held. Its summary is the real one, run on the tiny session (session.json `tiny`):
#             no verdict, every rule that applies must hold. Writes dryrun.json (see below)
#   budget    per node, sc_box.sh `env balloon`: the RAM budget under EMULATE_RAM_GB is measured before anything is profiled (ADR 0092
#             section 4). No model is needed: the disk curve and the model's layout come after the fetch, in calib
#   plan      the layout is the committed one (GATE_LAYOUT, default bench/results/segment-confirm-20261125b/layout.json), a link probe
#             (link/probe-plan.json) and `cluster profile --ram-budget` (each node's measured RAM budget on its CPU; discovery names the
#             models volume `nvme0`), then `tetraeder-plan candidates --cluster --covering`: the analytic pick among plans that compute on
#             both nodes and whose every segment is covering (VRAM plus RAM slots hold all experts of its layers, within the measured
#             budgets and 24 GiB). A plan on one node or a non-covering plan is never a candidate (ADR 0091 History 2026-11-25). No such
#             candidate, or a pick whose stages do not partition the layers, aborts here, before any download. Each node's V and R are the
#             pick's (plans/slots.txt): the anchors run them, the workers run them, the summary checks both. The anchors also run the pick's
#             micro-batch (plans/anchor-step.txt: ubatch x micro-batches of the judged plan cut as the pipeline cuts a step), not the whole
#             prompt as one batch (ADR 0091 History 2026-11-26); the summary rule anchors_step_<node> checks it from the anchors' own files
#   linkgate  the link gate BEFORE the download (advisor, delegated by the owner, 2026-11-25): two full probes (frames to 64 MiB, no
#             --max-bytes) at least 10 minutes apart (LINK_GATE_WAIT_S, never below 600 on a box); the judged pick itself
#             (plans/judged-plan.toml) priced on the plan's graph with both nodes' compute rates taken from the committed fitted graph of
#             segment-confirm-20261125b (GATE_FITTED, not discovered priors; 2026-11-26) and each probe's link curves swapped in.
#             Pp or tg moving by more than 0.08, or probes less than 600 s apart, aborts the pair: destroy both boxes, nothing was
#             downloaded. Files link/probe-gate{1,2}.json, link/gate-times.json, link/gate/
#   fetch     refuses unless the dry run, the bulk screen and the link gate passed, and unless the older box has the time for the stages left
#             (scripts/phase6_clock.py, the 3 h cap; the estimate it uses is in its header). The balloon is released on both boxes, the 142 GB model downloads without
#             it (REQUIRE_ONE_NUMA=1), then `tetraeder cluster model-id --install` on each box (the id of the five shards; detached, it
#             hashes them), the two ids compared; the balloon goes back, each node's RAM budget is measured again (env/<n>/env.json; the
#             plan's reading stays in env-plan.json), the covering pick is made again on those budgets and must be the judged plan, else
#             the session aborts before the freeze (plans/repick.json). Calibration then runs on the new budget (ADR 0091 History 2026-11-26)
#   calib     the disk curve (`sc_box.sh disk`: layout of the model, NVMe curve, graph seeded with the budget measured after the install; the
#             model's own layout compared with the committed one the plan was made on, a difference aborts), the start
#             link probe (link/probe-start.json, swapped into the plan's graph as link/hw.json), the whole-model trace on the leader
#             (routing trace, and the hidden rows entering the cut), the trace and the rows to node b, anchors of each node's own segment
#             truncated to a quarter and a half (real hidden rows; layer 0 takes tokens), two rounds, with the pick's slots, the fit
#             (band limit 0.10, refused above)
#   (dryrun)  the whole of the above and the judged round on a tiny sharded MoE (tests/fixtures), with the real binaries, before the download, on
#             the boxes themselves (RESULTS_NAME of its own, its own P6 work dir); see below. Its pass is dryrun.json in this session's results
#   predict   the fitted node graphs merged into the cluster graph (`tetraeder cluster merge`, on node a), `tetraeder-plan predict --cluster --judged` (routing trace only),
#             SHA256SUMS and FROZEN.sha256 of everything it used; refuses on any failed pre-freeze rule. Then, report only (never blocks, skipped when
#             the clock is short): the routing trace of a second prompt is recorded (phase6_report_box.sh second-trace), after the freeze is written and
#             before any judged run, kept out of SHA256SUMS (predictions/second-trace.json names it); it is priced after the summary
#   judged    refuses unless FROZEN_SHA equals the frozen hash and every frozen file matches; rounds of the judged plan until three
#             are clean or eight have run (unclean rounds are rerun on the same prediction, all reported); the early A/A after round
#             2 aborts the session outside 0.08 on T
#   aalast    the A/A last: the judged plan once more, the last run of the session
#   linkend   the end probe; the frozen judged plan is priced again with its link curves and nothing else changed
#             (predictions/predict-cluster-end.json). The link rule (advisor, delegated by the owner, 2026-11-25): predicted pp and
#             tg each move by at most 0.08, else the session is not clean; the verdict must hold against the frozen and the end-priced
#             prediction. The link is also probed before every judged round (link/probe-<round>.json); raw points are reported only
#   summary   session.json and the verdict
#   report    after the summary, report only, never blocks the verdict, skipped when the clock is short: the daemons are stopped, the second prompt's
#             prediction is priced from its trace (predictions/predict-cluster-p2.json; SECOND_PREDICT_CMD replaces it, node a, writes $PRED_OUT) and
#             the single-node streamed reference of the same budget runs (reference/r1.json; REFERENCE_CMD replaces it, node a, env ROUND_FILE);
#             the summary is written again with them. The exit status of the session stays the verdict's
# THE JUDGED ROUND is `tetraeder cluster judged-round` (ADR 0091, 0092 owner answer 1), run once on node a with the head's key: it assigns the
# plan's segments to both daemons, runs the warm request, then a timed pp2048 and tg128 request that computes every prompt token (the
# prompt is the frozen one, read from the hidden-row dump), with each segment's counters read from its worker, and writes on node a
# ROUND_DIR/cluster.json ({"runs": [{prefill_tok_s, decode_tok_s, prompt: {tokens, fnv1a64}, ...}]}) and ROUND_DIR/seg-<node>.json
# (exit_regime shape: warm, prefill_io, decode_layers, the segment's own rates and times). The slot counts are the plan's own
# (`expert_cache` of the segment plan the worker reads). This script adds what only a box knows: seg-<node>.gpu.txt (the `before:` and
# `after:` nvidia-smi lines of sc_box.sh run_one) and balloon_ok and cotenant_ok in each seg file.
#
# Env: LINK_GATE_WAIT_S (600), GATE_LAYOUT, GATE_FITTED (the node fit the link gate prices on), RESULTS_NAME (required), ID_A, ID_B, T_CREATED_A, T_CREATED_B, STAGES, FROZEN_SHA, REFERENCE_CMD and SECOND_PREDICT_CMD (report stage), BULK_REPEATS (3) and BULK_MIB (64), RESULTS_ROOT,
# A1_LAYERS and A2_LAYERS (11 and 23 layers after a span's first), MAX_ROUNDS (8), EMULATE_RAM_GB (64), SPANS (dry runs only: "a 0..47,b 47..94"
# instead of the pick's). The slots of the anchors and of the workers are the pick's own, per node (plans/slots.txt): there is no global V and R.
# TINY=1: the tiny sharded MoE of tests/fixtures (8 layers cut 4 and 4, a pinned plan, 4 + 8 slots over 8 experts, a 64-token prompt and 16 generated)
# instead of the 235B, with the real binaries; the `dryrun` stage is this on the boxes (DRYRUN_NAME, DRYRUN_STAGES, DRYRUN_GATE_WAIT_S, 20 s), before the
# download and before `budget`, in the work dir /root/p6-dry: every stage of the judged flow, the freeze included, ending in the real summary run on
# a session marked `tiny` (no verdict; its numeric bands are wide; the rules about the 235B session are n/a). Only what the tiny model cannot be: the
# 142 GB download (the tiny model is split in three shards), the balloon, the planner's pick (the pinned plan stands in) and the bulk and clock gates.
# LOOPBACK=1: the same dry run on this machine: both "boxes" are directories and processes here, the REAL binaries (TETRAEDER_BIN, default
# target/debug, with tetraeder-plan and tetraeder-bench beside it), no GPU (sc_box.sh with SC_CPU=1), no balloon (the budget is read by the real
# balloon_guard.py from a made-up cgroup directory), a made-up throttle record and a committed two-3090 cluster graph (phase6_tiny_graph.py) in place of
# the one `cluster profile` finds, which has no GPU on a runner; timing numbers prove the wiring, not the model. CI runs it with the stages
# "gates bulk setup budget plan linkgate fetch calib predict judged aalast linkend summary".
# LOOPBACK=fake: the dry run with the stand-in tools of scripts/phase6_loopback.py (LB_SCENARIO breaks one rule on purpose); no GPU.
cd "$(dirname "$0")/.." || exit 1
repo=$(pwd -W 2> /dev/null || pwd) # a Windows driver needs C:/ paths for python3
export MSYS_NO_PATHCONV=1
LOOPBACK="${LOOPBACK:-0}"
lb_fake=0
[ "$LOOPBACK" = fake ] && { LOOPBACK=1; lb_fake=1; }
TINY="${TINY:-0}" # the tiny sharded MoE of tests/fixtures instead of the 235B (the dry run); the real loopback is always tiny
GPU_CAP_GIB="${GPU_CAP_GIB:-24}" # every GPU is planned against 24 GiB (ADR 0091 answer 9, ADR 0092 owner answer 5); cluster profile and merge record it in hw.notes
[ "$LOOPBACK" = 1 ] && [ "$lb_fake" = 0 ] && TINY=1
say() { echo "[$(date +%T)] $*"; }
die() { say "FATAL: $*"; exit 1; }
name="${RESULTS_NAME:?set RESULTS_NAME}"
out="${RESULTS_ROOT:-$repo/bench/results}/$name"
stages="${STAGES:-gates bulk setup dryrun budget plan linkgate fetch calib predict}"
spans="${SPANS:-}" # the pick's, from plans/spans.txt, once the plan stage has run
a1_layers="${A1_LAYERS:-11}" a2_layers="${A2_LAYERS:-23}"
sc_rel="../tetraeder/runs/sc" # sc_box.sh's run dir, relative to a box's P6 dir
s_ctx="${S_CTX:-4096}"
ptok=2048 pgen=128 # the judged workload; the tiny model's is 64 and 16
aa_band=() # the A/A band of sc_gates.py aa: the default 0.08, except in a dry run on the tiny model, where no number is read against a band
if [ "$TINY" = 1 ]; then
  ptok=64 pgen=16
  aa_band=(--band 1000000)
fi
if [ "$LOOPBACK" = 1 ]; then
  lb="${LB_DIR:-$repo/runs/phase6-loopback-s}"
  port_a="${LB_PORT_A:-17401}" port_b="${LB_PORT_B:-17402}" head_port="${LB_HEAD_PORT:-18480}" poll_s=0.1 wait_step=0.5
  gate_wait="${LINK_GATE_WAIT_S:-2}"
  export P6_MIN_GAP_S=1 # the summary's 600 s between the gate probes, shortened for the dry run only
  if [ "$lb_fake" = 0 ]; then
    EMULATE_RAM_GB="${EMULATE_RAM_GB:-0}"
    # the real binaries (CI builds them): tetraeder, tetraeder-plan and tetraeder-bench side by side; no GPU, no balloon (EMULATE_RAM_GB=0)
    LB_BIN="${TETRAEDER_BIN:-$repo/target/debug/tetraeder}"
    case "$LB_BIN" in /* | ?:*) ;; *) LB_BIN="$repo/$LB_BIN" ;; esac
    export LB_BIN
    bin_dir=$(dirname "$LB_BIN")
    LB_BOX_ENV="THREADS=${THREADS:-2} PAR=1 CTX=512 EMULATE_RAM_GB=0 SC_CPU=1 SC_BIN_DIR=$bin_dir SC_PROFILE=${SC_PROFILE:-}"
    export LB_BOX_ENV
    sc_rel="sc"
    s_ctx="${S_CTX:-512}"
  fi
else
  if [ "$TINY" = 1 ]; then # the dry run on a box: a short gap, the summary's minimum shortened to it for this process only
    gate_wait="${LINK_GATE_WAIT_S:-20}"
    export P6_MIN_GAP_S="$gate_wait"
  else
    gate_wait="${LINK_GATE_WAIT_S:-600}"
    [ "$gate_wait" -ge 600 ] || { echo "LINK_GATE_WAIT_S below 600: the gate needs probes at least 10 minutes apart"; exit 2; }
  fi
  head_port=8080 poll_s=0.2 wait_step=5
fi
if [ "$TINY" = 1 ]; then # the tiny MoE: 8 layers cut 4 and 4, anchors of 1 and 2 layers, ubatch 16, 64 prompt tokens and 16 generated
  a1_layers="${A1_LAYERS:-1}" a2_layers="${A2_LAYERS:-2}"
fi
tiny_src="${TINY_SRC:-tests/fixtures/tiny-qwen3moe-l8-f16.gguf}"
tiny_plan="${TINY_PLAN:-tests/fixtures/phase6/tiny-case-s-plan.toml}"
mkdir -p "$out"/{gates,certs,cluster,link,plans,calib,env,hidden,trace,predictions,judged,reference}
# shellcheck source=scripts/phase6_exit_lib.sh
. "$repo/scripts/phase6_exit_lib.sh"
# a session of the dry run is never continued by the real flow, and the other way round (the summary reads session.json `tiny`)
if [ "$TINY" = 1 ]; then
  sess tiny true
elif grep -q '"tiny": true' "$out/session.json" 2> /dev/null; then
  die "$out is the session of a dry run on the tiny model: use another RESULTS_NAME"
fi

summ() { python3 -I scripts/phase6_exit_s_summary.py "$@"; }
need_spans() {
  [ -n "$spans" ] || spans=$(tr -d '\r' < "$out/plans/spans.txt" 2> /dev/null) || true
  [ -n "$spans" ] || die "no spans: run the plan stage first"
}
span_of() { echo "$spans" | tr ',' '\n' | awk -v n="$1" '$1 == n { print $2 }'; }
first_of() { span_of "$1" | cut -d. -f1; }
end_of() { span_of "$1" | awk -F'[.][.]' '{ print $2 }'; }
slots_of() { tr -d '\r' < "$out/plans/slots.txt" 2> /dev/null | awk -v n="$1" '$1 == n { print $2, $3 }'; } # "V R" of a node: the pick's own
n_expert_of() { python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["n_expert"])' "$out/layout.json"; }
tet() { if [ "$lb_fake" = 1 ]; then echo "$lb/tetraeder"; elif [ "$LOOPBACK" = 1 ]; then echo "$LB_BIN"; else echo target/release/tetraeder; fi; }
tplan() { if [ "$lb_fake" = 1 ]; then echo "$lb/tetraeder-plan"; elif [ "$LOOPBACK" = 1 ]; then echo "$bin_dir/tetraeder-plan"; else echo target/release/tetraeder-plan; fi; }
resrel() { if [ "$LOOPBACK" = 1 ]; then echo "results/$name-n$1"; else echo "../tetraeder/bench/results/$name-n$1"; fi; } # under P6
shim() { # shim NAME SUBCOMMAND-WORDS: a loopback executable that runs the stand-in
  mkdir -p "$lb"
  printf '#!/usr/bin/env bash\nexec python3 "%s/scripts/phase6_loopback.py" %s "$@"\n' "$(cd "$repo" && { pwd -W 2> /dev/null || pwd; })" "$2" > "$lb/$1"
  chmod +x "$lb/$1"
}
loopback_tools() { shim tetraeder "" && shim tetraeder-plan plan; }
tiny_first() { echo "$(p6dir "$1")/tiny/tiny-00001-of-00003.gguf"; } # the tiny model's first shard on a node

# ---- re-entry (advisor, delegated by the owner 2026-11-29; docs/box-driver.md "Stage by stage") ----------------------------------------
# The local driver can be killed at any moment (Claude Code reaps background shells when memory is low, and a tool call over about 180 s
# is backgrounded), so every stage is a walk over steps that are done at most once per session. A step's work is recorded in
# driver/steps.txt when it finished; a box job is started once (`phase6_box.sh launch`, its start epoch in driver/t0-NODE-TAG) and its done
# line kept in driver/done-NODE-TAG. Re-invoking the same STAGES skips what is recorded and goes on from there. With a call budget
# (P6_CALL_BUDGET_S, 50 s on boxes, 0 = run to the end, the loopback's default) an invocation stops before the next step once the budget is
# spent, and a wait on an open box job is one status call of at most P6_POLL_S (30) s: then the script exits 75 (P6_RUNNING) and the
# driver calls it again. 0 is done, any other status failed (and fails again on re-invocation). P6_KILL_AT=POINT (tests) kills the driver
# there: step:STAGE/ID, launch:TAG, launched:TAG, jobdone:TAG.
RUNNING=75
jr="$out/driver"
journal="$jr/steps.txt"
mkdir -p "$jr"
budget="${P6_CALL_BUDGET_S:-}"
[ -n "$budget" ] || { if [ "$LOOPBACK" = 1 ]; then budget=0; else budget=50; fi; }
export P6_CALL_BUDGET_S="$budget"
# The budget counts from the first step of the stage, not from the script start: sourcing and session checks can take about 55 s on the
# local Windows machine, which once left no time for a step (tree node cluster-call-budget-start). A nested dry run keeps its caller's deadline.
# P6_SLOW_START_S (tests) sleeps here, as a slow start would.
[ -z "${P6_SLOW_START_S:-}" ] || sleep "$P6_SLOW_START_S"
clock() { [ "$budget" = 0 ] || [ -n "${P6_DEADLINE:-}" ] || { P6_DEADLINE=$(($(date +%s) + budget)); export P6_DEADLINE; }; }
job_poll_s="${P6_POLL_S:-30}"
cur_stage=""
step_id=""
late() { clock; [ "$budget" != 0 ] && [ "$(date +%s)" -ge "$P6_DEADLINE" ]; }
yield_now() { say "P6_RUNNING stage=$cur_stage at $1: call the same STAGES again"; exit "$RUNNING"; }
killpoint() { if [ -n "${P6_KILL_AT:-}" ] && [ "$P6_KILL_AT" = "$1" ]; then say "P6_KILL_AT $1"; kill -9 $$; fi; }
todo() { # todo ID: true when step ID of this stage has not finished yet; yields first when the call budget is spent
  step_id="$cur_stage/$1"
  grep -qxF "$step_id" "$journal" 2> /dev/null && return 1
  late && yield_now "$step_id"
  killpoint "step:$step_id"
  return 0
}
fin() { echo "$step_id" >> "$journal"; } # the step named by the last todo has finished
job_start() { # job_start NODE TAG CMD...: CMD detached on NODE, once per session (and once per TAG on the box)
  local n=$1 tag=$2 t0
  shift 2
  [ -s "$jr/t0-$n-$tag" ] && return 0
  late && yield_now "launch $tag on $n"
  killpoint "launch:$tag"
  t0=$(bx "$n" 60 "bash scripts/phase6_box.sh launch $tag $*" | head -n 1)
  t0=${t0##*already started at } # the driver was killed after the launch and before it recorded it: the box's record
  [[ "$t0" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "launch $tag on node $n gave no start epoch: $t0"
  printf '%s %s\n' "$t0" "$(date +%s)" > "$jr/t0-$n-$tag"
  killpoint "launched:$tag"
}
job_t0() { awk '{ print $1 }' "$jr/t0-$1-$2"; } # the box's epoch at the start of a job
job_wait() { # job_wait NODE TAG REGEX MAX_S [keep|-] [LOG]: the job's done line into JOB_LINE (REGEX empty: its exit status, `rc=N`)
  # dies on a failed job, and on a done line without rc=0 unless `keep`; yields while the job runs and the call budget is spent. LOG
  # (under the P6 dir) holds the done line, default the job's own launch log. `soft` (report-only jobs): a failed job returns 1
  local n=$1 tag=$2 re=$3 max=$4 keep=${5:-} lg=${6:-} st w t_loc
  [ "$keep" = - ] && keep=""
  JOB_LINE=""
  if [ -s "$jr/done-$n-$tag" ]; then
    JOB_LINE=$(cat "$jr/done-$n-$tag")
    [[ "$JOB_LINE" == failed:* ]] && return 1
  else
    [ -s "$jr/t0-$n-$tag" ] || die "job $tag on node $n was never started"
    t_loc=$(awk '{ print $2 }' "$jr/t0-$n-$tag")
    clock
    while :; do
      if [ "$budget" = 0 ]; then
        if [ "$LOOPBACK" = 1 ]; then w=2; else w=500; fi
      else
        w=$((P6_DEADLINE - $(date +%s)))
        [ "$w" -gt "$job_poll_s" ] && w=$job_poll_s
        [ "$w" -lt 0 ] && w=0
      fi
      st=$(bx "$n" $((w + 60)) "bash scripts/phase6_box.sh job-status $tag '$re' $w $lg" | grep '^P6_JOB ' | tail -n 1)
      case "$st" in
        "P6_JOB done "*) JOB_LINE=${st#P6_JOB done } && break ;;
        "P6_JOB failed "*) JOB_LINE="failed: ${st#P6_JOB failed }" ;;
        "P6_JOB none "*) JOB_LINE="failed: no launch record on the box" ;;
        "P6_JOB running "*) ;;
        *) say "job $tag on node $n: no status this time (${st:-empty})" ;;
      esac
      [ $(($(date +%s) - t_loc)) -lt "$max" ] || JOB_LINE="failed: not done in $max s"
      if [[ "$JOB_LINE" == failed:* ]]; then
        [ "$keep" = soft ] && { echo "$JOB_LINE" > "$jr/done-$n-$tag"; return 1; }
        die "job $tag on node $n $JOB_LINE"
      fi
      [ "$budget" = 0 ] || yield_now "job $tag on node $n (running)"
    done
    echo "$JOB_LINE" > "$jr/done-$n-$tag"
    killpoint "jobdone:$tag"
  fi
  [ -n "$keep" ] && return 0
  job_ok || die "job $tag on node $n failed: $JOB_LINE"
}
job_ok() { [[ "$JOB_LINE" =~ rc=0([^0-9]|$) ]]; }

# one sc_box.sh run on a node (STAGES of sc_box.sh), started once as the box job sc-NODE-NAME-TAG; the results dir of the box is <name>-n<node>.
# Its tag is part of the launch name and of the DONE line, so a stage of this run is never taken for the finished stage of another run or of a
# dry run. `scbox_wait` reads the job's own launch log for that line, anywhere in it
scbox() { # scbox NODE TAG "STAGES"
  local n=$1 tag=$2 st=$3 s="" e="" a1="" a2="" cut="" w v r P
  P=$(p6dir "$n")
  if [ "$lb_fake" = 1 ]; then
    [ -n "$spans" ] && { s=$(first_of "$n") e=$(end_of "$n"); }
    local ubs=2048
    [ -s "$out/plans/anchor-step.txt" ] && ubs=$(tr -d '\r' < "$out/plans/anchor-step.txt")
    job_start "$n" "sc-$n-$name-$tag" "python3 scripts/phase6_loopback.py sc-box --node $n --out $lb/$n/$(resrel "$n") --stages '$st' --span ${s:-0}..${e:-94} --ubatch $ubs --tag $name-$n-$tag --log $P/logs/sc_box.log"
    return 0
  fi
  w="RESULTS_NAME=$name-n$n EMULATE_RAM_GB=${EMULATE_RAM_GB:-64} SC_LOG=$P/logs/sc_box.log SC_RUN_TAG=$name-$n-$tag"
  if [ -n "$spans" ]; then
    s=$(first_of "$n") e=$(end_of "$n") cut=$(end_of a)
    a1=$((s + a1_layers)) a2=$((s + a2_layers))
    read -r v r <<< "$(slots_of "$n")"
    [ -n "$v" ] && [ -n "$r" ] || die "no slots of node $n in plans/slots.txt: the plan stage has not run"
    w="$w SPLIT=$s END=$e A1_END=$a1 A2_END=$a2 HIDDEN_AT=$cut V=$v R=$r"
    # the anchors and their fit run the batch the pick runs: its micro-batch, not the whole prompt in one (ADR 0091 History 2026-11-26)
    case " $st " in *" anchors "*) w="$w UBATCH=$(tr -d '\r' < "$out/plans/anchor-step.txt")" ;; esac
  fi
  if [ "$TINY" = 1 ]; then
    w="$w MODEL=$(tiny_first "$n") PROMPT_FILE= UBATCH=16 PREFILL=64 DECODE=16 DUMP_V=4 DUMP_R=4 DISK_CHUNK=16384 DISK_SECONDS=1 FIT_BAND_MAX=${FIT_BAND_MAX:-1000}"
  fi
  [ "$LOOPBACK" = 1 ] && w="$w RESULTS_ROOT=$P/results SC_LOCK=$P/sc_box.lock SC_RUN_DIR=$P/sc"
  job_start "$n" "sc-$n-$name-$tag" "env $w STAGES='$st' bash scripts/sc_box.sh"
}
scbox_wait() { # scbox_wait NODE TAG "STAGES"
  job_wait "$1" "sc-$1-$name-$2" "SC_BOX_DONE rc=[0-9]+.* tag=$name-$1-$2\$" 14400 keep logs/sc_box.log
  case "$JOB_LINE" in *"rc=0 "*) say "node $1 sc_box.sh [$3] done" ;; *) die "sc_box.sh on node $1 failed ($3): $JOB_LINE" ;; esac
}

st_gates() {
  local b rc=0 f
  if [ "$LOOPBACK" != 1 ]; then
    # `bash scripts/sc_offers.sh create --offer ID --ports 7000` wrote disk_gb 230 and priced the 150 GB download into the cap
    python3 -I -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1])).get("disk_gb", 0) >= 230 else 1)' "${VAST_STATE_DIR:-.vast}/config.json" \
      || die "disk_gb in ${VAST_STATE_DIR:-.vast}/config.json is below 230: create the boxes with scripts/sc_offers.sh (real --download-gb 150, disk 230)"
  fi
  if [ "$LOOPBACK" != 1 ]; then
    # session.json at the start of the first stage, so a pair that ends at the gates or the bulk screen still passes phase6_fetch_check.py
    # (setup writes the same keys again later; `sess` merges)
    sess t_created "{\"a\": ${T_CREATED_A:?set T_CREATED_A}, \"b\": ${T_CREATED_B:?set T_CREATED_B}}"
    sess boxes "{\"a\": {\"id\": \"${ID_A:?set ID_A}\"}, \"b\": {\"id\": \"${ID_B:?set ID_B}\"}}"
  fi
  say "gates on both boxes at once"
  for b in a b; do job_start "$b" "gates-$name" "bash scripts/phase6_box.sh gates"; done
  for b in a b; do job_wait "$b" "gates-$name" 'P6_GATES_DONE rc=[0-9]+' 900 keep; done
  for b in a b; do
    mkdir -p "$out/gates/$b"
    if todo "get-$b"; then
      bx "$b" 60 "tail -n 8 $(p6dir "$b")/logs/launch-gates-$name.log" > "$out/gates/$b/stage.log" 2>&1
      for f in lscpu.txt cotenant.json gates.json power-gate.txt idle-gate.txt; do get "$b" "gates/$f" "$out/gates/$b/$f" || rc=1; done
      [ "$rc" = 0 ] && fin
    fi
    echo "--- box $b"
    cat "$out/gates/$b/stage.log"
    python3 -I scripts/sc_gates.py numa "$out/gates/$b/lscpu.txt" || rc=1
    python3 -I scripts/sc_gates.py cotenant "$out/gates/$b/cotenant.json" || rc=1
    python3 -I -c 'import json, sys; g = json.load(open(sys.argv[1])); sys.exit(0 if g.get("power_ok") is True and g.get("idle_ok") is True else 1)' \
      "$out/gates/$b/gates.json" || { echo "GATE FAILED $b: power or idle"; rc=1; }
  done
  [ "$rc" = 0 ] || die "a gate failed on a box: destroy it before the 142 GB download and try the next offer"
  say "gates done: both boxes pass"
}

# the bulk screen (ADR 0091 History 2026-11-26, scripts/phase6_bulk.py): raw TCP between the boxes, the two directions interleaved so the repeats span
# time. The servers listen on the cluster's port (nothing else listens yet) and the clients dial the other box's public address
st_bulk() {
  local n i rep="${BULK_REPEATS:-3}" mib="${BULK_MIB:-64}" tag ea eb lp_a=7000 lp_b=7000 t ab="" ba=""
  [ "$LOOPBACK" = 1 ] && { lp_a=$port_a lp_b=$port_b; }
  # one server per box for the whole screen (it ends after its count of transfers); each send is a step of its own, its time kept in link/
  tag="bulk-$name"
  mkdir -p "$out/link/bulk"
  if todo endpoints; then
    bx a 120 "bash scripts/phase6_box.sh endpoint" | tail -n 1 > "$out/link/bulk/endpoint-a.txt"
    bx b 120 "bash scripts/phase6_box.sh endpoint" | tail -n 1 > "$out/link/bulk/endpoint-b.txt"
    fin
  fi
  ea=$(cat "$out/link/bulk/endpoint-a.txt") eb=$(cat "$out/link/bulk/endpoint-b.txt")
  say "bulk screen: $rep x $mib MiB each way, a at $ea, b at $eb"
  job_start a "$tag-a" "python3 -I scripts/phase6_bulk.py serve --port $lp_a --count $rep --timeout 900"
  job_start b "$tag-b" "python3 -I scripts/phase6_bulk.py serve --port $lp_b --count $rep --timeout 900"
  for i in $(seq 1 "$rep"); do
    if todo "send-ab-$i"; then
      t=$(bx a 600 "python3 -I scripts/phase6_bulk.py send --addr $eb --mib $mib" | tail -n 1)
      python3 -I -c 'import json, sys; print(json.loads(sys.argv[1])["seconds"])' "$t" > "$out/link/bulk/ab-$i.txt" || die "bulk a to b, repeat $i: no timing ($t)"
      fin
    fi
    if todo "send-ba-$i"; then
      t=$(bx b 600 "python3 -I scripts/phase6_bulk.py send --addr $ea --mib $mib" | tail -n 1)
      python3 -I -c 'import json, sys; print(json.loads(sys.argv[1])["seconds"])' "$t" > "$out/link/bulk/ba-$i.txt" || die "bulk b to a, repeat $i: no timing ($t)"
      fin
    fi
    ab="$ab${ab:+,}$(cat "$out/link/bulk/ab-$i.txt")" ba="$ba${ba:+,}$(cat "$out/link/bulk/ba-$i.txt")"
  done
  printf '{"mib": %s, "a->b": [%s], "b->a": [%s]}\n' "$mib" "$ab" "$ba" > "$out/link/bulk-runs.json"
  cat "$out/link/bulk-runs.json"
  python3 -I scripts/phase6_bulk.py eval "$out/link/bulk-runs.json" --out "$out/link/bulk.json" \
    || die "the bulk screen failed: destroy both boxes, nothing was built or downloaded (link/bulk.json)"
  say "bulk done: the pair passes"
}

st_setup() {
  local b ea eb now
  if [ "$LOOPBACK" = 1 ]; then
    if todo wipe; then rm -rf "$lb" && fin; fi
    if [ "$lb_fake" = 1 ]; then loopback_tools; else [ -x "$LB_BIN" ] || die "no tetraeder binary at $LB_BIN (cargo build -p tetraeder, or set TETRAEDER_BIN)"; fi
  else
    # `cluster cert` is the tetraeder binary: build first, or the certificate stays empty (rehearsal 2). The tag differs from the budget stage's
    say "build on both boxes (the certificates need the binary)"
    for b in a b; do scbox "$b" bld "build"; done
    for b in a b; do scbox_wait "$b" bld build; done
  fi
  for b in a b; do
    if todo "cert-$b"; then
      bx "$b" 120 "bash scripts/phase6_box.sh cert $b" | tail -n 1
      get "$b" keys/cert.pem "$out/certs/$b.pem" && fin
    fi
  done
  if todo cluster-toml; then
    ea=$(bx a 120 "bash scripts/phase6_box.sh endpoint" | tail -n 1)
    eb=$(bx b 120 "bash scripts/phase6_box.sh endpoint" | tail -n 1)
    local extra=()
    [ "$LOOPBACK" = 1 ] && extra=(--node-listen "a=$port_a" --node-listen "b=$port_b")
    python3 -I scripts/phase6_cluster_toml.py --cluster phase6-exit-s --head a --node "a=$ea" --node "b=$eb" --out-dir "$out/cluster" "${extra[@]}" || die "no cluster.toml"
    for b in a b; do
      put "$b" "$out/cluster/cluster-$b.toml" cluster.toml
      put "$b" "$out/certs/a.pem" a.pem
      put "$b" "$out/certs/b.pem" b.pem
    done
    fin
  fi
  if todo times; then
    now=$(python3 -I -c 'import time; print(time.time())')
    sess t_cluster_toml "$now"
    if [ "$LOOPBACK" = 1 ]; then
      # LB_AGE_S: the age of the older box in the clock check of the fetch (30 s; a test sets hours)
      sess t_created "{\"a\": $(awk -v n="$now" -v a="${LB_AGE_S:-30}" 'BEGIN { printf "%.3f", n - a }'), \"b\": $(awk -v n="$now" -v a="${LB_AGE_S:-30}" 'BEGIN { printf "%.3f", n - a + 10 }')}"
    else
      sess t_created "{\"a\": ${T_CREATED_A:?set T_CREATED_A}, \"b\": ${T_CREATED_B:?set T_CREATED_B}}"
    fi
    fin
  fi
  # the workers compute the experts outside their slots on the CPU (the exit harness's MissPolicy::Cpu); the slot counts are the plan's;
  # one sequence of ctx tokens (2048 prompt and 128 generated need 2176). `node` keeps a live daemon
  for b in b a; do
    if todo "node-$b"; then bx "$b" 60 "CTX=$s_ctx PAR=1 WORKER_EXTRA='--miss cpu' bash scripts/phase6_box.sh node" && fin; fi
  done
  sess band_source '"bench/spec/phase0.toml"'
  sess boxes "{\"a\": {\"id\": \"${ID_A:-loopback}\"}, \"b\": {\"id\": \"${ID_B:-loopback}\"}}"
  say "setup done"
}

# the link gate before the download: two full probes 10 minutes apart, the judged pick priced with each
gate_time() { # gate_time KEY: the driver's clock at the end of a gate probe
  python3 -I -c 'import json, os, sys, time; p, k = sys.argv[1:3]; d = json.load(open(p)) if os.path.exists(p) else {}; d[k] = time.time(); json.dump(d, open(p, "w"))' \
    "$out/link/gate-times.json" "$1"
}
gate_price() { # gate_price HW_FILE OUT_FILE (under the work dir of node a): the judged pick on the graph, uniform routing, no replay
  local P
  P=$(p6dir a)
  bx a 600 "$(tplan) predict --cluster $P/judged-plan.toml --hw $P/$1 --layout $P/layout.json --prompt $ptok --gen $pgen --out $P/$2" | tail -n 2
  get a "$2" "$out/link/gate/$2"
}

st_linkgate() {
  local P
  P=$(p6dir a)
  [ -s "$out/plans/judged-plan.toml" ] || die "no judged plan: the plan stage runs before the link gate (the gate prices the pick)"
  [ "$lb_fake" = 1 ] && [ ! -x "$lb/tetraeder-plan" ] && loopback_tools
  mkdir -p "$out/link/gate"
  # both nodes' compute rates are the committed fit of the confirmed segment session, not discovered priors (ADR 0091 History 2026-11-26):
  # a prior prices a 2048-token prompt at 38 s where the fitted rate gives 5 to 10 s, so link swings weigh 4 to 8 times more
  local fit="${GATE_FITTED:-$repo/bench/results/segment-confirm-20261125b/predictions/fitted.toml}" k left
  if todo start; then
    rm -f "$out/link/gate-times.json"
    [ -s "$fit" ] || die "no fitted graph for the link gate: $fit"
    cp "$fit" "$out/link/gate/fitted.toml"
    put a "$fit" fitted-gate.toml
    fin
  fi
  for k in gate1 gate2; do
    if [ "$k" = gate2 ] && [ ! -s "$jr/t0-a-probe-$name-gate2" ]; then
      # the gap is counted from the end of the first probe (link/gate-times.json), so a re-invoked stage never probes the first again
      left=$(python3 -I -c 'import json, sys, time; print(max(0, int(json.load(open(sys.argv[1]))["gate1"] + float(sys.argv[2]) - time.time() + 0.999)))' "$out/link/gate-times.json" "$gate_wait")
      if [ "$left" -gt 0 ]; then
        say "link gate: $left s left of the $gate_wait s before the second probe"
        if [ "$budget" = 0 ]; then
          sleep "$left"
        else
          late && yield_now "link gate gap"
          local w=$((P6_DEADLINE - $(date +%s)))
          [ "$w" -gt "$job_poll_s" ] && w=$job_poll_s
          [ "$w" -ge "$left" ] || { [ "$w" -gt 0 ] && sleep "$w"; yield_now "link gate gap, $((left - w)) s left"; }
          sleep "$left"
        fi
      fi
    fi
    say "link gate: the full probe $k"
    probe_link "$k" || die "the full probe $k failed (a truncated probe is no fallback): the pair is aborted, destroy both boxes"
    if todo "$k-time"; then gate_time "$k" && fin; fi
    # the plan's graph with the fitted rates of both nodes and only the link curves swapped: what differs between the two prices is the link
    if todo "$k-price"; then
      bx a 300 "$(tet) cluster merge --gpu-cap-gib $GPU_CAP_GIB $P/hw-plan.json --node a=$P/fitted-gate.toml --node b=$P/fitted-gate.toml --swap-link $P/probe-$k.json -o $P/hw-$k.json" | tail -n 1
      get a "hw-$k.json" "$out/link/gate/hw-$k.json"
      gate_price "hw-$k.json" "predict-$k.json"
      fin
    fi
  done
  summ gate "$out" || die "the link gate failed: destroy both boxes, nothing was downloaded (the 142 GB model comes only after this gate)"
  say "linkgate done: the pair passes, the download may start"
}

# the tiny dry-run model on a node: the fixture cut into three shards (the stand-in of the download, in the plan stage: the layout is needed there),
# installed under its id in the fetch stage, detached and waited for like the 235B's (what the 235B gets after its download)
tiny_split() { # tiny_split NODE
  local n=$1 P
  P=$(p6dir "$n")
  bx "$n" 120 "mkdir -p $P/tiny && $(tet) cluster model-split $tiny_src $P/tiny/tiny --shards 3" | tail -n 1 > /dev/null
}
model_ids() { # model_ids FIRST_SHARD_A FIRST_SHARD_B MAX_S: `cluster model-id --install` on both nodes at once (it hashes every shard, so a
  # box job), the two ids compared and recorded; the id is the job's own done line (`P6_MODELID_DONE rc=0 id=...` in its launch log)
  local b ids=() first
  for b in a b; do
    first=$1
    [ "$b" = b ] && first=$2
    job_start "$b" "modelid-$name" "bash scripts/phase6_box.sh model-id $first"
  done
  for b in a b; do
    job_wait "$b" "modelid-$name" 'P6_MODELID_DONE rc=[0-9]+' "$3"
    ids+=("$(echo "$JOB_LINE" | grep -oE 'id=[0-9a-f]{64}' | cut -d= -f2)")
  done
  [ "${#ids[0]}" = 64 ] && [ "${ids[0]}" = "${ids[1]}" ] || die "the nodes disagree on the model id: a ${ids[0]}, b ${ids[1]}"
  sess model_sha256 "\"${ids[0]}\""
  model_id=${ids[0]}
}

# the download needs the dry run (on both boxes), the bulk screen and the link gate; the dry run itself (TINY) downloads nothing
require_dryrun() {
  summ dryrun "$out" || die "no dry run passed on both boxes (dryrun.json): run the dryrun stage before the 142 GB download"
}

# the older box must have the time for the stages left under the 3 h cap (scripts/phase6_clock.py); `clock_check STAGE`, exit 1 when it has not
clock_check() {
  local ca cb
  ca=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["t_created"]["a"])' "$out/session.json") || return 2
  cb=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["t_created"]["b"])' "$out/session.json") || return 2
  python3 -I scripts/phase6_clock.py check --created "$ca,$cb" --from "$1"
}

# the balloon is released for the download (the page cache of 142 GB and the downloader's memory would fight it) and goes back after the model
# install; the RAM budget is measured again then, and the covering pick is made again on it (ADR 0091 History 2026-11-26). The release is once
# per session on the box itself (phase6_box.sh balloon-release), so a re-invoked fetch never releases a balloon that is back
balloon_release() {
  local n
  say "balloon released on both boxes for the download"
  for n in a b; do bx "$n" 60 "EMULATE_RAM_GB=${EMULATE_RAM_GB:-64} bash scripts/phase6_box.sh balloon-release" | tail -n 1; done
}
balloon_held() { # balloon_held NODE: 0 when the balloon holds the emulated RAM again (the loopback: its stand-in log ends with an inflate)
  if [ "$LOOPBACK" = 1 ]; then
    bx "$1" 30 "tail -n 1 $(p6dir "$1")/balloon.log 2> /dev/null" | grep -q '^inflate'
  else
    [ "$(balloon_rc "$1")" = 0 ]
  fi
}

# the RAM budget under no balloon: the real balloon_guard.py reads it from the box's cgroup (a CI runner has a directory of made-up numbers)
tiny_budget() { # tiny_budget NODE
  local n=$1 cg="${CGROUP_DIR:-/sys/fs/cgroup}"
  if [ "$LOOPBACK" = 1 ]; then
    cg="$lb/$n/cgroup"
    mkdir -p "$cg" "$lb/$n/$(resrel "$n")"
    printf '17179869184\n' > "$cg/memory.max"
    printf '1000000000\n' > "$cg/memory.current"
    printf 'inactive_file 500000000\n' > "$cg/memory.stat"
  fi
  bx "$n" 60 "python3 -I scripts/balloon_guard.py budget --cgroup $cg --env-json $(p6dir "$n")/$(resrel "$n")/env.json" | tail -n 1
}

rebudget() {
  local n P ra rb f
  P=$(p6dir a)
  say "balloon back on both boxes, RAM budget measured again after the install"
  # the plan's reading is kept once: a rerun of fetch must not overwrite it with a later one
  for n in a b; do [ -e "$out/env/$n/env-plan.json" ] || cp "$out/env/$n/env.json" "$out/env/$n/env-plan.json"; done
  if [ "$TINY" = 1 ]; then # no balloon in a dry run: the budget is read again as the budget stage read it
    if todo tiny-budget; then
      for n in a b; do tiny_budget "$n"; done
      fin
    fi
  else
    scbox a r1 "balloon"
    scbox b r1 "balloon"
    scbox_wait a r1 "balloon"
    scbox_wait b r1 "balloon"
  fi
  if todo budgets; then
    for n in a b; do get "$n" "$(resrel "$n")/env.json" "$out/env/$n/env.json" || die "no env.json of node $n after the install"; done
    fin
  fi
  ra=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["ram_budget"]["ram_budget_bytes"])' "$out/env/a/env.json")
  rb=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["ram_budget"]["ram_budget_bytes"])' "$out/env/b/env.json")
  python3 -I - "$out" "$ra" "$rb" << 'EOF'
import json, sys
out, ra, rb = sys.argv[1:4]
p = out + "/session.json"
d = json.load(open(p))
d["budget"] = {n: {"plan": json.load(open(f"{out}/env/{n}/env-plan.json"))["ram_budget"]["ram_budget_bytes"], "installed": int(v)} for n, v in (("a", ra), ("b", rb))}
json.dump(d, open(p, "w"), indent=2)
EOF
  say "RAM budgets: a $ra B, b $rb B (the plan was made on $(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["ram_budget"]["ram_budget_bytes"])' "$out/env/a/env-plan.json") and $(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["ram_budget"]["ram_budget_bytes"])' "$out/env/b/env-plan.json"))"
  # the plan's graph with the new budgets (the first one stays as hw-plan-first.json), the covering pick again: it must be the judged plan
  if todo merge-budgets; then
    bx a 300 "cp -n $P/hw-plan.json $P/hw-plan-first.json; $(tet) cluster merge --gpu-cap-gib $GPU_CAP_GIB $P/hw-plan-first.json --ram-budget a=$ra --ram-budget b=$rb -o $P/hw-plan.json" | tail -n 1
    get a hw-plan.json "$out/plans/hw-plan.json"
    get a hw-plan-first.json "$out/plans/hw-plan-first.json"
    fin
  fi
  if [ "$TINY" = 1 ]; then
    # the pinned plan stands in for the pick (a runner has no GPU to plan with, and a box's planner would pick another plan for the tiny model)
    python3 -I - "$out" "$repo/$tiny_plan" << 'EOF' || die "the tiny dry run's judged plan is not the pinned plan"
import hashlib, json, sys
out, pinned = sys.argv[1:3]
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
a, b = sha(f"{out}/plans/judged-plan.toml"), sha(pinned)
json.dump({"plan_sha256": b, "judged_sha256": a, "same": a == b, "judged_plan_still_a_candidate": True, "stand_in": "the pinned plan"}, open(f"{out}/plans/repick.json", "w"), indent=2)
sys.exit(0 if a == b else 1)
EOF
  else
    candidates_job candidates2 hw-plan.json "no covering plan on the budgets measured after the install: the pick no longer fits, nothing is frozen"
    if todo get-repick; then
      mkdir -p "$out/plans/repick/candidates"
      get a candidates2.json "$out/plans/repick/candidates.json"
      for f in $(python3 -I -c 'import json, sys; print(" ".join(c["plan"] for c in json.load(open(sys.argv[1]))["candidates"] if c.get("plan")))' "$out/plans/repick/candidates.json"); do
        get a "candidates2/$f" "$out/plans/repick/candidates/$f"
      done
      fin
    fi
    summ pick "$out/plans/repick/candidates.json" "$out/plans/repick/candidates" "$out/plans/repick/pick.toml" --n-expert "$(n_expert_of)" \
      || die "no covering plan that computes on both nodes on the budgets measured after the install: nothing is frozen"
    python3 -I - "$out" << 'EOF' || die "the pick made again on the new budgets is not the judged plan: the link gate priced another plan, start from the plan stage; nothing is frozen"
import glob, hashlib, json, sys
out = sys.argv[1]
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
a, b = sha(f"{out}/plans/judged-plan.toml"), sha(f"{out}/plans/repick/pick.toml")
# "no longer fits" (the judged plan is not among the covering candidates of the new budgets) against "fits but is no longer first"
still = any(sha(f) == a for f in glob.glob(f"{out}/plans/repick/candidates/*.toml"))
json.dump({"plan_sha256": b, "judged_sha256": a, "same": a == b, "judged_plan_still_a_candidate": still}, open(f"{out}/plans/repick.json", "w"), indent=2)
print("the judged plan is still a covering candidate" if still else "the judged plan is no longer a covering candidate on the new budgets")
sys.exit(0 if a == b else 1)
EOF
  fi
  say "the pick is still the judged plan on the new budgets"
}

# `tetraeder-plan candidates --cluster --covering` on node a as a box job (the search can outlast a call); dies with MSG when it refuses
candidates_job() { # candidates_job DIR HW_FILE MSG: candidates into DIR/ and DIR.json under node a's work dir
  local P tag="$1-$name"
  P=$(p6dir a)
  job_start a "$tag" "bash -c 'rm -rf $P/$1; $(tplan) candidates --cluster --covering --hw $P/$2 --layout $P/layout.json --plans-dir $P/$1 --out $P/$1.json --prompt 2048; echo CAND_RC=\$?'"
  job_wait a "$tag" 'CAND_RC=[0-9]+' 1800 keep
  bx a 60 "tail -n 4 $P/logs/launch-$tag.log"
  case "$JOB_LINE" in CAND_RC=0) ;; *) die "$3" ;; esac
}

st_fetch() {
  local b
  if [ "$TINY" = 1 ]; then
    # nothing to download: the plan stage cut the tiny model in three shards; its id is made as the 235B's is, detached, on both at once
    say "the tiny model's install on both nodes (cluster model-id --install)"
    model_ids "$(tiny_first a)" "$(tiny_first b)" 900
    rebudget
    say "fetch done: tiny model id $model_id"
    return 0
  fi
  if todo preflight; then
    require_dryrun
    summ bulk "$out" || die "the bulk screen has not passed (link/bulk.json): no download"
    # the 142 GB are the point of no return in time and money: the older box must have the time for everything after them
    clock_check fetch || die "the older box lacks the time for the stages after the download: destroy both boxes, nothing was downloaded"
    summ gate "$out" > /dev/null || die "the link gate has not passed (link/gate.json): no download"
    fin
  fi
  if todo balloon-release; then balloon_release && fin; fi
  # the download's done line is the last line of its own log (fetch_exit_model.sh writes there only), copied into the job's launch log
  local first_a="" first_b="" fetch_cmd="env REQUIRE_ONE_NUMA=1 bash -c 'bash scripts/fetch_exit_model.sh; tail -n 1 runs/vast/fetch_exit.log'"
  say "the 142 GB model on both boxes (REQUIRE_ONE_NUMA=1)"
  for b in a b; do
    # the loopback's stand-in of the download: one small file per node, its id made by the same model-id job
    [ "$lb_fake" = 1 ] && fetch_cmd="bash -c 'mkdir -p $lb/$b/dl && echo stand-in-235b > $lb/$b/dl/model.gguf && echo FETCH_DONE rc=0'"
    job_start "$b" "fetch-235b-$name" "$fetch_cmd"
  done
  for b in a b; do job_wait "$b" "fetch-235b-$name" 'FETCH_DONE rc=[0-9]+' 14400; done
  [ "$lb_fake" = 1 ] && first_a=$lb/a/dl/model.gguf first_b=$lb/b/dl/model.gguf
  # the id of the five shards (`tetraeder cluster model-id --install`): hashing 142 GB outlasts an ssh call, so detached, on both at once
  say "model-id on both boxes (hashes the shards)"
  model_ids "$first_a" "$first_b" 7200
  rebudget
  # the session needs the balloon back on both boxes from here on (the calibration and the rounds run under it)
  for b in a b; do balloon_held "$b" || die "the balloon is not held on node $b after the install"; done
  say "fetch done: model id $model_id"
}
# the RAM budget of each node is measured under the balloon before the graph is profiled (ADR 0092 section 4); no model is needed
st_budget() {
  local n
  say "env and balloon on both nodes"
  if [ "$TINY" = 1 ] && [ "$lb_fake" = 0 ]; then
    # the dry run holds no balloon (the tiny model needs none): sc_box.sh `env`, then the budget the real balloon_guard.py reads from the
    # cgroup (a box's own; on a CI runner a directory of made-up numbers)
    for n in a b; do scbox "$n" b1 "env" > /dev/null; done
    for n in a b; do scbox_wait "$n" b1 "env"; done
    if todo tiny-budget; then
      for n in a b; do tiny_budget "$n"; done
      fin
    fi
  else
    scbox a b1 "env balloon" > /dev/null
    scbox b b1 "env balloon" > /dev/null
    scbox_wait a b1 "env balloon"
    scbox_wait b b1 "env balloon"
  fi
  if todo get-env; then
    for n in a b; do
      mkdir -p "$out/env/$n"
      get "$n" "$(resrel "$n")/env.json" "$out/env/$n/env.json" || die "no env.json of node $n"
    done
    fin
  fi
  say "budget done"
}

probe_link() { # probe_link NAME [REPEATS]: the link probe of the session, into link/probe-NAME.json; a box job (a full probe can outlast a call)
  local P tag="probe-$name-$1"
  P=$(p6dir a)
  job_start a "$tag" "$(tet) cluster probe --cluster $P/cluster.toml --key $P/keys/key.pem --cert $P/keys/cert.pem --repeats ${2:-${PROBE_REPEATS:-10}} -o $P/probe-$1.json"
  job_wait a "$tag" "" 1800 keep
  job_ok || return 1
  [ -s "$out/link/probe-$1.json" ] || get a "probe-$1.json" "$out/link/probe-$1.json"
}

# the plan: before the download. The layout is the committed one (the tiny dry run: the fixture's own), the graph carries each node's measured
# RAM budget and the pick is among covering plans only (ADR 0091 History 2026-11-25)
st_plan() {
  local P ra rb n_expert nl f
  P=$(p6dir a)
  [ "$lb_fake" = 1 ] && [ ! -x "$lb/tetraeder" ] && loopback_tools
  if [ "$TINY" = 1 ] && [ "$lb_fake" = 0 ]; then
    if todo tiny-layout; then
      say "the tiny model cut into three shards on both nodes (the download's stand-in), its layout"
      for f in a b; do tiny_split "$f" & done
      wait
      for f in a b; do bx "$f" 30 "test -s $(p6dir "$f")/tiny/tiny-00003-of-00003.gguf && echo shards ok" | tail -n 1 | grep -q 'shards ok' || die "the tiny model's shards are not on node $f"; done
      bx a 120 "$(tet) plan layout $(tiny_first a) --out $P/layout.json" | tail -n 1
      get a layout.json "$out/layout.json" && fin
    fi
  elif todo layout; then
    put a "${GATE_LAYOUT:-$repo/bench/results/segment-confirm-20261125b/layout.json}" layout.json
    cp "${GATE_LAYOUT:-$repo/bench/results/segment-confirm-20261125b/layout.json}" "$out/layout.json"
    fin
  fi
  n_expert=$(n_expert_of)
  say "cluster probe and profile"
  local cl="--cluster $P/cluster.toml --key $P/keys/key.pem --cert $P/keys/cert.pem"
  probe_link plan "${PLAN_PROBE_REPEATS:-20}" || die "the plan's link probe failed"
  # the cluster graph carries each node's measured RAM budget on its CPU (ADR 0092 section 4); discovery names the models volume nvme0
  ra=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["ram_budget"]["ram_budget_bytes"])' "$out/env/a/env.json")
  rb=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["ram_budget"]["ram_budget_bytes"])' "$out/env/b/env.json")
  job_start a "profile-$name" "$(tet) cluster profile --gpu-cap-gib $GPU_CAP_GIB $cl --probe $P/probe-plan.json --ram-budget a=$ra --ram-budget b=$rb -o $P/hw-plan.json"
  job_wait a "profile-$name" "" 1800
  if [ "$LOOPBACK" = 1 ] && [ "$lb_fake" = 0 ] && todo standin-graph; then
    # the third stand-in of the real loopback (with the made-up RAM budget and throttle line): a runner has no GPU, so `cluster profile` found none
    # and the pinned plan's VRAM slots cannot be priced; the committed two-3090 graph, the real probe's link and the budgets go in its place
    say "loopback: the committed two-3090 cluster graph in place of the runner's (no GPU), the real probe's link in it"
    python3 -I scripts/phase6_tiny_graph.py crates/costmodel/fixtures/cluster/cluster_two_3090_lan.toml "$out/plans/hw-standin.json"
    put a "$out/plans/hw-standin.json" hw-standin.json
    bx a 300 "$(tet) cluster merge --gpu-cap-gib $GPU_CAP_GIB $P/hw-standin.json --swap-link $P/probe-plan.json --ram-budget a=$ra --ram-budget b=$rb -o $P/hw-plan.json" | tail -n 2
    fin
  fi
  get a hw-plan.json "$out/plans/hw-plan.json"
  if [ "$TINY" = 1 ]; then
    # the planner prices a placement with a GPU only, and a CI runner has none: the plan is pinned (a head-led two-stage plan of the
    # tiny MoE, 4 + 8 slots over its 8 experts), written by hand in tests/fixtures and parsed by a test
    say "the pinned plan of the tiny model"
    cp "$repo/$tiny_plan" "$out/plans/judged-plan.toml"
  else
    say "covering candidates across the nodes, then the pick"
    candidates_job candidates hw-plan.json "no covering plan that computes on both nodes (the planner refused, see above): nothing is downloaded"
    if todo get-candidates; then
      get a candidates.json "$out/plans/candidates.json"
      mkdir -p "$out/plans/candidates"
      for f in $(python3 -I -c 'import json, sys; print(" ".join(c["plan"] for c in json.load(open(sys.argv[1]))["candidates"] if c.get("plan")))' "$out/plans/candidates.json"); do
        get a "candidates/$f" "$out/plans/candidates/$f"
      done
      fin
    fi
    summ pick "$out/plans/candidates.json" "$out/plans/candidates" "$out/plans/judged-plan.toml" --n-expert "$n_expert" \
      || die "no covering plan that computes on both nodes: Case S has no judged candidate, nothing is downloaded"
  fi
  summ span "$out/plans/judged-plan.toml" || die "the pick does not compute on both nodes"
  summ slots "$out/plans/judged-plan.toml" --n-expert "$n_expert" > "$out/plans/slots.txt" || die "the pick is not a covering plan: nothing is downloaded"
  nl=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["n_layer"])' "$out/layout.json")
  summ spans "$out/plans/judged-plan.toml" --n-layer "$nl" > "$out/plans/spans.raw" || die "the pick's stages do not cut the $nl layers one node each, leader first"
  tr -d '\r' < "$out/plans/spans.raw" | tr '\n' ',' | sed 's/,$//' > "$out/plans/spans.txt"
  rm -f "$out/plans/spans.raw"
  spans=$(cat "$out/plans/spans.txt")
  put a "$out/plans/judged-plan.toml" judged-plan.toml
  # the micro-batch of the pick's first prefill step: what the anchors run (the summary recomputes it from the plan and the anchors' files)
  summ chunk "$out/plans/judged-plan.toml" --prompt $ptok | tr -d '\r' > "$out/plans/anchor-step.txt"
  [ -s "$out/plans/anchor-step.txt" ] || die "no micro-batch size for the pick: the anchors would fall back to the whole prompt in one batch"
  python3 -I - "$out/session.json" "$spans" "$out/plans/slots.txt" << 'EOF'
import json, os, sys
p, spans, slots = sys.argv[1:4]
d = json.load(open(p)) if os.path.exists(p) else {}
sl = {ln.split()[0]: [int(ln.split()[1]), int(ln.split()[2])] for ln in open(slots) if ln.strip()}
d["segments"] = [{"node": n.split()[0], "span": [int(x) for x in n.split()[1].split("..")], "slots": sl[n.split()[0]]} for n in spans.split(",")]
d["segments"][0]["embed"], d["segments"][-1]["head"] = True, True
json.dump(d, open(p, "w"), indent=2)
EOF
  say "plan done: $spans, slots $(tr '\n' ',' < "$out/plans/slots.txt") (the pick's own: the anchors and the workers run them), anchors in batches of $(cat "$out/plans/anchor-step.txt") tokens"
}

st_calib() {
  local n f k
  need_spans
  say "disk curve and the model's layout on both nodes"
  scbox a c0 "disk"
  scbox b c0 "disk"
  scbox_wait a c0 "disk"
  scbox_wait b c0 "disk"
  # the plan was made on the committed layout (before the download): the model's own layout must be that one
  if todo layout; then get a "$(resrel a)/layout.json" "$out/layout-model.json" && fin; fi
  summ layout-same "$out/layout.json" "$out/layout-model.json" || die "the model's layout is not the committed one the plan was made on: the pick is for another model"
  say "the start link probe, swapped into the plan's graph as link/hw.json"
  probe_link start || die "the start link probe failed"
  if todo hw; then
    bx a 300 "$(tet) cluster merge --gpu-cap-gib $GPU_CAP_GIB $(p6dir a)/hw-plan.json --swap-link $(p6dir a)/probe-start.json -o $(p6dir a)/hw.json" | tail -n 1
    get a hw.json "$out/link/hw.json" && fin
  fi
  say "node a: the whole-model trace, hidden rows entering layer $(end_of a)"
  scbox a c1 "trace"
  scbox_wait a c1 "trace"
  if [ "$lb_fake" != 1 ]; then
    say "the trace and the hidden rows to node b"
    for f in hidden.bin routing.trace; do
      if todo "xfer-$f"; then
        get a "$sc_rel/$f" "$out/.xfer-$f"
        gzip -f "$out/.xfer-$f"
        put b "$out/.xfer-$f.gz" "$sc_rel/$f.gz"
        bx b 600 "gunzip -f $(p6dir b)/$sc_rel/$f.gz"
        rm -f "$out/.xfer-$f.gz"
        fin
      fi
    done
    if todo trace-sums; then
      for f in routing hidden; do get a "$(resrel a)/trace/$f.sha256" "$out/trace/$f.sha256"; done
      put b "$out/trace/routing.sha256" "$(resrel b)/trace/routing.sha256"
      put b "$out/trace/hidden.sha256" "$(resrel b)/trace/hidden.sha256"
      for n in a b; do
        bx "$n" 600 "sha256sum $(p6dir "$n")/$sc_rel/hidden.bin | cut -d' ' -f1" | tail -n 1 > "$out/hidden/$n.sha256"
      done
      fin
    fi
  elif todo trace-sums; then
    for f in routing hidden; do get a "$(resrel a)/trace/$f.sha256" "$out/trace/$f.sha256"; done
    for n in a b; do cp "$out/trace/hidden.sha256" "$out/hidden/$n.sha256"; done
    fin
  fi
  say "anchors and the fit on both nodes (the pick's slots)"
  scbox a c2 "anchors predict"
  scbox b c2 "anchors predict"
  scbox_wait a c2 "anchors predict"
  scbox_wait b c2 "anchors predict"
  for n in a b; do
    if todo "get-$n"; then
      mkdir -p "$out/calib/$n/anchors"
      for k in a1-r1 a1-r2 a2-r1 a2-r2; do get "$n" "$(resrel "$n")/anchors/$k.json" "$out/calib/$n/anchors/$k.json"; done
      for k in pred.json fitted.toml replay.json; do get "$n" "$(resrel "$n")/predictions/$k" "$out/calib/$n/$k"; done
      fin
    fi
  done
  python3 -I - "$out" "$ptok" "$pgen" << 'EOF'
import json, os, sys
out, ptok, pgen = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
p = os.path.join(out, "session.json")
d = json.load(open(p))
a = json.load(open(os.path.join(out, "calib", "a", "anchors", "a1-r1.json")))
r = a["runs"][-1] if "runs" in a else a
pr = r.get("prompt") or a["prompt"]  # exit_regime writes it at the top of the file, the stand-in inside the run
d["prompt"] = {"tokens": ptok, "gen": pgen, "fnv1a64": pr["fnv1a64"]}
json.dump(d, open(p, "w"), indent=2)
EOF
  # a dry run on the tiny model checks the same rules (its summary marks the numeric ones n/a)
  summ precheck "$out" calib || die "calibration gates failed (fit band over the limit, anchors on fixed-seed input, gates, budget, covering slots or hidden rows): nothing frozen"
  say "calib done"
}

# price HW_FILE OUT_FILE (under the work dir of node a): the judged plan, the frozen replays, nothing else differs between callers
price() {
  local P tsha ph
  P=$(p6dir a)
  tsha=$(awk '{ print $1 }' "$out/trace/routing.sha256")
  ph=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["prompt"]["fnv1a64"])' "$out/session.json")
  bx a 600 "$(tplan) predict --cluster $P/judged-plan.toml --hw $P/$1 --layout $P/layout.json --tier-replay $(span_of a)=$P/replay-a.json --tier-replay $(span_of b)=$P/replay-b.json --trace-sha256 $tsha --prompt-hash $ph --judged --prompt $ptok --gen $pgen --out $P/$2"
}

# the fitted node graphs go into the cluster graph on node a (`tetraeder cluster merge`, a Rust reader)
merge_fitted() {
  local P
  P=$(p6dir a)
  put a "$out/calib/a/fitted.toml" fitted-a.toml
  put a "$out/calib/b/fitted.toml" fitted-b.toml
  bx a 300 "$(tet) cluster merge --gpu-cap-gib $GPU_CAP_GIB $P/hw.json --node a=$P/fitted-a.toml --node b=$P/fitted-b.toml -o $P/hw-cluster.json" | tail -n 2
  get a hw-cluster.json "$out/predictions/hw-cluster.json"
}

# report only, never blocks: the routing trace of a second prompt (ADR 0091 answer 9), recorded after the freeze is written and before any judged run
# so the second prediction cannot depend on a judged number; kept out of SHA256SUMS. Skipped when the clock is short. It is priced after the summary
second_record() {
  local line P sha ph
  [ "$TINY" = 1 ] && return 0
  [ "$LOOPBACK" = 1 ] && return 0 # no 235B on this machine
  [ -n "${SECOND_PREDICT_CMD:-}" ] && return 0 # a custom command records and prices in the report stage
  [ -s "$out/predictions/second-trace.json" ] && return 0
  if todo second-clock; then # decided once: a re-invocation later in the session would find the clock shorter
    clock_check second_trace > /dev/null || : > "$jr/second-skipped"
    fin
  fi
  [ -e "$jr/second-skipped" ] && { say "second prompt's trace skipped: the clock is short (report only)"; return 0; }
  P=$(p6dir a)
  say "report only: the second prompt's routing trace on node a"
  job_start a "rep-second-$name" "env RN=$name-na HIDDEN_AT=$(end_of a) EMULATE_RAM_GB=${EMULATE_RAM_GB:-64} bash scripts/phase6_report_box.sh second-trace"
  job_wait a "rep-second-$name" 'REPORT_DONE rc=[0-9]+' 1800 soft || { say "the second prompt's trace did not finish: $JOB_LINE (report only)"; return 0; }
  line=$JOB_LINE
  case "$line" in *"rc=0"*) ;; *) say "the second prompt's trace failed: $line (report only)"; return 0 ;; esac
  sha=$(bx a 60 "cat $(p6dir a)/../tetraeder/bench/results/$name-na-second-trace/trace/routing.sha256" | tail -n 1 | awk '{ print $1 }')
  ph=$(bx a 60 "python3 -I -c 'import json, sys; d = json.load(open(sys.argv[1])); r = (d.get(\"runs\") or [d])[-1]; print((d.get(\"prompt\") or r.get(\"prompt\"))[\"fnv1a64\"])' $(p6dir a)/../tetraeder/bench/results/$name-na-second-trace/trace/whole-model.json" | tail -n 1)
  [ "${#sha}" = 64 ] && [ -n "$ph" ] || { say "the second prompt's trace left no hash (report only)"; return 0; }
  python3 -I -c 'import json, sys, time; json.dump({"routing_sha256": sys.argv[1], "prompt_fnv1a64": sys.argv[2], "t_recorded": time.time(), "prompt_file": "bench/prompts/second_prompt.txt"}, open(sys.argv[3], "w"), indent=2)' \
    "$sha" "$ph" "$out/predictions/second-trace.json"
  say "second prompt's trace recorded (report only): $sha"
}

st_predict() {
  local P tsha ph
  need_spans
  P=$(p6dir a)
  [ "$lb_fake" = 1 ] && [ ! -x "$lb/tetraeder-plan" ] && loopback_tools
  tsha=$(awk '{ print $1 }' "$out/trace/routing.sha256")
  ph=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["prompt"]["fnv1a64"])' "$out/session.json")
  if todo merge; then
    merge_fitted
    put a "$out/calib/a/replay.json" replay-a.json
    put a "$out/calib/b/replay.json" replay-b.json
    fin
  fi
  # the prediction is judged: routing from the trace only, the sha256 of the trace it was priced from, one replay per segment
  if todo price; then
    price hw-cluster.json predict-cluster.json > "$out/predictions/predict.log" 2>&1 || { cat "$out/predictions/predict.log"; die "predict --cluster --judged refused: nothing is frozen"; }
    tail -n 2 "$out/predictions/predict.log"
    get a predict-cluster.json "$out/predictions/predict-cluster.json" && fin
  fi
  # the pinned plan of a dry run has no candidate list
  local files=(layout.json link/probe-start.json link/hw.json predictions/hw-cluster.json predictions/predict-cluster.json plans/judged-plan.toml)
  [ "$TINY" = 1 ] || files+=(plans/candidates.json)
  files+=(plans/spans.txt plans/slots.txt trace/routing.sha256 trace/hidden.sha256 calib/a/pred.json calib/b/pred.json calib/a/replay.json calib/b/replay.json
    calib/a/fitted.toml calib/b/fitted.toml)
  if todo freeze; then
    (cd "$out" && sha256sum "${files[@]}" > predictions/SHA256SUMS && (cd predictions && sha256sum SHA256SUMS > FROZEN.sha256))
    python3 -I -c 'import json, sys, time; json.dump({"t_frozen": time.time(), "sha256": open(sys.argv[1]).read().split()[0]}, open(sys.argv[2], "w"))' \
      "$out/predictions/FROZEN.sha256" "$out/predictions/frozen.json" && fin
  fi
  summ precheck "$out" freeze || die "a pre-freeze rule failed: the prediction is not frozen (delete predictions/FROZEN.sha256)"
  cat "$out/predictions/FROZEN.sha256"
  # a dry run goes on in this process: the rounds run under the hash it just wrote
  [ "$TINY" = 1 ] && FROZEN_SHA=$(awk '{ print $1 }' "$out/predictions/FROZEN.sha256")
  second_record
  say "predict done: frozen. Commit predictions/, link/, plans/, calib/, trace/ and push; then run the judged stages with FROZEN_SHA=$(awk '{ print $1 }' "$out/predictions/FROZEN.sha256")"
}

gpu_line() { # gpu_line NODE before|after: the nvidia-smi line of sc_box.sh run_one (clock-event reasons, power draw and limits)
  if [ "$LOOPBACK" = 1 ]; then echo "$2: 0x0000000000000000, 100 W, 350 W, 350 W"; return 0; fi # no GPU to read on a CI runner
  bx "$1" 60 "nvidia-smi --query-gpu=clocks_event_reasons.active,power.draw,power.limit,power.default_limit --format=csv,noheader 2>&1 | tail -n 1" | tail -n 1 | sed "s/^/$2: /"
}

# the GPU memory sampler of a box over one round (phase6_box.sh gpumem): the loopback has no GPU
gpumem() { # gpumem NODE start|stop: `stop` prints the peak in MiB
  [ "$LOOPBACK" = 1 ] && { [ "$2" = stop ] && echo 0; return 0; }
  bx "$1" 60 "bash scripts/phase6_box.sh gpumem $2" | grep -o 'GPUMEM_PEAK [0-9]*' | tail -n 1 | cut -d' ' -f2
  return 0
}

# the exit code of sc_balloon.sh check on a node: 0 while the balloon holds the emulated RAM
balloon_rc() { bx "$1" 60 "EMULATE_RAM_GB=${EMULATE_RAM_GB:-64} bash scripts/sc_balloon.sh check > /dev/null 2>&1; echo \$?" | tail -n 1; }

# the flags only a box knows, into a segment file: balloon_ok (sc_balloon.sh check before and after the round) and cotenant_ok (the
# gates stage's reading; no single engine process exists to sample during a round)
box_flags() { # box_flags NODE JSON PRE_RC POST_RC PEAK_MIB
  local mib=0
  # the card's size: a card over 24 GiB must peak under 24,576 MiB in the timed requests (summary rule, ADR 0091 History 2026-11-26); a
  # CPU-only segment (the loopback) has no card: 0 marks it, so the rule is n/a. An unreadable card on a GPU box stays empty (null: unclean).
  mib=0
  [ "$LOOPBACK" = 1 ] || mib=$(bx "$1" 60 "nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1" | tail -n 1 | tr -dc '0-9')
  python3 -I - "$out/gates/$1/cotenant.json" "$2" "$3" "$4" "$mib" "${5:-}" << 'EOF'
import json, sys
gate, path, pre, post, mib, peak = sys.argv[1:7]
d = json.load(open(path, encoding="utf-8"))
d["gpu_mem_total_mib"] = int(mib) if mib else None  # 0: a CPU-only segment, no card
d["gpu_mem_peak_mib"] = float(peak) if peak else None  # the most GPU memory in use over the round, the warm request included
ok = pre == "0" and post == "0"
d["balloon_ok"] = ok
if not ok:
    d["balloon_reason"] = f"sc_balloon.sh check rc {pre} before, {post} after the round"
c = json.load(open(gate, encoding="utf-8"))
d["cotenant_ok"] = c.get("ok") is True
if c.get("ok") is not True:
    d["cotenant_reason"] = f"gates reading {c}"
json.dump(d, open(path, "w", encoding="utf-8"), indent=2)
EOF
}

run_round() { # run_round LABEL: one judged round into $out/judged/LABEL, `tetraeder cluster judged-round` on node a (the head) as the box
  # job judged-NAME-LABEL. Resumable: the readings before the launch are kept in the round dir (.pre/), a launched round is only waited for
  # (never a second one, never a probe or a sampler restart into an open round), and meta.json is written last: a round dir without it is open
  local label=$1 d="$out/judged/$1" n k P tag="judged-$name-$1" sha envs done_line
  [ -s "$d/meta.json" ] && return 0
  mkdir -p "$d/.pre"
  P=$(p6dir a)
  if [ ! -s "$jr/t0-a-$tag" ]; then
    if [ "$label" = last ]; then probe_link aalast; else probe_link "$label"; fi # raw points per round: reported, not gated
    if [ "$lb_fake" != 1 ] && todo "$label-pre"; then
      sha=$(bx a 60 "cat $P/model.sha256" | tail -n 1)
      [ -n "$sha" ] || die "no model.sha256 on node a"
      echo "$sha" > "$d/.pre/sha"
      for n in a b; do
        gpu_line "$n" before > "$d/.pre/gpu-$n.txt"
        balloon_rc "$n" > "$d/.pre/balloon-$n.txt"
      done
      for n in a b; do gpumem "$n" start > /dev/null; done
      fin
    fi
    [ -s "$d/.pre/sha" ] || bx a 60 "cat $P/model.sha256" | tail -n 1 > "$d/.pre/sha"
    envs="PROMPT_TOKENS=${PROMPT_TOKENS:-2048} GEN_TOKENS=${GEN_TOKENS:-128}"
    [ "$TINY" = 1 ] && envs="PROMPT_TOKENS=64 GEN_TOKENS=16"
    [ "$LOOPBACK" = 1 ] && [ "$lb_fake" = 0 ] && envs="$envs HIDDEN=$P/sc/hidden.bin"
    job_start a "$tag" "env $envs bash scripts/phase6_box.sh judged-round $label $(cat "$d/.pre/sha")"
  fi
  job_wait a "$tag" 'ROUND_DONE rc=[0-9]+' 14400 keep
  done_line=$JOB_LINE
  if todo "$label-post"; then
    if [ "$lb_fake" = 1 ]; then
      for k in cluster.json seg-a.json seg-a.gpu.txt seg-b.json seg-b.gpu.txt; do get a "judged/$label/$k" "$d/$k"; done
    else
      for n in a b; do gpumem "$n" stop > "$d/.pre/peak-$n.txt"; done
      case "$done_line" in *"rc=0"*) ;; *) die "judged round $label failed on node a: $done_line (logs/launch-$tag.log)" ;; esac
      for n in a b; do { cat "$d/.pre/gpu-$n.txt"; gpu_line "$n" after; } > "$d/seg-$n.gpu.txt"; done
      for k in cluster.json seg-a.json seg-b.json; do get a "judged/$label/$k" "$d/$k"; done
      for n in a b; do box_flags "$n" "$d/seg-$n.json" "$(cat "$d/.pre/balloon-$n.txt")" "$(balloon_rc "$n")" "$(cat "$d/.pre/peak-$n.txt")"; done
    fi
    python3 -I -c 'import json, sys; json.dump({"t_start": float(sys.argv[1]), "frozen_sha256": sys.argv[2]}, open(sys.argv[3], "w"))' "$(job_t0 a "$tag")" "${FROZEN_SHA:-}" "$d/meta.json"
    fin
  fi
  rm -rf "$d/.pre"
}

freeze_gate() {
  # a dry run freezes and judges in one session: a re-invoked judged stage reads the hash it froze
  [ "$TINY" = 1 ] && [ -z "${FROZEN_SHA:-}" ] && [ -s "$out/predictions/FROZEN.sha256" ] && FROZEN_SHA=$(awk '{ print $1 }' "$out/predictions/FROZEN.sha256")
  [ -n "${FROZEN_SHA:-}" ] || die "set FROZEN_SHA to the frozen hash: commit the prediction first"
  python3 -I scripts/sc_gates.py freeze --results "$out" --frozen-sha "$FROZEN_SHA" || die "the frozen prediction does not match FROZEN_SHA or a frozen file changed: nothing is judged"
  summ precheck "$out" freeze || die "a pre-freeze rule failed: nothing is judged"
}

# the early A/A (ADR 0091 answer 8): the first two rounds are one pair of the same plan right after warm-up. Read from their files whenever both
# are complete, before any later round; a miss stops the session, and stops it again on every re-invocation
aa_early() {
  [ -s "$out/judged/r1/meta.json" ] && [ -s "$out/judged/r2/meta.json" ] || return 0
  todo aa-early || return 0
  python3 -I scripts/sc_gates.py aa "$out/judged/r1/cluster.json" "$out/judged/r2/cluster.json" "${aa_band[@]}" | tee "$out/judged/aa-early.txt"
  [ "${PIPESTATUS[0]}" = 0 ] || die "early A/A outside the band: the session cannot be clean, abort, fetch and destroy"
  fin
}

st_judged() {
  local k ph
  freeze_gate
  [ "$lb_fake" = 1 ] && [ ! -x "$lb/tetraeder" ] && loopback_tools
  ph=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["prompt"]["fnv1a64"])' "$out/session.json")
  while :; do
    k=$(ls -d "$out"/judged/r[0-9]* 2> /dev/null | wc -l)
    if [ "$k" -ge 1 ] && [ ! -s "$out/judged/r$k/meta.json" ]; then
      say "judged round $k (open: resumed)"
    else
      aa_early
      summ next-round "$out" > /dev/null || break
      k=$((k + 1))
      [ "$k" -le "${MAX_ROUNDS:-8}" ] || break
      say "judged round $k"
    fi
    run_round "r$k"
    summ round "$out/judged/r$k" --prompt-hash "$ph" || say "round $k is unclean: it is rerun, not dropped"
  done
  summ next-round "$out" || true
  say "judged done"
}

st_aalast() {
  freeze_gate
  [ "$lb_fake" = 1 ] && [ ! -x "$lb/tetraeder" ] && loopback_tools
  if [ ! -s "$out/judged/aa-last/meta.json" ]; then
    run_round last
    rm -rf "$out/judged/aa-last"
    mv "$out/judged/last" "$out/judged/aa-last"
  fi
  python3 -I scripts/sc_gates.py aa "$out/judged/r1/cluster.json" "$out/judged/aa-last/cluster.json" "${aa_band[@]}" | tee "$out/judged/aa-last.txt" || true
  say "aalast done: it must be the last run of the judged plan"
}

st_linkend() {
  need_spans
  probe_link end || die "the end link probe failed"
  # the frozen plan priced again with the end probe's curves: only the link differs from the frozen graph
  if todo price; then
    bx a 300 "$(tet) cluster merge --gpu-cap-gib $GPU_CAP_GIB $(p6dir a)/hw-cluster.json --swap-link $(p6dir a)/probe-end.json -o $(p6dir a)/hw-cluster-end.json" | tail -n 1
    get a hw-cluster-end.json "$out/predictions/hw-cluster-end.json"
    price hw-cluster-end.json predict-cluster-end.json > "$out/predictions/predict-end.log" 2>&1 || { cat "$out/predictions/predict-end.log"; die "the end-priced prediction was refused"; }
    tail -n 2 "$out/predictions/predict-end.log"
    get a predict-cluster-end.json "$out/predictions/predict-cluster-end.json" && fin
  fi
  summ link "$out/link/probe-start.json" "$out/link/probe-end.json" || true # raw points, reported
}

st_summary() {
  summ summary "$out"
  if [ "$TINY" = 1 ]; then # a dry run has no verdict: it passes when every rule that applies holds
    python3 -I -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["clean"] else 1)' "$out/verdict-s.json"
    return
  fi
  python3 -I -c 'import json, sys; v = json.load(open(sys.argv[1])); sys.exit(0 if v["verdict"] == "pass" else 1)' "$out/verdict-s.json"
}

# report only, after the summary, never blocks the verdict: the second prompt's prediction and the single-node streamed reference. The node daemons are
# stopped first (their workers hold the GPU). The exit status of the session stays the summary's
second_price() {
  local P tsha ph v r n span
  P=$(p6dir a)
  [ -s "$out/predictions/second-trace.json" ] || { say "no second prompt trace: no second prediction"; return 0; }
  tsha=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["routing_sha256"])' "$out/predictions/second-trace.json")
  ph=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["prompt_fnv1a64"])' "$out/predictions/second-trace.json")
  for n in a b; do
    read -r v r <<< "$(slots_of "$n")"
    span=$(span_of "$n")
    job_start a "rep-replay-$name-$n" "target/release/tetraeder-bench replay --trace $P/rep-second-trace/routing.trace --vram $v --ram $r --policies lru --vram-policy static --layers $span --warm 1 --out $P/replay-p2-$n.json"
  done
  for n in a b; do job_wait a "rep-replay-$name-$n" "" 1800 soft && job_ok || return 1; done
  if todo second-price; then
    bx a 600 "$(tplan) predict --cluster $P/judged-plan.toml --hw $P/hw-cluster.json --layout $P/layout.json --tier-replay $(span_of a)=$P/replay-p2-a.json --tier-replay $(span_of b)=$P/replay-p2-b.json --trace-sha256 $tsha --prompt-hash $ph --prompt $ptok --gen $pgen --out $P/predict-cluster-p2.json" | tail -n 2
    get a predict-cluster-p2.json "$out/predictions/predict-cluster-p2.json"
    fin
  fi
}

reference_run() {
  local P line
  P=$(p6dir a)
  job_start a "rep-ref-$name" "env RN=$name-na ROUND_FILE=$P/reference-r1.json HIDDEN_AT=$(end_of a) EMULATE_RAM_GB=${EMULATE_RAM_GB:-64} bash scripts/phase6_report_box.sh reference"
  job_wait a "rep-ref-$name" 'REPORT_DONE rc=[0-9]+' 3600 soft || { say "the single-node reference did not finish: $JOB_LINE (report only)"; return 0; }
  line=$JOB_LINE
  case "$line" in *"rc=0"*) get a reference-r1.json "$out/reference/r1.json" ;; *) say "the single-node reference failed: $line (report only)" ;; esac
}

st_report() {
  local n
  [ "$TINY" = 1 ] && return 0
  [ "$LOOPBACK" = 1 ] && { say "loopback: no 235B, no report-only runs"; return 0; }
  need_spans
  if todo clock; then # decided once: a re-invocation later would find the clock shorter
    clock_check report > /dev/null || clock_check report > "$jr/report-skipped"
    fin
  fi
  [ -e "$jr/report-skipped" ] && { say "report skipped: the clock is short ($(cat "$jr/report-skipped"))"; return 0; }
  say "report only: the daemons are stopped, then the second prompt's prediction and the single-node reference"
  if todo stop-nodes; then
    for n in a b; do bx "$n" 60 "bash scripts/phase6_box.sh stop node" | tail -n 1; done
    fin
  fi
  # the custom commands run as box jobs too (they can outlast a call)
  if [ -n "${SECOND_PREDICT_CMD:-}" ]; then
    job_start a "rep-p2cmd-$name" "env PRED_OUT=$(p6dir a)/predict-cluster-p2.json bash -c '$SECOND_PREDICT_CMD'"
    { job_wait a "rep-p2cmd-$name" "" 3600 soft && job_ok && get a predict-cluster-p2.json "$out/predictions/predict-cluster-p2.json"; } \
      || say "the second-prompt prediction was not written (report only)"
  else
    second_price || say "the second-prompt prediction failed (report only)"
  fi
  if [ -n "${REFERENCE_CMD:-}" ]; then
    job_start a "rep-refcmd-$name" "env ROUND_FILE=$(p6dir a)/reference-r1.json bash -c '$REFERENCE_CMD'"
    { job_wait a "rep-refcmd-$name" "" 14400 soft && job_ok && get a reference-r1.json "$out/reference/r1.json"; } \
      || say "the single-node reference was not written (report only)"
  else
    reference_run
  fi
  summ summary "$out" > /dev/null || true # the verdict does not read them; the report tables do
  return 0
}

# the dry run on the boxes themselves, before anything is downloaded: every stage of the judged flow on the tiny sharded MoE with the real binaries
# (release, CUDA), its own results name and its own work dir on each box (/root/p6-dry: the keys and the models folder are links to the session's, so
# the daemons `setup` started serve it; nothing else is shared), wiped after, pass or fail. No balloon (the tiny model needs none): run it before
# the `budget` stage so the balloon is not held yet
st_dryrun() {
  [ "$TINY" = 1 ] && die "dryrun inside a dry run"
  local rn="${DRYRUN_NAME:-$name-dryrun}" rr="${RESULTS_ROOT:-$repo/bench/results}" b drc=0 dp=/root/p6-dry
  local dstages="${DRYRUN_STAGES:-budget plan linkgate fetch calib predict judged aalast linkend summary}"
  if [ "$lb_fake" = 1 ]; then
    rm -f "$out/dryrun.json"
    say "loopback (stand-in tools): the dry run is the stand-in, no nested session"
  else
    # the work dirs are made once; the nested session is re-entrant like this one (its own driver/ journal, this call's deadline) and a
    # running answer (75) of it is this stage's; the wipe comes only after it ended. DRYRUN_REDO=1 starts a finished dry run again
    if [ "${DRYRUN_REDO:-0}" = 1 ] && [ -e "$jr/dryrun-rc" ]; then
      grep -v '^dryrun/' "$journal" > "$journal.tmp" 2> /dev/null; mv -f "$journal.tmp" "$journal"
      rm -f "$jr/dryrun-rc"
    fi
    if todo prepare; then
      rm -f "$out/dryrun.json" "$jr/dryrun-rc"
      say "dry run on the tiny sharded MoE, real binaries on both boxes, stages: $dstages (results $rn, work dir $dp)"
      rm -rf "${rr:?}/${rn:?}"
      # the dry run has no gates stage of its own; the round's box flags read the co-tenant reading of this session's gates (same boxes)
      mkdir -p "$rr/$rn/gates" && cp -r "$out/gates/." "$rr/$rn/gates/"
      for b in a b; do
        bx "$b" 120 "rm -rf $dp /root/tetraeder/bench/results/$rn-n* && mkdir -p $dp && ln -sfn /root/p6/models $dp/models && ln -sfn /root/p6/keys $dp/keys && cp /root/p6/cluster.toml /root/p6/a.pem /root/p6/b.pem $dp/" | tail -n 1
      done
      fin
    fi
    if [ ! -s "$jr/dryrun-rc" ]; then
      env TINY=1 EMULATE_RAM_GB=0 P6_ROOT="$dp" RESULTS_NAME="$rn" STAGES="$dstages" PROBE_REPEATS="${DRYRUN_PROBE_REPEATS:-3}" PLAN_PROBE_REPEATS="${DRYRUN_PROBE_REPEATS:-3}" \
        LINK_GATE_WAIT_S="${DRYRUN_GATE_WAIT_S:-20}" bash "$repo/scripts/phase6_exit_s.sh" || drc=$?
      [ "$drc" = "$RUNNING" ] && yield_now "the nested dry run ($rn)"
      echo "$drc" > "$jr/dryrun-rc"
    fi
    drc=$(cat "$jr/dryrun-rc")
    if todo cleanup; then
      for b in a b; do # what the dry run left on the box that explains a failure, then the box is clean
        [ "$drc" = 0 ] || { bx "$b" 120 "tar czf /root/p6-dry-logs.tgz -C $dp logs judged 2> /dev/null; true" | tail -n 1; get "$b" ../p6-dry-logs.tgz "$rr/$rn/boxlogs-$b.tgz" || true; }
        bx "$b" 60 "rm -rf $dp /root/p6-dry-logs.tgz" | tail -n 1
      done
      fin
    fi
    [ "$drc" = 0 ] || die "the dry run failed: fix it before the 142 GB download (its logs: $rr/$rn)"
  fi
  # the pass is a file: the real summary of the dry run's session says every rule that applies holds (clean) and the judged round left one segment
  # file per node. The download stage refuses without it, on both boxes of this session
  python3 -I - "$out/dryrun.json" "$rr/$rn" "$rn" "${ID_A:-loopback}" "${ID_B:-loopback}" "$lb_fake" "$dstages" << 'EOF' || die "the dry run left no clean summary and judged round of both nodes: no download"
import json, os, sys, time
dst, res, rn, ida, idb, fake, stages = sys.argv[1:8]
nodes = [n for n in ("a", "b") if fake == "1" or os.path.exists(f"{res}/judged/r1/seg-{n}.json")]
v = {}
if fake != "1":
    try:
        v = json.load(open(f"{res}/verdict-s.json"))
    except (OSError, ValueError):
        pass
ok = nodes == ["a", "b"] and (fake == "1" or (v.get("tiny") is True and v.get("clean") is True and v.get("verdict") == "no verdict"))
json.dump({"passed": ok, "name": rn, "nodes": nodes, "boxes": {"a": ida, "b": idb}, "t": time.time(), "stand_in": fake == "1", "stages": stages.split(),
           "rules": len(v.get("rules") or []), "failed_rules": [r["name"] for r in v.get("rules") or [] if not r["ok"]]}, open(dst, "w"), indent=2)
sys.exit(0 if ok else 1)
EOF
  say "dryrun passed ($rn)"
}

check_order() {
  local s seen=0
  for s in $stages; do
    declare -F "st_$s" > /dev/null || die "unknown stage $s"
    [ "$seen" = 1 ] && [ "$s" = judged ] && die "judged after aalast: the A/A last must be the last run of the plan"
    [ "$s" = aalast ] && seen=1
  done
}
check_order
rc=0
for s in $stages; do
  # a stage that finished in an earlier call is not walked again (the summary, which only reads files, always is)
  [ "$s" != summary ] && grep -qxF "stage/$s" "$journal" 2> /dev/null && { say "STAGE $s: done earlier"; continue; }
  say "STAGE $s"
  cur_stage=$s
  "st_$s" || rc=$?
  [ "$rc" = 0 ] && echo "stage/$s" >> "$journal"
done
exit "$rc"
