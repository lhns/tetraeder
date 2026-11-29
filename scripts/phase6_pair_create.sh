#!/usr/bin/env bash
# Case S: find a pair and create both boxes (pairs left the market within minutes on 2026-11-26). Every call is short: the driver shell
# can be killed at any time, so the creates run detached and the calls only read their logs.
#   bash scripts/phase6_pair_create.sh OUT_DIR           find, start both creates, wait up to PAIR_CREATE_WAIT_S (80) for both rents
#   bash scripts/phase6_pair_create.sh status OUT_DIR    one check of the create logs (wait PAIR_CREATE_WAIT_S, default 0)
#   bash scripts/phase6_pair_create.sh ready OUT_DIR     both boxes have an UP endpoint (taxameter endpoint --id)
#   bash scripts/phase6_pair_create.sh lone OUT_DIR      host checks (when the box is up) and destroy of the one rented box, once
# The first call runs scripts/phase6_pair_finder.py (TETRAEDER_PLAN_BIN, default C:/tt/debug/tetraeder-plan.exe), takes the first
# plannable pair without a "RAM under 64 GB" flag and starts both creates through scripts/sc_offers.sh (--download-gb 150, disk 230, the
# 0.90 cap), each with --gpu of its class and --ports 7000, the second with --allow-second. OUT_DIR/creates-started is written first, so
# a later call never runs the finder or a create again. Logs: OUT_DIR/create-{a,b}.log end with "CREATE_EXIT rc=N"; OUT_DIR/create-{a,b}.rc
# holds N. The creates keep running (wait_ready) after the call returns. A box is rented once its log has "[ID] created instance".
# Exit 0: both rented; OUT_DIR/pair.env (ID_A ID_B T_CREATED_A T_CREATED_B OFFER_A OFFER_B) is printed. Exit 3: no pair. Exit 4: one
# rented, the other create exited without: run `lone`. Exit 5: neither rented. Exit 6: pending, call `status` (or `ready`, `lone`) again.
# The API key never passes through here: taxameter reads it from its file.
# Test hooks: PAIR_FINDER_CMD (bash code run instead of the finder, $1 = OUT_DIR, writes OUT_DIR/pairs.json); `uv` comes from PATH.
set -u
cd "$(dirname "$0")/.." || exit 1
mode=create
case "${1:-}" in status | ready | lone) mode=$1; shift ;; esac
outd="${1:?usage: phase6_pair_create.sh [status|ready|lone] OUT_DIR}"
mkdir -p "$outd"
py="${PYTHON:-.venv/Scripts/python.exe}"
[ -x "$py" ] || py=python3
export TETRAEDER_PLAN_BIN="${TETRAEDER_PLAN_BIN:-C:/tt/debug/tetraeder-plan.exe}"
marker="$outd/creates-started"

# a box is rented once taxameter logs "created instance", even when its create failed later (waiting for ssh)
id_of() { grep -oE '\[[0-9]+\] created instance' "$1" 2> /dev/null | head -n 1 | tr -dc '0-9'; }
exited() { [ -f "$outd/create-$1.rc" ] || grep -q '^CREATE_EXIT rc=' "$outd/create-$1.log" 2> /dev/null; }
rc_of() { # rc_of a|b: the create's exit code, from the rc file or the log sentinel
  if [ -f "$outd/create-$1.rc" ]; then tr -dc '0-9' < "$outd/create-$1.rc"; else grep -oE '^CREATE_EXIT rc=[0-9]+' "$outd/create-$1.log" | tail -n 1 | tr -dc '0-9'; fi
}

state() { # one look at the logs: 0 pair.env written, 4 lone box, 5 none rented, 6 pending
  local xa xb
  xa=0 xb=0
  exited a && xa=1
  exited b && xb=1 # exit flags first: a create that exited without an id then has none
  ia=$(id_of "$outd/create-a.log") ib=$(id_of "$outd/create-b.log")
  # shellcheck disable=SC1090
  . "$marker"
  if [ -n "$ia" ] && [ -n "$ib" ]; then
    printf 'ID_A=%s\nID_B=%s\nT_CREATED_A=%s\nT_CREATED_B=%s\nOFFER_A=%s\nOFFER_B=%s\n' "$ia" "$ib" "$TA" "$TB" "$OFFER_A" "$OFFER_B" > "$outd/pair.env.tmp"
    mv "$outd/pair.env.tmp" "$outd/pair.env"
    return 0
  fi
  if [ -n "$ia" ] && [ "$xb" = 1 ]; then return 4; fi
  if [ -n "$ib" ] && [ "$xa" = 1 ]; then return 4; fi
  if [ -z "$ia" ] && [ -z "$ib" ] && [ "$xa" = 1 ] && [ "$xb" = 1 ]; then return 5; fi
  return 6
}

report() { # wait up to $1 s for a final state, print it, exit with it
  local end rc
  end=$((SECONDS + $1))
  while :; do
    state && rc=0 || rc=$?
    [ "$rc" != 6 ] && break
    [ "$SECONDS" -ge "$end" ] && break
    sleep 1
  done
  case "$rc" in
    0) cat "$outd/pair.env" ;;
    4) echo "[$(date +%T)] one box rented, the other create exited: run lone" ;;
    5) echo "[$(date +%T)] neither create rented a box" ;;
    6) echo "[$(date +%T)] pending: a create has neither rented nor exited; call status again" ;;
  esac
  tail -n 2 "$outd/create-a.log" "$outd/create-b.log" 2> /dev/null
  exit "$rc"
}

endpoint_up() { # endpoint_up ID: 0 when taxameter lists an UP endpoint for the box
  uv run taxameter endpoint --id "$1" 2> /dev/null | grep -qw UP
}

# the lone box is not held for a partner, but its first-SSH host checks are read before the destroy (scripts/phase6_scout.py check:
# sockets, NUMA nodes, power limit, memory.max, cuda), so a rented box still teaches the pass or skip list; a box whose create did not
# finish (SSH or pull stall) is destroyed unchecked. The destroy runs whatever the check does
lone_destroy() { # lone_destroy ID CHECK(1|0) MACHINE LOG
  local host
  if [ "$2" = 1 ]; then
    host=$(grep -oE 'created instance on host [0-9]+' "$4" | head -n 1 | tr -dc '0-9')
    echo "[$(date +%T)] only box $1 came up: host checks, then destroy (never hold one for a partner)"
    "$py" scripts/phase6_scout.py check --id "$1" --out "$outd/lone" --host "${host:-unknown}" --machine "${3:-unknown}" | tail -n 8
  else
    echo "[$(date +%T)] box $1 rented but its create did not finish or is 10 min old without SSH: destroyed unchecked"
  fi
  uv run taxameter destroy --id "$1" --yes --force | tail -n 2
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "destroy of $1 failed: call lone again"; exit 1; fi
  echo "box $1 destroyed $(date +%T)" > "$outd/lone.done"
}

case "$mode" in
  ready)
    [ -f "$outd/pair.env" ] || { echo "no pair.env yet: call status"; exit 6; }
    # shellcheck disable=SC1091
    . "$outd/pair.env"
    n=0
    for id in "$ID_A" "$ID_B"; do
      if endpoint_up "$id"; then echo "box $id: UP"; n=$((n + 1)); else echo "box $id: down"; fi
    done
    [ "$n" = 2 ] && exit 0
    exit 6
    ;;
  lone)
    if [ -f "$outd/lone.done" ]; then cat "$outd/lone.done"; exit 0; fi
    [ -f "$marker" ] || { echo "no creates-started marker: nothing to clean up"; exit 2; }
    state && src=0 || src=$?
    case "$src" in 0) echo "both rented: not a lone box"; exit 2 ;; 5) echo "neither rented: nothing to destroy"; exit 5 ;; esac
    if [ -n "$ia" ]; then side=a id=$ia m=$MACHINE_A t0=$TA; else side=b id=$ib m=$MACHINE_B t0=$TB; fi
    log="$outd/create-$side.log"
    if exited "$side"; then
      if [ "$(rc_of "$side")" = 0 ]; then lone_destroy "$id" 1 "$m" "$log"; else lone_destroy "$id" 0 "$m" "$log"; fi
    elif [ $(($(date +%s) - t0)) -ge 600 ]; then
      lone_destroy "$id" 0 "$m" "$log"
    elif endpoint_up "$id"; then
      lone_destroy "$id" 1 "$m" "$log"
    else
      echo "[$(date +%T)] box $id not up yet: call lone again"
      exit 6
    fi
    exit 0
    ;;
  status)
    if [ -f "$outd/pair.env" ]; then cat "$outd/pair.env"; exit 0; fi
    [ -f "$marker" ] || { echo "no creates-started marker: run without status first"; exit 2; }
    report "${PAIR_CREATE_WAIT_S:-0}"
    ;;
esac

# default command: with the marker present it is `status`, never a second finder run or create
if [ -f "$outd/pair.env" ]; then cat "$outd/pair.env"; exit 0; fi
[ -f "$marker" ] && report "${PAIR_CREATE_WAIT_S:-80}"

echo "[$(date +%T)] pair finder"
# shellcheck disable=SC2086 # PAIR_FINDER_ARGS: extra finder flags, word split (e.g. --skip-hosts H for an offer taxameter cannot find this session)
if [ -n "${PAIR_FINDER_CMD:-}" ]; then
  bash -c "$PAIR_FINDER_CMD" _ "$outd" | tail -n 4
else
  "$py" scripts/phase6_pair_finder.py --out "$outd/pairs.json" ${PAIR_FINDER_ARGS:-} | tail -n 4
fi
pick=$("$py" -I -c '
import json, sys
d = json.load(open(sys.argv[1]))
for p in d.get("pairs", []):
    if p.get("plannable") and not any("RAM under 64 GB" in f for f in p.get("flags", [])):
        print(" ".join(b["id"] + "|" + b["gpu_name"].replace(" ", "_") + "|" + str(b.get("machine_id") or "") for b in p["boxes"]))
        break
' "$outd/pairs.json") || exit 3
[ -n "$pick" ] || { echo "[$(date +%T)] no pair without a RAM flag: nothing created"; exit 3; }
read -r pa pb <<< "$pick"
IFS='|' read -r oa ga ma <<< "$pa"
IFS='|' read -r ob gb mb <<< "$pb"
ga=${ga//_/ } gb=${gb//_/ }
# the finder's offer ids rotate within seconds (2026-11-26: both ids gone 13 s later); one `offers` listing of both classes records
# each current id's machine in .vast/offers.json (taxameter ADR 0013), the creates take the id the finder's machine has now, and
# `create --offer` follows that machine if it rotates again. Same machine, same filters and caps: no rule changes
bash scripts/sc_offers.sh offers --gpu "$ga,$gb" --top 500 > "$outd/offers.log" 2>&1
cur() { # cur MACHINE FALLBACK_ID GPU: the listed offer id of that machine now, else the finder's, recorded under its machine
  # one Vast search returns a varying subset of the market, so the listing may miss a machine the finder's merged reads saw; recorded
  # in taxameter's map (ADR 0013 format), `create --offer` follows it with a search on that machine id (same filters and caps)
  "$py" -I -c '
import json, sys
p, m, fb, g = sys.argv[1:5]
try:
    d = json.load(open(p))
except (OSError, ValueError):
    d = {}
hit = next((k for k, v in d.items() if str(v.get("machine_id")) == m), None) if m else fb
if hit is None:
    d[fb] = {"machine_id": m, "num_gpus": 1, "gpu_name": g}
    json.dump(d, open(p, "w"))
print(hit or fb)
' "${VAST_STATE_DIR:-.vast}/offers.json" "$1" "$2" "$3" 2> /dev/null || echo "$2"
}
oa=$(cur "$ma" "$oa" "$ga") ob=$(cur "$mb" "$ob" "$gb")
echo "[$(date +%T)] pair: a $oa ($ga), b $ob ($gb); both creates now"
ta=$(date +%s) tb=$(date +%s)
printf 'OFFER_A=%q\nOFFER_B=%q\nMACHINE_A=%q\nMACHINE_B=%q\nGPU_A=%q\nGPU_B=%q\nTA=%s\nTB=%s\n' "$oa" "$ob" "$ma" "$mb" "$ga" "$gb" "$ta" "$tb" > "$marker"
# detached (setsid when there), so a killed driver shell does not take the creates with it; the sentinel and rc file mark the exit
# shellcheck disable=SC2016 # expanded by the inner bash
runner='out=$1; side=$2; shift 2; bash scripts/sc_offers.sh create "$@" > "$out/create-$side.log" 2>&1; rc=$?
echo "CREATE_EXIT rc=$rc" >> "$out/create-$side.log"; echo "$rc" > "$out/create-$side.rc"'
detach() {
  if command -v setsid > /dev/null 2>&1; then
    setsid bash -c "$runner" _ "$@" < /dev/null > /dev/null 2>&1 &
  else
    nohup bash -c "$runner" _ "$@" < /dev/null > /dev/null 2>&1 &
  fi
}
detach "$outd" a --offer "$oa" --gpu "$ga" --ports 7000
detach "$outd" b --offer "$ob" --gpu "$gb" --ports 7000 --allow-second
report "${PAIR_CREATE_WAIT_S:-80}"
