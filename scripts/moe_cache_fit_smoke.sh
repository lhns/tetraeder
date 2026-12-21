#!/usr/bin/env bash
# Smoke for llama.cpp's --moe-cache-fit (#34318) at the baseline build, on Qwen3-30B-A3B Q4_K_M, before the 142 GB
# download of the beyond-RAM pairing (ADR 0095, node bench-moe-cache-fit-pair). About 10 min on a 3090 with the model
# on disk (18.6 GB download otherwise). It checks that the picker runs in llama-server, picks a cache and a load mode,
# and that the run it describes ("same as:" line) gives a result; it does not measure anything for a verdict.
#   uv run taxameter run --id <id> scripts/moe_cache_fit_smoke.sh
# Env: FIT_TARGET (MiB margin, passes -fitt; default free VRAM - 12000, so the 30B does not fit and gets a cache),
# CTX (8192), PREFILL (4096), DECODE (64), RESULTS_DATE, LLAMA_BASELINE_SERVER. Output:
# bench/results/<date>/moe-cache-fit-smoke/{fit.json,tuned-as-picked.json,summary.json}; exit 0 only if both runs are ok.
exec 8> /root/tetraeder_moe_cache_fit_smoke.lock; flock -n 8 || exit 0
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs/vast
out="$PWD/bench/results/${RESULTS_DATE:-$(date +%Y%m%d)}/moe-cache-fit-smoke"
mkdir -p "$out"
gguf="$PWD/${TETRAEDER_MODELS_DIR:-.hf_cache}/Qwen__Qwen3-30B-A3B-GGUF/Qwen3-30B-A3B-Q4_K_M.gguf"
if [ ! -s "$gguf" ]; then
  TAXAMETER_DIR="$PWD" bash "${TAXAMETER_HOME:-/root/.taxameter}/box.sh" models \
    "Qwen/Qwen3-30B-A3B-GGUF:Qwen3-30B-A3B-Q4_K_M.gguf" 8>&-
fi
[ -s "$gguf" ] || { echo "moe-cache-fit-smoke: no model at $gguf" >&2; exit 4; }
prompt=/root/exit_prompt.txt
[ -f "$prompt" ] || cp bench/prompts/exit_prompt.txt "$prompt"
threads=$(bash scripts/cpu_quota.sh)
free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
fit_target="${FIT_TARGET:-$((${free_mib:-24000} - 12000))}"
[ "$fit_target" -ge 1024 ] || fit_target=1024
export PREFILL="${PREFILL:-4096}" DECODE="${DECODE:-64}" LLAMACPP_CACHE_WORK="$PWD/runs/vast/llamacpp_cache"
echo "[$(date +%T)] fit arm: threads $threads, margin $fit_target MiB (free $free_mib MiB)"
# the cache size and share arguments are ignored in the picker's mode
MOE_CACHE_FIT=1 FIT_TARGET="$fit_target" bash scripts/llamacpp_cache.sh "$gguf" "$threads" 0 0 "${CTX:-8192}" "$prompt" "$out/fit.json" 8>&-
rc_fit=$?
# the picker's own command line, run by hand: the two should agree within noise, and it shows the line is valid
read -r mib share mode ub < <(python3 -I - "$out/fit.json" << 'PY'
import json, sys
try:
    p = json.load(open(sys.argv[1])).get("moe_cache_fit", {}).get("picked", {})
except (OSError, ValueError):
    p = {}
if p.get("cache_mib"):
    print(p["cache_mib"], p.get("cpu_share", 0), p.get("load_mode", "auto"), p.get("ubatch", 2048))
PY
)
rc_hand=99
if [ -n "${mib:-}" ]; then
  echo "[$(date +%T)] hand arm with the picked arguments: $mib MiB, share $share, -lm $mode, -ub $ub"
  LOAD_MODE="$mode" UBATCH="$ub" bash scripts/llamacpp_cache.sh "$gguf" "$threads" "$mib" "$share" "${CTX:-8192}" "$prompt" "$out/tuned-as-picked.json" 8>&-
  rc_hand=$?
fi
python3 -I - "$out" "$rc_fit" "$rc_hand" << 'PY'
import json, sys
out, rc_fit, rc_hand = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
def load(n):
    try:
        return json.load(open(f"{out}/{n}.json"))
    except (OSError, ValueError):
        return {}
fit, hand = load("fit"), load("tuned-as-picked")
picked = fit.get("moe_cache_fit", {}).get("picked", {})
ok = bool(rc_fit == 0 and fit.get("ok") and picked.get("cache_mib") and rc_hand == 0 and hand.get("ok"))
s = {"ok": ok, "rc_fit": rc_fit, "rc_hand": rc_hand, "picked": picked, "same_as": fit.get("moe_cache_fit", {}).get("same_as"),
     "fit_decode_tok_s": fit.get("decode_tok_s"), "hand_decode_tok_s": hand.get("decode_tok_s"),
     "server": fit.get("server_version"), "baseline_pin": fit.get("baseline_pin")}
json.dump(s, open(f"{out}/summary.json", "w"), indent=1)
print(json.dumps(s))
sys.exit(0 if ok else 1)
PY
