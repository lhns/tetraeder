# Session phase6-exit-s-20261130m (Case S rerun, attempt m): first pass-only pair, gates pass, bulk screen fails, no verdict

- Status: null, no verdict. The first pair of two pass-list machines passed the gates and failed the bulk screen; both destroyed before the build and the download (0 of 2 download attempts used).
- Rule: ADR 0091 Case S, ADR 0092 rerun rules, `docs/notes/phase6-rule-changes.md`; scripts at main 63644f9a, stage by stage (`STAGES=gates`, then `STAGES=bulk`, `bash scripts/phase6_exit_s.sh`, each call under 100 s). Times local (UTC+1).
- Pair (`PAIR_FINDER_ARGS=--pass-only bash scripts/phase6_pair_create.sh`, both creates at 18:53, disk_gb 230, `--ports 7000`, the only pass-only pair listed; bulk 1388 Mbit/s expected):
  - a: box 63365009, host 79466 machine 41880 (Quebec, CA), RTX 3090, 0.443 USD/h all-in; `cuda: ok` 18:56.
  - b: box 63365016, host 43425 machine 13475 (Japan, JP), RTX 3090, 0.718 USD/h all-in; `cuda: ok` 18:56.

## Stages

| Time | Stage | Result |
|---|---|---|
| 18:54 | ready | both boxes up |
| 18:55 | gates | refused: `/root/tetraeder` missing, the boxes were not provisioned (no journal entry, rerun under the same name) |
| 18:55 to 18:56 | `taxameter provision --models ,` on both | `cuda: ok` on both |
| 18:56 to 18:59 | gates | pass on both: power at default (a 350 of 350 W, b 420 of 420 W), idle, one NUMA node, co-tenant (`gates/`) |
| 18:59 to 19:01 | bulk | FAIL: 3 x 64 MiB each way, a->b 5.78 to 5.97 s, b->a 6.37, 9.62, 6.46 s; the prediction would move +0.113 between the fastest and the slowest repeat, against 0.08 (`link/bulk.json`) |
| 19:01 to 19:04 | wrapup | `taxameter fetch` both (rc 0); destroyed 19:03 (a) and 19:04 (b) |

## Findings

- First Case S pair past the gates since the pass list began (attempts d to k failed at the gates or before). Machine 41880 passed its gates again.
- The bulk screen failed on a single slow b->a transfer (9.62 s against about 6.4); a->b was steady. One slow transfer is not a host property: no host is skipped (advisor, delegated by the owner 2026-11-30). The pair spans Quebec and Japan.
- `phase6_pair_create.sh` rents and waits for SSH but does not provision; the driver needs `taxameter provision --id <id> --models ,` on both boxes before `gates` (about 3 min).
- `phase6_fetch_check.py --stage-reached gates` asks for `session.json`, which the driver writes only in `setup`, so a pair that ends at `gates` or `bulk` cannot pass it. The fetch was verified by hand instead (advisor, delegated by the owner 2026-11-30): both fetches rc 0, `gates/a` and `gates/b` complete, `link/bulk.json`, `link/bulk-runs.json` and `driver/steps.txt` readable. Node `cluster-fetch-check-early-stop`.
- Box b before its destroy: MemTotal 1052 GB, MemAvailable 1032 GB, memory.max 1034 GB; a 32 GB touch took 17.5 s (1.83 GB/s), so the about 970 GB balloon fills in about 9 min (the clock assumes 1.6 min for `budget` and `rebudget`).

## Spend

- About 0.20 USD (two boxes, 10 min each, 1.16 USD/h together). Credit 14.39 USD at 19:04, no instances.
