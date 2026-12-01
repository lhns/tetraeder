# Session phase6-exit-s-20261201n (Case S rerun, attempts n, o and p): one scout skipped, the same-country pair passes the gates, bulk screen fails, no verdict

- Status: null, no verdict. 0 of 2 download attempts used. Times local (UTC+1), 2026-12-01.
- Rule: ADR 0091 Case S, ADR 0092 rerun rules, `docs/notes/phase6-rule-changes.md` (rows of 11-30 and 12-01: same-country first, clock spare above the balloon fill, the scout box as box a); scripts at main 567ee495 to ea1f4995.
- Search: `PAIR_FINDER_ARGS=--pass-only bash scripts/phase6_pair_create.sh runs/case-s-n` every 30 min from 14:20; no pair until 18:17. Credit 14.38 USD at 14:14, 13.02 USD at 19:50 (it lags).

## Scouts (attempt n)

| Time | Box | Result |
|---|---|---|
| 14:24 | 63510058, host 623721 machine 151581 (RTX 3090, Xeon Gold 6330N) | stall: no SSH within 10 min, destroyed 14:34 |
| 14:58 | 63514903, same machine, `--keep-on-pass` | 1 socket, 1 NUMA node, power 280 of 350 W: FAIL; destroyed 15:00. Host 623721 on the skip list (main df9ac791); `scout-623721-151581.json` |

## The pair (attempts o and p)

- Pair at 18:17, the only pass-only one, both in Japan (`same_country`): a box 63545395, host 45726 machine 7543 (RTX 3090, Ryzen 9 5950X), 0.437 USD/h; b box 63545463, host 43425 machine 13475 (RTX 3090, EPYC 7K62), 0.718 USD/h. `pair.env` creation epochs from the 18:20 creates.
- a reached SSH at 18:31, just past 10 min; b at 18:22. `provision --models ,` on both: `cuda: ok`.
- Attempt o (`bench/results/phase6-exit-s-20261201o`, kept as evidence): the gates calls at the default 50 s budget each spent about 55 s before `STAGE` on this machine and returned at "launch on b" without a step, so neither box ran a busy process. The taxameter watchdog stopped b at 18:47 (idle 20 min) and a at 18:56 (idle 20 min); the gates job on a then failed ("not done in 900 s"), which ends the stage under that name.
- Fix (advisor, delegated by the owner 2026-12-01): `[box] busy` in `taxameter.toml` also matches `scripts/phase6_box.sh`, `sc_box.sh`, `sc_balloon.sh` and `fetch_exit_model.sh` (main 57668d30; that commit also deleted 14 committed `bench/results` files from stale worktree state, restored in ea1f4995); both boxes started again and provisioned again; every stage call with `P6_CALL_BUDGET_S=200`.
- Attempt p (`bench/results/phase6-exit-s-20261201p`):

| Time | Stage | Result |
|---|---|---|
| 19:28 to 19:35 | gates | pass on both: power at default (a 390 of 390 W, b 420 of 420 W), idle, one NUMA node, co-tenant |
| 19:35 to 19:41 | bulk | FAIL: a->b 0.33, 0.33, 0.36 s per 64 MiB; b->a 5.79, 0.32, 0.34 s; the prediction would move +0.289 between the fastest and the slowest repeat, against 0.08 (`link/bulk.json`) |
| 19:41 to 19:50 | wrapup | fetch b rc 0; fetch a could not reach the box (stopped again by the watchdog at 19:41, idle 24 min); `phase6_fetch_check.py --stage-reached bulk` ok on the local files; both destroyed 19:49 and 19:50 |

## Findings

- The same-country pair has a fast link (about 1.6 Gbit/s each way), and both bulk failures of host 43425 (attempt m with 79466, attempt p with 45726) were one slow b->a transfer among three, with 43425 as b both times. A slow first transfer from 43425 could be a host property; not ruled on.
- The busy pattern did not take: box a was stopped at 19:41 as idle for 24 min although its gates job ran 19:29 to 19:33 after the re-provision with the new pattern. A likely cause (not verified) is the on-box watchdog keeping the environment it started with; provision reported "watchdog=1 mode=nohup" and did not restart it.
- A stage call's budget counts from the driver's start, which takes about 55 s on this machine before the first step, so at 50 s a call never runs a step.
- The clock at 19:24 (box a 64 min old): gates to the end 160 min padded, 224 of 240; with the two longer balloon fills on 43425 (about 9 min each) a download had to start by about 20:37, so this pair could not have reached a verdict.
- Validator question (`planner-validator-per-layer-sizes`, held): its pick moved to a 0..46 / b 46..94 because `stage_memory` and `validate.rs` charge each slot arena as slots x layers x the stage's largest expert; by real per-layer sums the main pick a 0..44 / b 44..94 fits (b RAM cache 54.70 GB against a 56.98 GB limit, a GPU 16.09 GB, b GPU 18.23 GB). Diagnostic test on branch `diag-cut` (e416c10c), never compiled (the build was reaped).

## Spend

- About 1.45 USD: two scouts (about 0.10) and the pair from 18:20 to 19:50 (about 1.16 USD/h running, part of it stopped).
