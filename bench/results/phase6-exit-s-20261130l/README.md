# Session phase6-exit-s-20261130l (Case S rerun, attempt l): scouts, one pass, no verdict

- Status: null, no verdict. Search and scouts in the afternoon of 2026-11-30 (times local, UTC+1); one new machine on the pass list. `scripts/phase6_exit_s.sh` did not run here (the pair it made possible is attempt m, `bench/results/phase6-exit-s-20261130m`).
- Rule: ADR 0091 Case S, ADR 0092 rerun rules, `docs/notes/phase6-rule-changes.md`; scripts at main a0fbc4ab (the stage-by-stage driver, `cluster-case-s-reap-proof`). Credit 14.68 USD at 11:55, no instances.

## Reads and probes

| Time | Action | Result |
|---|---|---|
| 11:56 | finder `--pass-only` | 25 offers, 0 static passes |
| 14:27 | finder `--pass-only`, `--scout` | 27 offers, 1 static pass: 43425 machine 13475 (RTX 3090, EPYC 7K62, 0.848 USD/h), a scout candidate |
| 14:29 | scout probe 43425/13475, box 63330682 | stall: no SSH within the 10 min rule, destroyed 14:39 by the probe (one stall, no host property) |
| 15:41 | finder `--pass-only`, `--scout` | no pair; 43425/13475 again the only scout candidate |
| 15:41 | scout probe 43425/13475, box 63340447 | rented and up at 15:42; the probe's local shell was then killed by Claude Code's low-memory reaper before its checks. Recovered by hand (advisor, delegated by the owner 2026-11-30): `phase6_scout.py check` on the box, raw checks at 15:43 and with `cuda` at 15:46, PASS; destroyed 15:47 |
| 15:42 | the finder's scout read | it also listed the pair 45726/7543 plus 43425/13475 (both Japan), a pass-only pair once 43425 is on the list |
| 15:53, 16:06, 16:27, 17:44 | `phase6_pair_create.sh` (`--pass-only`) | no pair: 43425 off the market after its box was destroyed at 15:47; 45726 on offer |

Result file: `scout-43425-13475.json` (1 socket, 1 NUMA node, 420 of 420 W, memory.max 1034310123520 B, `cuda: ok`).

## Findings

- Host 43425 machine 13475 joins the pass list as `scout` (main 63644f9a). Its memory.max (1034 GB) is a real container cap, 1.0065 times the offer's 1027.495 GB like the other machines; a 64 GB balloon on it holds about 970 GB, which breaks no rule (64 GB is a floor; advisor, delegated by the owner 2026-11-30). Attempt m measured MemAvailable 1032 GB and a 32 GB touch at 1.83 GB/s, so one fill takes about 9 min against the clock's 1.6.
- A machine whose box was just destroyed left the market for about an hour or more (43425: off from 15:47, back by 18:53).
- A scout probe is one long local call (create wait up to 10 min, then provision); the reaper killed it once with the box up. The 20 min orphan check scheduled before each probe covers that.

## Spend and lists

- About 0.19 USD (two boxes, about 14 box-minutes at 0.72 USD/h).
- Pass list: + 43425/13475 (scout). Skip list: unchanged (43425 has one stall).
