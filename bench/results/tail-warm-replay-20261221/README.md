# Session tail-warm-replay-20261221

- Status: **threshold not met; no engine change.** Offline replay, no box. Replay only (`VramPolicy::Tail`), code at 23a9aaba.
- Decision and threshold: ADR 0050 addendum 2026-12-21 (set before any run): the tail policy must read at least 10% fewer first-window (16 tokens) synchronous miss bytes than the best existing VRAM policy at 26 VRAM slots on the same trace.
- Raw files: `replay-235b-v26-tail.json` (existing policies and `tail:32/128/512/2048/8192`), `replay-235b-v26-tail-short.json` (`freq` and `tail:1/2/4/8/16/32`), `summary.json` (every row and the verdict).

## Commands

Trace `routing-235b-20261114-041805.trace` (fnv1a64 2941f8e4dcdb3812, git-ignored), 235B Q4_K_M, 256 decode tokens, prefetch depth 2, built with `cargo build --release -p tetraeder-bench` on the docker host:

```
tetraeder-bench replay --trace routing-235b-20261114-041805.trace --vram 26 --ram 77 --policies lru,freq:0.5 \
  --vram-policy static,prefill,lru,lru:0.5,freq,tail:32,tail:128,tail:512,tail:2048,tail:8192 --decode-window 16 --out replay-235b-v26-tail.json
tetraeder-bench replay --trace routing-235b-20261114-041805.trace --vram 26 --ram 77 --policies lru,freq:0.5 \
  --vram-policy freq,tail:1,tail:2,tail:4,tail:8,tail:16,tail:32 --decode-window 16 --out replay-235b-v26-tail-short.json
```

RAM settings as `replay-20261114-v26`: 77 RAM slots per layer, RAM policy `freq:0.5` (best per-layer there) and `lru`. Both replay modes ran; the table is prefetch on (the engine's mode; off is in the JSON and orders the policies the same way).

## Policy `tail:<N>`

At decode start the per-layer hot set is the distinct experts the last N prefill tokens selected, newest token first and in router order within a token, until the 26 slots are full; if the tail names fewer, the rest comes from the whole prefill's counts (as `prefill`). The marker is ignored. After that it is static (no admission), so the comparison is the seed alone. The loads count in the prefill phase, like `prefill`'s.

## Result (RAM `freq:0.5`, 77 RAM slots, 26 VRAM slots, prefetch on)

Synchronous miss bytes per token, averaged over the first decode window, the first four windows and all 256 tokens; disk is sync plus prefetch.

| VRAM policy | win 1 sync MB/tok | win 1-4 sync MB/tok | all 256 sync MB/tok | disk MB/tok | VRAM pair share |
|---|---|---|---|---|---|
| static | 56.9 | 34.2 | 17.7 | 90.2 | 0.349 |
| prefill | 171.3 | 86.1 | 35.5 | 202.9 | 0.507 |
| lru | 156.6 | 104.1 | 67.3 | 389.9 | 0.728 |
| lru:0.5 | 116.4 | 73.2 | 40.5 | 220.9 | 0.636 |
| freq | 45.9 | 32.9 | 17.8 | 96.5 | 0.508 |
| tail:1 | 148.7 | 81.5 | 34.2 | 202.1 | 0.531 |
| tail:2 | 134.1 | 78.6 | 33.5 | 200.9 | 0.561 |
| tail:4 | 118.8 | 74.8 | 32.3 | 197.5 | 0.616 |
| tail:8 | 112.3 | 70.4 | 30.9 | 195.5 | 0.616 |
| tail:16 | 112.2 | 69.9 | 30.8 | 195.2 | 0.617 |
| tail:32 | 112.2 | 69.9 | 30.8 | 195.2 | 0.617 |
| tail:128 | 112.2 | 69.9 | 30.8 | 195.2 | 0.617 |
| tail:512 | 112.2 | 69.9 | 30.8 | 195.2 | 0.617 |
| tail:2048 | 112.2 | 69.9 | 30.8 | 195.2 | 0.617 |
| tail:8192 | 112.2 | 69.9 | 30.8 | 195.2 | 0.617 |

RAM `lru`:

| VRAM policy | win 1 sync MB/tok | win 1-4 sync MB/tok | all 256 sync MB/tok | disk MB/tok | VRAM pair share |
|---|---|---|---|---|---|
| static | 62.1 | 36.3 | 17.6 | 100.6 | 0.349 |
| prefill | 175.9 | 91.8 | 36.7 | 223.7 | 0.507 |
| lru | 156.5 | 106.0 | 69.7 | 405.2 | 0.728 |
| lru:0.5 | 114.7 | 74.6 | 40.8 | 236.3 | 0.636 |
| freq | 45.3 | 32.6 | 16.8 | 103.3 | 0.508 |
| tail:1 | 155.3 | 87.7 | 35.6 | 222.0 | 0.531 |
| tail:2 | 139.4 | 83.9 | 34.7 | 220.9 | 0.561 |
| tail:4 | 124.3 | 77.4 | 33.1 | 216.1 | 0.616 |
| tail:8 | 113.4 | 72.2 | 31.7 | 214.4 | 0.616 |
| tail:16 | 112.6 | 71.7 | 31.5 | 213.9 | 0.617 |
| tail:32 | 112.6 | 71.7 | 31.5 | 213.9 | 0.617 |
| tail:128 | 112.6 | 71.7 | 31.5 | 213.9 | 0.617 |
| tail:512 | 112.6 | 71.7 | 31.5 | 213.9 | 0.617 |
| tail:2048 | 112.6 | 71.7 | 31.5 | 213.9 | 0.617 |
| tail:8192 | 112.6 | 71.7 | 31.5 | 213.9 | 0.617 |

## Verdict

- Best existing VRAM policy on this trace is `freq` (45.9 MB/tok in window 1 at RAM `freq:0.5`, 45.3 at `lru`); `static` is next (56.9, 62.1).
- `tail:512` reads 112.2 MB/tok (+145% against `freq`, +97% against `static`) in window 1 and 69.9 against 32.9 over the first four windows (RAM `freq:0.5`); the same at RAM `lru` (+149%). Required: at most 0.9x the best. **Not met, by a wide margin; the lever is closed and no engine change follows.**
- Tail length barely matters: 8 experts per token fill 26 slots within about 8 tokens, so every N from 16 to 8192 gives the same set. Shorter tails (1 to 4 tokens) are worse (148.7 at N = 1).
- Why (a reading, not tested): `tail` lifts the VRAM pair share (0.617 against 0.349 `static`, 0.508 `freq`), but the last few tokens' picks are not the experts decode returns to, and the experts it puts in VRAM are not left in the RAM tier, so decode misses on them. Its disk bytes per token are about twice `static`'s (195 against 90). As a seed it beats `prefill` (171.3) and the admitting `lru` policies in window 1 (116 to 157), but not `freq` or `static`.
- Caveat: the replay counts the seed's loads in the prefill phase, so decode-phase numbers do not charge `tail` for them; the verdict would only be worse with them charged.
