# Session remeasure-20261221 (bench-moe-cache-fit-pair): no box passed the gates, no verdict

- Status: null, no verdict. Paused by the owner at 12:15 ("keep the big expensive stuff for later"); no box running, credit 12.96 USD.
- Rule: docs/sessions.md "Beyond-RAM pairing at the refreshed baseline" (bar in numbers, box scope from 20261113a, SESSION=remeasure, 4 h variant); ADR 0095.
- In-scope offers at 10:20 (RTX 3090, ram_gb at least 150, at least 20 cores, not skipped): two.

| Time | Offer / box | Host | Result |
|---|---|---|---|
| 10:25 | offer 59497037 | 351328 (EPYC 7B12, 193 GB, Japan) | gone at create (three searches), nothing rented |
| 10:26 to 10:34 | box 67102565 | 570868 (EPYC 7402P, 516 GB, Netherlands) | up at 10:33; 1 socket, 1 NUMA node, memory.max 519 GB, power 340 of 350 W: FAIL; destroyed 10:34, about 0.09 USD |

- Host 570868 goes on the finder's skip list. The session profile never started; nothing was downloaded.
- Next: the same box with the same scope when the owner resumes box work; the afternoon retry was cancelled with the pause.
