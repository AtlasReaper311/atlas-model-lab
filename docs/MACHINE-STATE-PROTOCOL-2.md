# Machine state engine: round two, protocol written before the test was run

Written 2026-12-28 before any round-two number was looked at.

Changes since round one: a `light_use` state, a `load_age_h` feature (hours since the last heavy
load), and a recorder field for whether Ramone's model server is working (not yet in the
recording, which predates it).

* **Held-out block:** every reading before 2026-12-27 00:00 UTC (25 Dec 18:08 to 26 Dec 23:59,
  about 30 hours). No threshold or setting is chosen from it. Honest limit: the earlier round's
  tuning looked at later hours, and I had seen per-six-hour summaries of this block, but no
  detector result on it.
* **Training:** readings from 2026-12-27 01:00 UTC to the end. The last quarter of those windows,
  in time order, is used only to set the threshold.
* **Threshold rule:** the smallest value at which ten windows in a row never flag on the
  calibration part, times 1.1. Fixed, as in round one.
* **Faults:** the same seven injected faults, 30 trials each, three seeds.
* **Worth switching on means all of:** at most one false alarm in the held-out block for the
  neural detector, and at least 24 of 30 found for at least three of these four faults: GPU 12 C
  hotter, GPU 4 C hotter, RAM up 8 points, RAM up 3 points, by at least two of three seeds.
  Otherwise the answer is no and the doc says so.

## Result (run after the protocol above was committed)

Held-out block: about 24 hours of idle readings (1,434 minutes), three seeds.

| | fixed limits | robust z | neural |
|---|---|---|---|
| false alarms in the block | 0 | 2 | 2 |
| RAM up 8 points | 0/30 | 0/30 | 28 to 30 of 30 |
| RAM up 3 points | 0/30 | 0/30 | 0/30 |
| GPU 12 C hotter | 0/30 | 0 to 1 of 30 | 0 to 2 of 30 |
| GPU 4 C hotter | 0/30 | 0/30 | 0/30 |
| GPU at 90 C | 29/30 | 28 to 29 of 30 | 28 to 29 of 30 |

**Verdict: no.** It fails the rule set in advance (at most one false alarm, and at least three of
the four subtle faults found). `light_use` had too little training data after the split to be
trusted, and the heat-after-load feature did not rescue the GPU faults. Next needs gaming
recorded on the PC and a longer, more varied idle. Ramone's work can be read from his model
server's `/slots` page (`llm_busy`), which the recorder now supports but the running copy does
not record.
