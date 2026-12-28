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
