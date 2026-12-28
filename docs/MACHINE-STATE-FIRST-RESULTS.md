# Machine state engine: first results (2026-12-25)

**Status:** experiment on top of the Stage 4 branch. Draft code, nothing installed or scheduled.
It starts NSE-1 and NSE-2 of the [SPECULAR roadmap](SPECULAR-NEURAL-STATE-ENGINE-ROADMAP.md).
Raw readings stay on SPECULAR-CORE and are not in this repository; only aggregate numbers are.

## What history exists

Only the sampler's own saved detector state: **512 readings, 4.3 hours, five numbers** (CPU,
RAM, GPU use, GPU temperature, VRAM). It has no days of history, no fan, no power, and no
Ollama block, so `ramone_busy` cannot be told apart in it. The 30 second recorder in this branch
adds power, fan and clock and keeps appending.

## What was tested

Idle only, because idle is the only state with enough data (about 214 minutes; gaming has 18).
Train on the first 70 percent of idle time, test on the last 65 minutes. Three detectors, same
windows, same rule (ten odd windows in a row, about five minutes):

* fixed limits (CPU 90, RAM 90, GPU 83 C, VRAM 98 percent);
* robust z-score per state (median and spread learned from normal);
* the neural one: five small autoencoders per state built from this repository's own `Dense`
  and `ReLU`, trained with a hand-written Adam, scoring how badly a window is rebuilt.

## Results

False alarms on the 65 real held-out minutes, which hold no fault: fixed limits 0, robust z 0,
neural 0 to 1 depending on the random seed (five seeds run). One hour is far too little to turn
that into a per-day rate. Treat it as "roughly under one per hour, unproven".

Faults were **injected** into that held-out hour (30 trials each, my invention, not real
failures). Found within about ten minutes of the fault ending:

| fault | fixed limits | robust z | neural |
|---|---|---|---|
| GPU 12 C hotter at same load | 0/30 | 30/30 | 30/30 |
| CPU held near 30 percent | 0/30 | 30/30 | 30/30 |
| RAM up 8 points in 20 minutes | 0/30 | 30/30 | 30/30 |
| CPU held near 12 percent | 0/30 | 30/30 | 30/30 |
| RAM up 3 points in 20 minutes | 0/30 | 0/30 | 30/30 |
| GPU 4 C hotter at same load | 0/30 | 0/30 | 13 to 30 of 30 by seed |
| GPU at 90 C (obvious) | 30/30 | 30/30 | 30/30 |

## Honest reading

* Both learned detectors beat fixed limits, which only see the obvious case.
* The neural one beats the plain robust z-score only on the two subtlest faults, and on the
  subtlest of those it depends on the seed. For most faults a median and a spread are enough.
* A small autoencoder that is not noise-regularised can rebuild a fault perfectly and miss it.
  The training noise (1.0) was chosen after looking at this same test hour, so it needs fresh
  data to confirm. That is a leak and it is stated here on purpose.
* The live DTW detector in specular-telemetry reported something other than normal for 168 of its
  last 192 verdicts (about 88 percent) while the machine was almost entirely idle. That is the
  case for a learned, per-state normal, but it is a context number, not a controlled comparison.

## What it needs next

Days of recording that include real gaming and real Ramone work, so those two states clear the
120 minute minimum. Until then they return "not enough history" and give no verdict.

## Three-day update (25 to 28 Dec, 72 hours, 8,517 readings)

The recorder ran for three days, through a restart, games and a lot of setup work. Gaps were
small: the largest were a 33 minute deliberate pause and an 8 minute restart. About 71.5 of the
72.4 hours are gap-free.

* Idle now has 65 hours. Gaming has 78 minutes (below the 120 minute minimum, so it still gives
  no verdict). `ramone_busy` has none: Ramone's model does not appear in the sampler's Ollama
  block, so the state cannot be seen with these numbers.
* The alert threshold is now set for the rule that is actually used (ten odd windows in a row)
  instead of for single windows. That change was made after seeing a first run of this data, so
  the 10 hour test below is not fully clean.
* On 10 hours of held-out real idle: 0 false alarms for all three detectors.
* Injected faults: only the obvious ones are found. A 90 C GPU and a CPU held at 30 percent are
  found by the learned detectors (the fixed limits find only the 90 C one). The subtle faults,
  a GPU 12 C hotter, RAM creeping up, a lightly loaded CPU, are missed by all three.
* Why: "idle" is not one thing. About 12 percent of the idle windows used to set the threshold
  were light use (a game under 40 percent GPU, a model loading, a hot GPU after work). The model
  correctly learned that those are normal, so a hotter GPU or more RAM is no longer unusual.
  The earlier hour looked better only because it was a quiet hour.

Not worth switching on yet. It would only catch what fixed limits mostly catch. It needs a fourth
state for light use, time since the last heavy load as an input, and a way to see Ramone's work.
