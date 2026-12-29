# Machine state engine: round three, protocol written before the test was run

Written 2026-12-29, before any round-three number was looked at. One training run per seed, one
test, three seeds at most, no tuning afterwards.

**Rule fixed first.** A reading counts as gaming when GPU use is 40 percent or more, **or** GPU
power is 75 W or more, with no Ollama model busy. Reason: Hitman at 27 to 36 percent use drew 88
to 106 W and was being labelled light use. The rule was changed from what I saw in the labels, not
from any detector result. The loop that sets training, calibration and thresholds is unchanged
from round two.

**Recording.** 25 Dec 18:08 to 29 Dec, about 80 hours. It now includes Ghost of Tsushima (about
three hours, 19:45 to 22:41 UTC on 28 Dec) and Hitman (from 22:42). Windows are the same as
before, plus the heat-after-load feature and the light-use state.

**Split, in UTC.**

* Training for every state: windows ending 2026-12-27 01:00 to 2026-12-28 22:42. The last quarter
  of each state's training windows, in time order, sets only that state's threshold.
* Test, idle and light use: everything before 2026-12-27 00:00, as in round two.
* Test, gaming: everything from 2026-12-28 22:42, which is all of Hitman. None of Hitman is used
  in training or in setting a threshold. This is the test of whether gaming learned from Ghost of
  Tsushima carries over to a different game.
* The recording is still running and may add readings after 22:42. They count as Hitman.

**Faults.** The same seven injected faults, 30 trials each. Hitman's CPU is not usable: the
sampler reads the CPU inside Linux and sees about 1.7 percent through the whole game.

**Worth switching on means all of:**

1. For each of idle and gaming, the neural detector gives at most one false alarm in that state's
   held-out block.
2. For each of idle and gaming, at least 24 of 30 are found for at least three of: GPU 12 C
   hotter, GPU 4 C hotter, RAM up 8 points, RAM up 3 points, in at least two of the three seeds.
3. The neural detector beats both fixed limits and the plain median check on at least two of those
   faults.

Anything less is a no, and the result says so. A state with under 120 minutes of training data
gives no verdict and is reported as such.

## Round three result (run once, three seeds, no tuning)

Recording: 79.5 hours, 9,369 readings. Idle test: 1,410 minutes of held-out real data. Gaming
test: 164 minutes, all of Hitman, with training on Ghost of Tsushima and earlier heavy-GPU
stretches. `light_use` had too little training data after the split and gave no verdict.

| | fixed limits | robust z | neural |
|---|---|---|---|
| idle: false alarms | 0 | 0 | 1, 2, 2 by seed |
| idle: GPU 12 C or 4 C hotter, RAM up 8 or 3 points | 0/30 | 0/30 | 0/30 (one seed found 1 of 30) |
| idle: GPU at 90 C | 29/30 | 0/30 | 29 to 30 of 30 (one seed 29) |
| gaming (Hitman): false alarms | 0 | 1 | 1 |
| gaming: the four subtle faults | 0/30 | 0 to 3 of 30 | 0 to 3 of 30 |
| gaming: GPU at 90 C | 30/30 | 0 to 2 of 30 | 0 to 2 of 30 |

**Verdict: no, on all three criteria.** The neural detector had more than one false alarm in
idle in two of three seeds. It found none of the subtle faults in idle. In gaming it raised an
alarm on Hitman's own normal play, so what it learned from Ghost of Tsushima did not carry over
to a different game. Its few "finds" in gaming are overlap with that natural alarm, not real
detection. Fixed limits still catch the one obvious case that the learned detectors catch worse.

What this does show: with this data, one game is not a stable idea of "normal gaming", and
"normal idle" is too wide to see a 4 to 12 C or a few RAM points. Further effort would need
Windows CPU, many more varied hours per state, and a model of the game rather than the machine.
It is not worth switching on.
