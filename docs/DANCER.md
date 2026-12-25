# The dancing creature

Status: **draft, experimental**. Source and recorded runs only. Nothing here is deployed or published.

A small soft-body creature learns to keep time with drums. Its brain is a `25 -> 32 -> 24 -> 6` network built from this lab's own `Dense` and `ReLU` layers, with 1,774 numbers to learn. Nobody scripts a move. It is trained by evolution strategies in plain NumPy, because there is no way to backpropagate through the physics.

## The pieces

| File | What it does |
| --- | --- |
| `src/atlas_model_lab/dance/physics.py` | Nine point masses, eight stiff bones, six soft muscles (two hips, two knees, head, tail), a floor with friction and gravity. Position-based dynamics, batched over many creatures. |
| `src/atlas_model_lab/dance/tracks.py` | A track is a list of timed kicks, snares and hats. Pattern generators, the film stand-in song, and the **ears**. |
| `src/atlas_model_lab/dance/brain.py` | The network. Weights live in one flat vector so a whole population runs as batched matrix products. A test checks it against `Dense` and `ReLU`. |
| `src/atlas_model_lab/dance/score.py` | How well it kept time, split into parts. |
| `src/atlas_model_lab/dance/evolve.py` | Evolution strategies (Salimans et al., 2017), mirrored sampling, rank shaping, Adam. |
| `scripts/train_dancer.py` | Trains a run. `--deaf` switches the ears off for the control. |
| `scripts/build_dancer_page.py` | Records the saved brains dancing and writes the single-file preview page. |

## Ears

The creature never sees audio. It is given the hits that already happened. For each drum it gets how recently it was hit, plus a guess at the next hit made by assuming the pattern repeats: the listener estimates how long the pattern takes to repeat from the last five seconds of hits, and expects each hit again one pattern-length later. Everything at time `t` comes from hits at or before `t` (a test checks this).

The ears take any `Track`. A track is JSON: `{"name", "bpm", "duration", "hits": {"kick": [...], "snare": [...], "hat": [...]}}`. The hearing work in this lab can turn real audio into that list, so the creature can dance to your own music without any change to the creature.

## What it is rewarded for

* Kick: a hard foot landing (a stomp) close in time to the kick.
* Snare: the head reaching the top of a nod.
* Hat: the tail reaching the top of a flick.
* Variety: how different its pose is from hit to hit, counted only if it also keeps the kick.
* Staying up, standing a little tall, and not wandering off.

For each drum there are two bell curves (width 55 ms). *Recall* asks how close a move is to each hit. *Precision* asks how close a hit is to each move. The score is recall times (0.1 + 0.9 precision), so stomping constantly does not pay.

## Results (one run, seed 2026, 150 generations)

Twelve fresh songs per row, never used for training or progress checks. "Familiar style" is the four training drum patterns at tempos it never met. "New style" is a swung shuffle with an off-grid kick, which training never contained. Timing score is the kick part of the score, 0 to 100.

| | Familiar style | New style |
| --- | --- | --- |
| Untrained brains (40 of them) | 6 | 7 |
| Same training, ears off | 23 | 23 |
| Hearing creature | 46 | 45 |

The hearing creature stomps within 70 ms of 88 percent (familiar) and 91 percent (new) of kicks, about 36 to 43 ms off on average, with 2 to 3 extra stomps per bar. The ears-off creature "hits" 97 to 99 percent of kicks because it learned to stomp about 19 times per bar, which is why recall alone is not reported as a headline. Full numbers, by generation: `docs/dancer-results.json`.

## Honest limits

* One training run and one seed. No confidence intervals. The gap to the ears-off control is large, but the exact numbers would move on another seed.
* A timing score of 45 out of 100 is a creature that keeps time most of the time, not a perfect dancer. Its snare and hat moves are weaker than its stomps.
* The "new style" is one family of pattern (a shuffle at 12 tempos). It does not show that the creature copes with any music.
* It needs one pattern-length of listening (about 2 seconds) before it can anticipate. It reacts badly to songs that change pattern constantly.
* The drums are synthetic. Real audio is not tested here.
* The first version of the ears used the gap between the last two hits. It scored well on familiar songs and badly on the shuffle (13 against 35 for the ears-off creature). The pattern-repeat ears above replaced it. That earlier run is not kept.

## Reproduce

```bash
python -m pip install -e '.[dev]'
PYTHONPATH=src python scripts/train_dancer.py --out runs/ears
PYTHONPATH=src python scripts/train_dancer.py --out runs/ears-off --deaf
python scripts/build_dancer_page.py --ears runs/ears --deaf runs/ears-off
```

Each run takes about 11 minutes on four CPU cores. The saved brains are in `models/dancer/`. `python examples/05_dancing_creature.py` loads them and prints a score.

## Dancing to what the hearing network heard

The film stand-in song (60 s, 120 BPM) was run through the hearing network (PR 21) and the resulting hit list was fed to the creature as its ears. Scored against the exact generator times, kick part of the score, 0 to 100, over the 40 s of drums:

| Ears given | Hearing creature | Ears-off creature |
| --- | --- | --- |
| Exact times | 69 | 26 |
| Times the network heard | 61 | 27 |

With the heard list the creature still lands within 70 ms of 95 percent of the true kicks, with 1.4 extra stomps per bar against 0.5 with exact times. One song, one run. `scripts/build_dancer_page.py --heard ... --truth ...` adds this track to the page.

Choosing your own track in the page is not done: the page replays recorded runs, so a new song needs the physics and the brain ported to JavaScript.
