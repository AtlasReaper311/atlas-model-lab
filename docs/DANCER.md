# The dancing creature

Status: **draft, experimental**. Source and recorded runs only. Nothing here is deployed or published.

A small soft-body creature learns to keep time with drums. Its brain is a `25 -> 48 -> 32 -> 6` network built from this lab's own `Dense` and `ReLU` layers, with 3,014 numbers to learn. Nobody scripts a move. It is trained by evolution strategies in plain NumPy, because there is no way to backpropagate through the physics.

## The pieces

| File | What it does |
| --- | --- |
| `src/atlas_model_lab/dance/physics.py` | Nine point masses, eight stiff bones, six soft muscles (two hips, two knees, head, tail), a floor with friction and gravity. Position-based dynamics, batched over many creatures. |
| `src/atlas_model_lab/dance/tracks.py` | A track is a list of timed kicks, snares and hats. Pattern generators, the film stand-in song, and the **ears**. |
| `src/atlas_model_lab/dance/brain.py` | The network. Weights live in one flat vector so a whole population runs as batched matrix products. A test checks it against `Dense` and `ReLU`. |
| `src/atlas_model_lab/dance/score.py` | How well it kept time, split into parts. |
| `src/atlas_model_lab/dance/evolve.py` | Evolution strategies (Salimans et al., 2017), mirrored sampling, rank shaping, Adam. |
| `scripts/train_dancer.py` | Trains a run. `--deaf` switches the ears off for the control. |
| `scripts/build_dancer_page.py` | Scores the saved brains and writes the single-file page with both engines embedded. |
| `web/dancer/engine.js` | The creature in the browser: physics, ears and brain. |

## Ears

The creature never sees audio. It is given the hits that already happened. For each drum it gets how recently it was hit, plus a guess at the next hit made by assuming the pattern repeats: the listener estimates how long the pattern takes to repeat from the last five seconds of hits, and expects each hit again one pattern-length later. Everything at time `t` comes from hits at or before `t` (a test checks this).

The ears take any `Track`. A track is JSON: `{"name", "bpm", "duration", "hits": {"kick": [...], "snare": [...], "hat": [...]}}`. The hearing work in this lab can turn real audio into that list, so the creature can dance to your own music without any change to the creature.

## What it is rewarded for

* Kick: a hard foot landing (a stomp) close in time to the kick.
* Snare: the head reaching the top of a nod.
* Hat: the tail reaching the top of a flick.
* Bounce: the whole body dipping close to a kick or snare.
* Variety: how different its pose is from hit to hit, counted only if it also keeps the kick.
* Staying up, standing a little tall, and not wandering off.

For each drum there are two bell curves (width 55 ms). *Recall* asks how close a move is to each hit. *Precision* asks how close a hit is to each move. The score is recall times (0.1 + 0.9 precision), so stomping constantly does not pay.

## Results (seed 2026, 250 generations, brain 25 -> 48 -> 32 -> 6, 3,014 numbers)

Twelve fresh songs per column that no run trained on or was checked on. "Familiar style" is the training drum patterns at tempos it never met. "New style" is a swung shuffle with an off-grid kick, which training never contained. "As heard" gives the ears a hit list with the mistakes the hearing network makes (many hats missed, some snares missed, wobbly timing, a few invented hits); the score is always judged against the exact times. Timing score is the kick part of the score, 0 to 100.

| | Familiar style | New style |
| --- | --- | --- |
| Untrained brains (40 of them) | 7 | 7 |
| Same training, ears off | 24 | 25 |
| Hearing creature, exact times | 57 | 60 |
| Hearing creature, as heard | 53 | 55 |

The hearing creature stomps within 70 ms of 88 to 94 percent of kicks with about one extra stomp per bar. The ears-off creature "hits" every kick because it learned to stomp about 27 times per bar, which is why recall alone is not a headline. Full numbers by generation: `docs/dancer-results.json`.

On the film song, the hit list the hearing network found scores within a few points of the exact times (`docs/dancer-results.json`, and the "as the network heard it" button on the page).

## Honest limits

* **Seed luck is large.** A second run with another seed (`models/dancer/ears-seed7`) scored 38 and 43 on the same fresh songs with exact ears, and 37 and 37 as heard. The seed 2026 run is the better of two, and the page shows it. Two runs are not enough for error bars.
* Snare nods and tail flicks are weak (about 15 to 20 out of 100 on the kick-style score). The creature is a good stomper and a modest dancer. Whole-body bounce is partly there (15 to 33).
* The "new style" is one pattern family. It does not show that the creature copes with any music.
* It needs one pattern-length of listening (about 2 seconds) before it can anticipate. Songs with no steady drum pattern give it little to follow.
* Real songs are harder than the synthetic drums the hearing network trained on. On a full mix the list will miss and invent hits.
* Earlier history: the first ears used the gap between the last two hits and failed on the shuffle (13 against 35 for the ears-off creature). The pattern-repeat ears replaced them, and training then added heard-style mistakes and a bounce reward.

## Your own song, in the browser

`web/dancer/index.html` is one file. Drop in an audio file and a Web Worker (a plain script in the page) does three things: it turns the sound into a 32-band picture and finds onsets with the hearing network (the engine from `web/hearing/`, vendored here as `hearing-engine.js`; this is the second hearing network from PR 21, and the page resamples with the engine's own filter, the same one used in training, 1792 inputs to 192, 96 and 3, 363,075 weights), then it plays the whole song ahead of time with the creature's physics, ears and brain in `engine.js`, and the page replays the frames in time with the audio. The file never leaves the browser. `web/dancer/test/engine.test.cjs` checks the browser creature against recorded NumPy frames (largest difference about 5e-7 m over 8 s).

To swap in a newer hearing model, rebuild with `--hearing-model path/to/hearing-mlp.npz` (npz with `weights_0..2`, `bias_0..2`):

```bash
python scripts/build_dancer_page.py --ears models/dancer/ears --deaf models/dancer/ears-off \
  --hearing-model hearing-mlp.npz --heard hits.json --truth truth.json
```

## Reproduce

```bash
python -m pip install -e '.[dev]'
PYTHONPATH=src python scripts/train_dancer.py --out runs/ears
PYTHONPATH=src python scripts/train_dancer.py --out runs/ears-off --deaf
```

Each run takes about 22 minutes on four CPU cores when three run at once. The saved brains are in `models/dancer/`. `python examples/05_dancing_creature.py` loads them and prints a score.
