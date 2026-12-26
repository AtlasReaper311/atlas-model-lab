# Hunters and hiders

Two teams of tiny recurrent networks learn a pursuit game by playing each other. Everything is NumPy, written in the style of the rest of the lab: no framework, no gradients, the layers spelled out.

## The game

A 1 by 1 arena with five random walls. Two hunters chase two hiders. A hunter within 0.05 of a hider catches it, and a caught hider stops. Hiders win by lasting 360 steps. Hunters move at 0.0115 per step, hiders at 0.0135, and both turn at most 0.3 radians per step.

Each body senses with 17 rays over 300 degrees, range 0.7. Each ray reports how close the nearest wall is, whether an enemy is the first thing it hits, and whether a team-mate is. Walls hide things. There is also one bit saying the body touched a wall last step. That is 52 inputs.

The brain is `h' = tanh(x Wx + h Wh + b)`, `out = tanh(h' Wo + bo)` with 16 hidden units and two outputs, turn and push: 1,138 numbers. The hidden state is the memory. A team shares weights, so the two bodies run the same brain with separate memories.

## Training

Evolution strategies (Salimans et al., 2017), the same family the dancer uses. Per generation each team draws 48 mirrored nudges (96 brains). Every nudged brain plays four games on 12 shared arenas: two against nudged brains of the other team, one against a frozen copy of the other team from earlier in training, and one more nudged pairing. Fitness is rank-shaped and the weights move by Adam.

The game is zero-sum: hiders score the share of the clock they last, hunters the rest. For the first 500 generations a small closeness bonus (0.3, fading to zero) rewards hunters for getting near and hiders for staying away, because brains that have never caught anything give evolution nothing to follow. After generation 500 it is pure win and loss.

```bash
python scripts/train_hunt.py --seed 2028        # about 50 minutes on one CPU core
python scripts/evaluate_hunt.py models/hunt/seed-2028
python examples/06_hunters_and_hiders.py          # a 30 generation version, about two minutes
```

## What happened

All numbers are on 300 arenas the training never used. `models/hunt/seed-*/evaluation.json` holds the full matrices.

| Seed | Final hunters catch gen 0 hiders | Final hunters catch final hiders | Hiders v hand-written chaser, gen 0 to final |
| --- | --- | --- | --- |
| 2028 | 98% | 40% | 37% to 93% of the clock |
| 2026 | 99% | 76% | 30% to 70% |
| 2027 | 98% | 93% | 28% to 42% |

- The hunters learned in every seed, mostly in the first 40 generations.
- The hiders learned clearly in seed 2028, partly in 2026, barely in 2027. Three seeds is too few to say how often they learn.
- In seed 2028 the final hiders are in a hunter's line of sight 89% of the time, so they escape by running, not by hiding behind walls. I looked for wall hiding and cornering and found no convincing evidence of either.
- The hand-written chaser and runner read true positions through walls. They are cheating baselines, so beating them says little about cleverness.

## What took three restarts

The first game had hiders 9% slower than hunters and a 240 degree view, which left a blind spot directly behind a fleeing hider. Hiders never learned. Making hiders 8% faster was not enough. The version here has 17% faster hiders, a 300 degree view with 17 rays, and every game in a generation shares the same 12 arenas so score differences come from the brains. The game is therefore tuned, not naturally balanced.

## Files

| Path | What it is |
| --- | --- |
| `src/atlas_model_lab/hunt/arena.py` | constants and random layouts |
| `src/atlas_model_lab/hunt/sim.py` | batched game: rays, movement, tagging |
| `src/atlas_model_lab/hunt/brain.py` | the recurrent brain |
| `src/atlas_model_lab/hunt/policies.py` | brains, chaser, runner, frozen hiders |
| `src/atlas_model_lab/hunt/evolve.py` | co-evolution |
| `src/atlas_model_lab/hunt/report.py` | cross-play evaluation |
| `web/hunt/` | the phone page, JavaScript engine and replay test |
