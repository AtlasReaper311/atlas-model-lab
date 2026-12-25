# Teaching the network to hear

Stage 5 teaches the NumPy network to hear kicks, snares and hats. It reuses the Stage 2 layers. The new parts are a way to turn sound into a picture, a way to find where hits start, and a network with three independent yes/no answers.

## How sound becomes a picture

`src/atlas_model_lab/hearing/features.py`, every step in plain NumPy.

1. Cut the sound into overlapping windows of 512 samples (23 ms), 128 samples apart.
2. Fade each window in and out with a Hann curve.
3. Run an FFT on each window. It says how much energy sits at each frequency.
4. Square it to get power and fold 257 frequencies into 32 mel bands. Mel bands are narrow at the bottom and wide at the top, like hearing.
5. Take the logarithm, so loudness is in decibels.

The result is a grid: time across, pitch up, brightness is loudness. A kick is a blob at the bottom. A hat is a thin streak at the top. A snare is a burst across the middle and top. Nothing here is tuned to drums, so it works for any sound.

## Finding the hits

`onsets.py` adds up, frame by frame, how much louder each band became (spectral flux) and keeps the peaks above a moving threshold. The network then looks at a 32 x 28 picture (163 ms) starting two frames before each onset, scaled against its own loudest point so quiet and loud hits look alike.

## The network

`hearing/model.py`: `896 -> 128 -> 64 -> 3`, 123,267 parameters. Each of the three outputs is its own sigmoid trained with binary cross-entropy, so a kick and a hat on the same beat are two yes answers, and three low answers mean "something started, but not a drum". The gradient at the output is simply `prediction - truth`, and it is checked against finite differences in `tests/test_hearing.py`.

## What it learned from

Only sounds made by code (`hearing/synth.py`): sine kicks that fall in pitch, snares and claps, noise hats (closed and open), plus plucks, bass, bells, pads, bright sawtooth notes and noise sweeps as "not a drum". Each is drawn with random pitch, decay, level and room, then mixed over a random backdrop. Every training picture comes from the real onset finder, so training and use see the same timing wobble. No recordings, no one else's samples.

Train it (about 15 minutes on four CPU cores, nearly all of it making sounds; the sounds are cached in `.cache/hearing`):

```bash
python scripts/train_hearing.py
```

The run is deterministic. Re-running it reproduced the committed `models/hearing-mlp.npz` bit for bit.

## How good it is

All of these are sounds the network never trained on. "F1" is the balance of precision (how many reported hits were real) and recall (how many real hits were found), a hit counting if it is the right drum within 40 ms.

| Test | Kick | Snare | Hat |
|---|---|---|---|
| Same sound maker, new random sounds (3,000 pictures, exact match 73%) | recall 71%, precision 99% | recall 78%, precision 93% | recall 86%, precision 92% |
| One hit at a time, from Atlas Motion's synth (a different maker, 100 each) | all 100 heard as kick, 80 with a stray hat | 99 right | 100 right |
| 8 drum patterns from Atlas Motion's synth, 84 to 149 BPM, 24 s each | F1 95% | F1 92% | F1 86% |
| Film track, version 2 (60 s, `atlas-motion#39`) | F1 97% | F1 88% | F1 60% |
| Film track, version 1 (60 s, denser, quiet 16th hats) | F1 88% | F1 62% | F1 49% |

Honest notes:

* The first network I trained was weaker on the film tracks. I widened the sound maker three times after looking at where it failed: sloped-noise hats, claps counted as snares, notes that start on the beat under the drums, and bright sawtooth notes. Both film tracks were looked at while doing that, so they are fair tests of unseen audio but not blind ones. The eight patterns were generated after the model was frozen and were scored once. They are the closest thing here to a blind test, and the Motion synth that made them is still a different maker from mine, not a different kind of audio.
* One round made the training sounds much quieter and was worse, so it was dropped.
* Where it gets confused: a bright synth note is sometimes called a snare (21 of 30 plucks in the one-hit test). A hat that lands with a kick and a clap is often missed, because the kick and clap cover it. Quiet 16th-note hats under pads and arpeggios are the weakest case (version 1: 179 of 375 hats heard as nothing). A kick is often reported with a hat as well (80 of 100 in the one-hit test), which comes from the Motion kick's bright click.
* It can only name three drums. Toms, rides, shakers and vocals are heard as one of the three or as nothing.
* The "snare" class includes claps, because the stand-in track uses claps as its backbeat. A real snare and a clap are not the same sound.
* Scores come from the Python code in this repository and the committed reports in `reports/`.

## Using it

```bash
python examples/06_hearing.py                      # three drums, as the network sees them
python scripts/hear_track.py track.wav --out hits.json
python scripts/hear_track.py track.wav --truth data/hearing/standin-truth.json
```

`hear_track.py` takes a PCM WAV at any rate. For a film, `ffmpeg -i film.mp4 -vn -ac 1 track.wav` first.

### The hit list

```json
{
  "schema": "atlas-model-lab/hits/v2",
  "name": "track.wav",
  "duration": 60.011,
  "bpm": 120.2,
  "hits": { "kick": [4.0, 4.5], "snare": [23.5], "hat": [10.5, 11.0] },
  "events": [ { "t": 4.0, "drum": "kick", "confidence": 0.99 } ]
}
```

`hits` maps each drum to sorted times in seconds. It is the shape the dancing creature (`atlas_model_lab.dance.tracks.load_track`) reads, and Atlas Motion can read it per frame with `Math.round(t * fps)`. `events` is the same data as one list in time order, with the network's confidence. `bpm` is a rough guess from the kick gaps. The list for the version 2 film track is `data/hearing/standin-v2-heard.json`. The true times, logged from the generators, are in `data/hearing/standin-truth.json` and `standin-v1-truth.json`.

## Your own sounds

Put one-shot WAVs in `user-sounds/kick`, `snare` and `hat`. The folder is ignored by git, so they cannot reach the public repository. See `user-sounds/README.md`. Train with `--out models/hearing-mine.npz` so the committed model is not replaced.

## Test sounds from another maker

`scripts/hearing/motion-oneshots.mjs` and `scripts/hearing/motion-patterns.mjs` render test sounds with the Atlas Motion synth (`atlas-motion` repository) and log the true hits. `scripts/hear_oneshots.py` and `scripts/hear_patterns.py` score them.

## The browser page

`web/hearing/` is a single page: play a sound, record one or open a file, see its picture, watch the network decide, save the hit list. Sound stays off until Play is tapped, and nothing recorded leaves the browser (the page has no network code). `engine.js` repeats the Python maths; `web/hearing/test/engine.test.cjs` requires the picture, the onsets and the three answers to match Python.

```bash
python web/hearing/build.py --check
node --test web/hearing/test/engine.test.cjs
```

## Layout

```text
src/atlas_model_lab/hearing/   features, onsets, synth, data, model, listen, evaluate
scripts/                       train_hearing, hear_track, hear_oneshots, hear_patterns, hearing/*.mjs
models/hearing-mlp.npz         the trained network (float32)
reports/hearing-*.json         training and test scores
data/hearing/                  true hit times, and the hit list for the film track
user-sounds/                   your own sounds (ignored by git)
web/hearing/                   the page
```
