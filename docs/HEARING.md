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

`onsets.py` adds up, frame by frame, how much louder each band became (spectral flux) and keeps the peaks above a moving threshold. On busy test songs it finds a start within 30 ms of 98% of real drum hits, so the work is in naming them.

The network gets two 32 x 28 pictures of the 163 ms around each onset:

1. **Heard**: the sound itself, scaled against its own loudest point, so a quiet and a loud kick look alike.
2. **Started**: how much each band just rose, in fixed decibels. A held chord or bass note rises once and then fades out of this picture. A quiet hat that starts over a loud pad still lights the top bands. This second picture is what fixed most of the buried-hat misses.

## The network

`hearing/model.py`: `1792 -> 192 -> 96 -> 3`, 363,075 parameters. Each of the three outputs is its own sigmoid trained with binary cross-entropy, so a kick and a hat on the same beat are two yes answers, and three low answers mean "something started, but not a drum". The gradient at the output is simply `prediction - truth`, checked against finite differences in `tests/test_hearing.py`.

## What it learned from

Only sounds made by code (`hearing/synth.py`, `hearing/songs.py`). Single drums: sine kicks that fall in pitch, snares and claps, noise hats (closed and open). Not-drums: plucks, bass, bells, pads, bright sawtooth, square and pulse notes with echoes, noise sweeps. About 1,000 mini-songs mix these with random tempo, swing, kick and snare patterns, hats from loud to barely there, a bass line, a pad, synth lines, risers, the music ducking under the kick, and a room on each bus. The song maker writes down every drum hit it places, so every onset the detector finds in a song (drum or not) is labelled from the truth. About 8,000 single-hit mixes are added. No recordings, no one else's samples.

Train it (about 10 minutes on four CPU cores, mostly making sounds; they are cached in `.cache/hearing`):

```bash
python scripts/train_hearing.py --songs 1000
```

Training is deterministic. Re-running it from scratch reproduced the committed `models/hearing-mlp.npz` bit for bit.

## How good it is

All of these are sounds the network never trained on. F1 balances precision (how many reported hits were real) and recall (how many real hits were found). A hit counts if it is the right drum within 40 ms.

| Test | Kick | Snare | Hat |
|---|---|---|---|
| **8 busy songs, Atlas Motion synth, scored once after the model was frozen** | 94% | 94% | 70% |
| Same 8 songs, first network (before this round) | 96% | 78% | 22% |
| 6 tuning songs, same maker (used while improving) | 91% | 91% | 69% |
| 8 simple drum patterns, same maker | 97% | 95% | 75% |
| Film track v2 (60 s, `atlas-motion#39`) | 86% | 88% | 71% |
| Film track v1 (60 s, denser) | 94% | 48% | 72% |

The 8 busy songs (`scripts/hearing/motion-songs.mjs`, seeds 400 to 407) were made before the second round of training and scored only once, at the end, so that row is the honest one. On them the network finds 96% of kicks, 97% of snares and 72% of hats.

Honest notes:

* Hats are still the weak spot: about 3 in 10 are missed or invented on busy songs. The worst case is a very quiet hat under a loud pad, bass and synth line. It is much better than the first network (22%) and still not good.
* A bright synth note is sometimes called a snare or a hat, and a bass note is sometimes called a kick (12 of 30 bass notes in the one-hit test). A Motion kick is almost always reported with a hat too (100 of 100 in the one-hit test), because its click is bright.
* Film track v1 has a snare roll and quieter snares the network misses (34% recall). Film track v2 is helped by claps, which it was taught.
* The first network was weaker on the film tracks. I widened the sound maker several times after seeing where it failed: sloped-noise hats, claps counted as snares, notes that start on the beat under the drums, bright synth notes, whole songs, and the "started" picture. The film tracks, the one-hit sounds and the 6 tuning songs were all looked at while doing that, so they are fair but not blind. Two rounds were dropped because they were no better: one with much quieter training drums, and one with snare rolls and a smaller learning rate at the end.
* The Motion synth and the training synth are different makers, but both are by Claude and both are made from sines, saws and noise. Real recordings (live drums, samples) will be harder. Atlas's own sounds are the real test.
* It can only name three drums. Toms, rides, shakers and vocals are heard as one of the three or as nothing. "Snare" includes claps.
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

`scripts/hearing/motion-oneshots.mjs`, `motion-patterns.mjs` and `motion-songs.mjs` render test sounds with the Atlas Motion synth (`atlas-motion` repository) and log the true hits. `scripts/hear_oneshots.py` scores the one-hit folder; `scripts/hear_patterns.py` scores a folder of songs or patterns (`NN.wav` with `NN.json`).

```bash
node scripts/hearing/motion-songs.mjs ../atlas-motion /tmp/songs 400 8   # the 8 scored-once songs
python scripts/hear_patterns.py /tmp/songs
```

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

## Loading songs in the browser: resampling

The network is trained on audio made at 22,050 Hz and never passed through a resampler. Letting the browser do the
conversion (decoding in a 22,050 Hz `AudioContext`) gives a picture with more energy near 10 kHz than the Python path.
On four fresh songs plus the film track, F1 (kick, snare, hat) was .921, .930, .746 in Python and .924, .906, .719 through
the browser's own resampling. The page now decodes at the browser's native rate and calls `resample` in
`web/hearing/engine.js`, a port of `data.resample` (129-tap Hann sinc low-pass, then linear interpolation). It matches
Python to about 4e-5, and the same four songs score .921, .930, .746 through that path.

I could not reproduce a drop to 18 to 66 percent confidence on the film snares in my harness; the browser path was
more confident there, not less. Any page that drops in a song should use `resample` from `engine.js`, not a 22,050 Hz
context or a box average.
