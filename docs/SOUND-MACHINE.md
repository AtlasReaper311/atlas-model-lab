# Sound machine

A small neural network, written from scratch in NumPy, that invents kicks, snares and hats.
You slide between sounds, hear them, keep the ones you like as WAV files, and try them in a
beat. It is built on the same pieces as the rest of this repository: `Dense` and `ReLU` from
`layers.py`, hand-written gradients, a finite-difference test of every gradient.

I could not listen to any of this when I built it. Everything below that sounds like a claim
about quality is a measurement (levels, spectra, lengths, a second network's opinion). Whether
the sounds are any good is for ears to decide, and the last section says where I expect them
to fall short.

## What it learned from

Only drums made by code (`sounds/drums.py`): sine waves that fall in pitch, filtered noise,
decay curves, a little distortion, a small room. 8,000 kicks, 8,000 snares (including claps
and rim shots) and 8,000 hats (tight, closed and open), each with random pitch, decay,
brightness, grit and room. No recordings, nobody else's samples.

`scripts/train_sound_machine.py --sounds my-kit` mixes your own WAV files in (folders `kick`,
`snare`, `hat`), repeated so they carry weight. Nothing about them is committed anywhere.

## How it works

A drum hit is 22,016 numbers (half a second at 44.1 kHz). No small network can predict that
sample by sample, so the hit is split into two parts that are each easy to learn
(`sounds/representation.py`):

* **Tone** (below about 330 Hz: the thump of a kick, the shell of a snare). Two curves of 32
  points: pitch and loudness. A sine wave is drawn from them. My first version learned this
  part as a raw waveform and it failed in a way worth knowing about: being 0.5 Hz out on a
  60 Hz note is a different wave after twenty cycles, so the network could only blur it. Every
  kick came out as the same long, steady hum. Curves have no such problem.
* **Air** (everything above: clicks, wires, hats). Noise cannot and should not be predicted.
  What is learned is how loud each of 28 bands of pitch is at each of 44 moments (more
  moments early, where the click lives), as a map in decibels. Noise is then shaped to the map
  (`shape_noise`: overlapping windows, an FFT, a gain per bin, overlap-add).

A conditional variational autoencoder (`sounds/vae.py`, 736,164 learned numbers, Adam, all
gradients written by hand) squeezes each hit to a code of ten numbers and rebuilds it, with
the family (kick, snare, hat) given to both halves. A pull toward a unit Gaussian (the KL
term, weight 2) is what makes any random code a plausible hit and what makes the space
between two codes made of hits too. Only the decoder is needed to make sounds, so only the
decoder goes in the web page.

### The sliders

The ten code numbers have no names. `sounds/controls.py` decodes 1,500 random codes per family,
measures each sound (pitch, length to 95% of the energy, brightness, share of energy under
200 Hz, share in the first 8 ms) and fits straight lines from code to measurement. Each
slider moves the code in the direction that changes its measurement and, as far as a straight
line allows, nothing else. Kick: Pitch, Length, Click, Grit. Snare: Tone, Length, Snap,
Brightness, Body. Hat: Length, Brightness, Attack. Two blue "Wild" sliders move along whatever
else changes the sound most. The readout beside each slider is the measured value, so it is
close, not exact.

## What I measured

All numbers are from `scripts/evaluate_sound_machine.py` (300 sounds per family from random
codes), `scripts/check_with_hearing.py` and `scripts/plot_sound_machine.py`. Reports are in
`reports/`, pictures in `docs/sound-machine/`.

**Levels.** All 900 sounds peak at -1.01 dBFS, none clip, none are silent, none contain NaN.
DC offset is at most 0.0004. The last sample of every sound is below 0.000002 (a 40 ms fade),
and no sound has the burst at the very end that my first run had (see below). Median loudness
is -11 dBFS RMS for kicks, -19 for snares, -24 for hats, so a kit keeps a sensible balance if
every sound is peak-normalised. Kicks start at up to 0.49 of full scale (the first half cycle
of the tone starts at 60 degrees, not at a zero crossing), snares and hats start at the noise
burst. Expect clicks only if you layer them on top of something with a different phase.

**Do they look like what they are?** Pitch, length and brightness of the network's sounds
against 300 fresh code-made drums it never saw (5th, 25th, 50th, 75th, 95th percentile):

| kick | network | code-made |
|---|---|---|
| pitch (Hz) | 48, 57, 62, 73, 86 | 48, 54, 62, 70, 86 |
| length (ms) | 115, 179, 248, 337, 408 | 114, 169, 249, 349, 416 |
| brightness (Hz) | 54, 67, 79, 98, 139 | 54, 68, 84, 106, 141 |

Snares and hats are close on length and brightness too (see the report). The average
spectrum of each family matches the code-made drums to within a few decibels
(`docs/sound-machine/average-spectra.png`). Network hats have a little more energy below 300 Hz
than code-made hats (about -18 dB there against -27 dB), still roughly 40 dB under the hat's
main energy at +23 dB.

**A second opinion.** The hearing network (draft PR 21, never trained on anything from here)
was given each sound alone and asked what it heard:

| | kick | snare | hat |
|---|---|---|---|
| network's sounds, called what they are | 100% | 96% | 100% |
| network's sounds, called only that | 100% | 81% | 100% |
| code-made drums, called what they are | 99% | 85% | 100% |

That network was trained on a different set of code-made drums, so this shows the sounds are
recognisable, not that they are good.

**Sliding.** Sliding between two random codes in 21 steps never jumps by more than 1.3 dB in
loudness for kicks, 3.1 dB for snares and 1.1 dB for hats, and no more than 0.8 octaves in
brightness.

**Rebuilding sounds it never saw** (validation, mean code): kick pitch curve within 65 cents
(about two thirds of a semitone) and loudness within 0.7 dB, snare 79 cents and 2.4 dB, air
within 2 dB per band and step for all three.

**The page** (`web/sound-machine/`) runs the same decoder and renderer in JavaScript. The test
in `web/sound-machine/test/` decodes and renders six sounds from supplied codes and noise in
both languages: features differ by at most 5e-7 and audio samples by at most 4e-6.

## Two faults found by looking, not by loss curves

1. The first model's kicks were all the same hum (above). The loss looked fine. The pictures
   did not.
2. Every sound had a burst of noise in its last 30 ms. The filter that splits tone from air
   ran as a plain FFT, which wraps around, so the thump at the start rang round to the end
   and the network faithfully learned it. A zero-padded filter fixed it, and
   `test_nothing_rings_round_to_the_end` guards it.

## Where I expect it to fall short

* The tone is one sine. Kicks that rely on heavy distortion, and snares with a second tuned
  partial, lose that character; the air map carries some of it as noise. Real kicks have more
  going on. If you want grit, add your own saturation.
* Hats are noise shaped by a map. They will not have the metallic ring of a good sampled hat.
* The sounds were learned from code-made drums, so they are as good as that code and no
  better. Training on your own sounds (`--sounds`) is the way to make it yours.
* Sounds are half a second long, so long open hats and 808 tails are cut with a short fade.
* Slider readouts are straight-line approximations; at the ends of a slider they can be wrong.

## Running it

```bash
python scripts/train_sound_machine.py          # about 15 minutes on 4 cores, writes models/sound-machine.npz
python scripts/evaluate_sound_machine.py       # levels and distributions
python scripts/plot_sound_machine.py           # needs matplotlib
python examples/07_sound_machine.py            # writes a dozen WAV files
python web/sound-machine/build.py --check      # builds web/sound-machine/dist/index.html
node web/sound-machine/test/engine.test.cjs    # JavaScript against Python
```

In the preview page inside Claude, WAV files cannot be saved directly, so Save and Download kit
give a zip with the WAV files in it. Opened in a normal browser, Save downloads the WAV.
