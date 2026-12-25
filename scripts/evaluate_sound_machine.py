#!/usr/bin/env python3
"""Measure what the sound machine makes, because nobody can listen to it in a build log.

    python scripts/evaluate_sound_machine.py

For each family it makes 300 sounds from random codes and checks:

* levels: peak (should be -1 dBFS), loudness, offset, clicks at the start and end, silence,
  NaNs, clipping;
* whether the sounds are the right kind of sound, by comparing their pitch, length and
  brightness with fresh code-made drums the network never saw (quantiles side by side);
* whether sliding between two codes is smooth (no jumps in loudness or brightness).

It writes ``reports/sound-machine-evaluation.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from atlas_model_lab.sounds import drums, representation
from atlas_model_lab.sounds.vae import DrumVAE

ROOT = Path(__file__).resolve().parent.parent
COUNT = 300
QUANTILES = (5, 25, 50, 75, 95)


def made_sounds(model: DrumVAE, family: int, rng: np.random.Generator, count: int) -> np.ndarray:
    codes = rng.standard_normal((count, model.config.latent))
    one_hot = np.zeros((count, model.config.classes))
    one_hot[:, family] = 1.0
    features = model.decode(codes, one_hot)
    return np.stack([representation.render(row, rng) for row in features])


def level_report(sounds: np.ndarray) -> dict[str, float]:
    peak = np.max(np.abs(sounds), axis=1)
    rms = np.sqrt(np.mean(sounds**2, axis=1))
    start = np.abs(sounds[:, :8]).max(axis=1)
    end = np.abs(sounds[:, -8:]).max(axis=1)
    return {
        "peak_dbfs_min": round(float(20 * np.log10(peak.min())), 2),
        "peak_dbfs_max": round(float(20 * np.log10(peak.max())), 2),
        "loudness_dbfs_median": round(float(20 * np.log10(np.median(rms))), 1),
        "loudness_dbfs_min": round(float(20 * np.log10(rms.min())), 1),
        "dc_offset_max": round(float(np.abs(sounds.mean(axis=1)).max()), 5),
        "start_sample_max": round(float(start.max()), 4),
        "end_sample_max": round(float(end.max()), 6),
        "clipped_samples": int(np.sum(np.abs(sounds) >= 1.0)),
        "not_a_number": int(np.sum(~np.isfinite(sounds))),
        "silent_sounds": int(np.sum(rms < 10 ** (-50 / 20))),
    }


def describe(sounds: np.ndarray) -> dict[str, list[float]]:
    table = np.array([representation.measure(sound).vector() for sound in sounds])
    scale = [np.exp, np.exp, np.exp, lambda v: v, lambda v: v, lambda v: v]
    out: dict[str, list[float]] = {}
    for column, name in enumerate(representation.DESCRIPTORS):
        values = scale[column](table[:, column])
        out[name] = [round(float(np.percentile(values, q)), 3) for q in QUANTILES]
    return out


def smoothness(model: DrumVAE, family: int, rng: np.random.Generator) -> dict[str, float]:
    """Slide between two random codes in 21 steps and measure the biggest jump."""

    one_hot = np.zeros((1, model.config.classes))
    one_hot[0, family] = 1.0
    worst_level, worst_bright, worst_ratio = 0.0, 0.0, 0.0
    for _ in range(30):
        a, b = rng.standard_normal(model.config.latent), rng.standard_normal(model.config.latent)
        noise = rng.standard_normal(drums.LENGTH)
        track = []
        for t in np.linspace(0.0, 1.0, 21):
            feats = model.decode(((1 - t) * a + t * b)[None, :], one_hot)[0]
            audio = representation.render_with_noise(feats, noise)
            track.append(
                (
                    10 * np.log10(np.mean(audio**2) + 1e-12),
                    np.log(representation.measure(audio).centroid_hz),
                )
            )
        steps = np.abs(np.diff(np.array(track), axis=0))
        total = np.abs(track[-1][0] - track[0][0]) + 1e-9
        worst_level = max(worst_level, float(steps[:, 0].max()))
        worst_bright = max(worst_bright, float(steps[:, 1].max()))
        worst_ratio = max(worst_ratio, float(steps[:, 0].max() / max(total, 3.0)))
    return {
        "largest_loudness_step_db": round(worst_level, 2),
        "largest_brightness_step_octaves": round(worst_bright / np.log(2), 2),
    }


def main() -> None:
    model = DrumVAE.load(ROOT / "models" / "sound-machine.npz")
    rng = np.random.default_rng(777)
    report: dict[str, object] = {"sounds_per_family": COUNT, "families": {}}
    families: dict[str, object] = {}
    for number, name in enumerate(drums.CLASSES):
        made = made_sounds(model, number, rng, COUNT)
        fresh = np.stack([drums.VOICES[name](rng) for _ in range(COUNT)])
        families[name] = {
            "levels": level_report(made),
            "made_by_network": describe(made),
            "fresh_code_made_drums": describe(fresh),
            "sliding_between_codes": smoothness(model, number, rng),
        }
        print(name, json.dumps(families[name]["levels"]))  # type: ignore[index]
    report["families"] = families
    report["quantiles"] = list(QUANTILES)
    report["units"] = {
        "pitch": "Hz (strongest partial below 400 Hz in the first 120 ms)",
        "length": "seconds until 95% of the energy has played",
        "brightness": "Hz (spectral centroid)",
        "body": "dB share of energy below 200 Hz",
        "snap": "dB share of energy in the first 8 ms",
    }
    out = ROOT / "reports" / "sound-machine-evaluation.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
