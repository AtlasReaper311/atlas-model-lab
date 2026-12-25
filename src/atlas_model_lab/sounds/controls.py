"""Find out what each slider should do, by measuring the network instead of guessing.

The network's code is ten numbers with no names. To give a musician sliders that mean
something, this module decodes a few thousand random codes, measures each sound (pitch,
length, brightness, weight, snap) and fits straight lines from code to measurement. A
slider such as "Length" then moves the code in the direction that changes length and, as
far as a straight line allows, nothing else. Two extra "wild" sliders move along the
directions that change the sound most once those are taken out.

The names and the units on the sliders come from these measurements, so they can be wrong
at the edges; the page says so.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from atlas_model_lab.sounds import representation as rep
from atlas_model_lab.sounds.drums import CLASSES, LENGTH
from atlas_model_lab.sounds.vae import DrumVAE

FloatArray = npt.NDArray[np.float64]

# (descriptor index, label, unit) per family; indices follow representation.DESCRIPTORS.
CONTROL_SETS: dict[str, tuple[tuple[int, str, str], ...]] = {
    "kick": (
        (0, "Pitch", "hz"),
        (1, "Length", "ms"),
        (3, "Weight", "db"),
        (4, "Click", "db"),
        (2, "Grit", "hz"),
    ),
    "snare": (
        (0, "Tone", "hz"),
        (1, "Length", "ms"),
        (4, "Snap", "db"),
        (2, "Brightness", "hz"),
        (3, "Body", "db"),
    ),
    "hat": (
        (1, "Length", "ms"),
        (2, "Brightness", "hz"),
        (5, "Metal", "pct"),
        (4, "Attack", "db"),
    ),
}
LOG_DESCRIPTORS = (0, 1, 2)
WILD = 2


@dataclass(slots=True)
class Knobs:
    """Everything the page needs to turn code numbers into named sliders for one family."""

    labels: list[str]
    units: list[str]
    centre: FloatArray  # mean code
    reading: FloatArray  # (latent, k): code to slider reading in standard deviations
    steer: FloatArray  # (latent, k): moving a slider by one unit moves the code by this
    mean: FloatArray  # (k,) measurement at slider zero (in log units for the log ones)
    spread: FloatArray  # (k,) measurement per slider unit
    wild: FloatArray  # (latent, WILD)
    is_log: list[bool]


def sample_codes(rng: np.random.Generator, count: int, latent: int) -> FloatArray:
    return np.asarray(rng.standard_normal((count, latent)), dtype=np.float64)


def decode_hits(
    model: DrumVAE, codes: FloatArray, family: int, rng: np.random.Generator
) -> tuple[FloatArray, FloatArray]:
    """Decode codes into features and finished-less sounds (peak 1) for measuring."""

    one_hot = np.zeros((codes.shape[0], model.config.classes))
    one_hot[:, family] = 1.0
    features = model.decode(codes, one_hot)
    sounds = np.empty((codes.shape[0], LENGTH))
    for row in range(codes.shape[0]):
        raw = rep.render_with_noise(
            features[row], rng.standard_normal(LENGTH), rng.uniform(0.8, 1.45)
        )
        sounds[row] = raw / (np.max(np.abs(raw)) + 1e-12)
    return features, sounds


def fit_controls(model: DrumVAE, rng: np.random.Generator, count: int = 1500) -> dict[str, Knobs]:
    latent = model.config.latent
    knobs: dict[str, Knobs] = {}
    for number, family in enumerate(CLASSES):
        codes = sample_codes(rng, count, latent)
        features, sounds = decode_hits(model, codes, number, rng)
        table = np.stack([rep.measure(sound).vector() for sound in sounds])
        chosen = CONTROL_SETS[family]
        measured = table[:, [index for index, _, _ in chosen]]
        mean, spread = measured.mean(axis=0), measured.std(axis=0) + 1e-9
        standard = (measured - mean) / spread
        centre = codes.mean(axis=0)
        reading, *_ = np.linalg.lstsq(codes - centre, standard, rcond=None)  # (latent, k)
        gram = reading.T @ reading
        steer = reading @ np.linalg.inv(gram + 1e-9 * np.eye(gram.shape[0]))
        # directions that change the sound the most once the named ones are removed
        loadings, *_ = np.linalg.lstsq(codes - centre, features - features.mean(axis=0), rcond=None)
        basis, _ = np.linalg.qr(reading)
        outside = np.eye(latent) - basis @ basis.T
        wild = _wild_directions(outside, loadings)[:, :WILD]
        knobs[family] = Knobs(
            labels=[label for _, label, _ in chosen],
            units=[unit for _, _, unit in chosen],
            centre=centre,
            reading=reading,
            steer=steer,
            mean=mean,
            spread=spread,
            wild=wild,
            is_log=[index in LOG_DESCRIPTORS for index, _, _ in chosen],
        )
    return knobs


def _wild_directions(outside: FloatArray, loadings: FloatArray) -> FloatArray:
    """Unit codes (latent, n) ranked by how much the decoded sound changes along each."""

    reduced = outside @ loadings  # (latent, features)
    gram = reduced @ reduced.T
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    return np.asarray(vectors[:, order], dtype=np.float64)


def pack(knobs: dict[str, Knobs]) -> dict[str, npt.NDArray[np.float32]]:
    """Flatten the knobs into arrays for the model file."""

    out: dict[str, npt.NDArray[np.float32]] = {}
    for family, item in knobs.items():
        out[f"{family}_centre"] = item.centre.astype(np.float32)
        out[f"{family}_reading"] = item.reading.astype(np.float32)
        out[f"{family}_steer"] = item.steer.astype(np.float32)
        out[f"{family}_mean"] = item.mean.astype(np.float32)
        out[f"{family}_spread"] = item.spread.astype(np.float32)
        out[f"{family}_wild"] = item.wild.astype(np.float32)
    return out
