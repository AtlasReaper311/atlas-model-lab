"""Build, cache and split the training corpus for the sound machine."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

from atlas_model_lab.sounds import drums, representation

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def build_features(
    seed: int, per_class: int, *, cache: Path | None = None, batch: int = 250
) -> tuple[FloatArray, IntArray]:
    """Features (n, 1920, float32 on disk) and class numbers for ``per_class`` hits per family.

    Sound-making is the slow part (about 15 ms each), so the result is cached by seed and size.
    """

    name = f"corpus-v2-{seed}-{per_class}.npz"
    if cache is not None and (cache / name).exists():
        with np.load(cache / name) as archive:
            return (
                np.asarray(archive["features"], dtype=np.float64),
                np.asarray(archive["labels"], dtype=np.int64),
            )
    rng = np.random.default_rng(seed)
    features = np.empty((per_class * len(drums.CLASSES), representation.N_FEATURES), np.float32)
    labels = np.empty(features.shape[0], dtype=np.int64)
    row = 0
    for number, family in enumerate(drums.CLASSES):
        for start in range(0, per_class, batch):
            count = min(batch, per_class - start)
            sounds = np.stack([drums.VOICES[family](rng) for _ in range(count)])
            features[row : row + count] = representation.analyse(sounds)
            labels[row : row + count] = number
            row += count
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache / name, features=features, labels=labels)
    return features.astype(np.float64), labels


def split_indices(count: int, seed: int, validation: float = 0.05) -> tuple[IntArray, IntArray]:
    order = np.random.default_rng(seed).permutation(count)
    cut = int(count * validation)
    return order[cut:], order[:cut]
