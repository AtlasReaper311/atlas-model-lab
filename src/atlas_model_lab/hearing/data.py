"""Build training pictures, and read your own sounds when you have them.

Training pictures are made on the fly: pick which drums sound together (none, one, two
or all three), mix them over a random backdrop with ``synth.scene``, find the onset the
same way the real detector will, and cut the picture around it. Because training uses
the detector too, the network meets the same small timing wobble it will meet later.

Your own sounds go in ``user-sounds/<kick|snare|hat>/*.wav``. That folder is ignored by
git, so nothing in it can reach the public repository.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from atlas_model_lab.hearing import synth
from atlas_model_lab.hearing.features import (
    HOP,
    PATCH_SIZE,
    SAMPLE_RATE,
    FloatArray,
    change_grid,
    log_mel,
    patch_at,
)
from atlas_model_lab.hearing.onsets import pick_onsets
from atlas_model_lab.hearing.songs import Pool, make_pool, make_song
from atlas_model_lab.hearing.synth import DRUMS

ONSET_SECONDS = 0.14
# how many drums sound at once, and how often: none (a non-drum note), one, two, three
COUNT_WEIGHTS = (0.25, 0.43, 0.26, 0.06)


def read_wav(path: Path) -> tuple[FloatArray, int]:
    """Read a PCM WAV file (8, 16, 24 or 32 bit) as mono floats between -1 and 1."""

    with wave.open(str(path), "rb") as handle:
        channels, width = handle.getnchannels(), handle.getsampwidth()
        rate, frames = handle.getframerate(), handle.readframes(handle.getnframes())
    if width == 1:
        data = (np.frombuffer(frames, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        ints = (
            raw[:, 0].astype(np.int32)
            | raw[:, 1].astype(np.int32) << 8
            | raw[:, 2].astype(np.int32) << 16
        )
        ints = np.where(ints >= 1 << 23, ints - (1 << 24), ints)
        data = ints.astype(np.float64) / float(1 << 23)
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width: {width} bytes")
    if channels > 1:
        data = data[: data.size // channels * channels].reshape(-1, channels).mean(axis=1)
    return data, rate


def resample(samples: FloatArray, rate: int, target: int = SAMPLE_RATE) -> FloatArray:
    """Change the sample rate: low-pass with a windowed sinc filter, then interpolate."""

    if rate == target:
        return samples
    if rate > target:
        cutoff = 0.45 * target / rate
        taps = np.arange(-64, 65)
        kernel = np.sinc(2 * cutoff * taps) * np.hanning(taps.size)
        samples = np.convolve(samples, kernel / kernel.sum(), mode="same")
    positions = np.arange(int(samples.size * target / rate)) * rate / target
    return np.asarray(np.interp(positions, np.arange(samples.size), samples), dtype=np.float64)


def load_audio(path: Path) -> FloatArray:
    samples, rate = read_wav(path)
    return resample(samples, rate)


def onset_patch(samples: FloatArray, onset_seconds: float = ONSET_SECONDS) -> FloatArray | None:
    """Cut the picture at the detected onset nearest to ``onset_seconds``, or None."""

    grid = log_mel(samples)
    rises = change_grid(grid)
    target = onset_seconds * SAMPLE_RATE / HOP
    found = [frame for frame in pick_onsets(grid) if abs(frame - target) <= 6]
    if not found:
        return None
    return patch_at(grid, min(found, key=lambda frame: abs(frame - target)), rises)


def make_batch(seed: int, count: int) -> tuple[FloatArray, FloatArray]:
    """Return ``count`` pictures and their ``(count, 3)`` drum labels, all made from ``seed``."""

    rng = np.random.default_rng(seed)
    inputs = np.zeros((count, PATCH_SIZE))
    targets = np.zeros((count, len(DRUMS)))
    filled = 0
    while filled < count:
        number = int(rng.choice(4, p=COUNT_WEIGHTS))
        names = tuple(rng.choice(DRUMS, size=number, replace=False)) if number else ()
        picture = onset_patch(synth.scene(rng, hits=tuple(str(n) for n in names)))
        if picture is None:  # a hit too quiet to detect is not a fair training example
            continue
        inputs[filled] = picture
        for name in names:
            targets[filled, DRUMS.index(str(name))] = 1.0
        filled += 1
    return inputs, targets


def user_sound_patches(folder: Path) -> tuple[FloatArray, FloatArray]:
    """Load ``folder/<drum>/*.wav`` as training pictures: your hits over a random backdrop."""

    inputs: list[FloatArray] = []
    targets: list[FloatArray] = []
    rng = np.random.default_rng(7)
    for index, drum in enumerate(DRUMS):
        for path in sorted((folder / drum).glob("*.wav")):
            for _ in range(24):
                sound = load_audio(path)[:SAMPLE_RATE]
                canvas = np.zeros(int(0.7 * SAMPLE_RATE))
                start = int(ONSET_SECONDS * SAMPLE_RATE)
                end = min(canvas.size, start + sound.size)
                canvas[start:end] = sound[: end - start] * rng.uniform(0.2, 1.0)
                canvas += synth.reverb(rng, synth.pad(rng)[: canvas.size], 0.0) * rng.uniform(
                    0, 0.15
                )
                canvas = synth.reverb(rng, canvas, rng.uniform(0.0, 0.3))
                picture = onset_patch(canvas / (np.abs(canvas).max() + 1e-12) * 0.8)
                if picture is not None:
                    label = np.zeros(len(DRUMS))
                    label[index] = 1.0
                    inputs.append(picture)
                    targets.append(label)
    if not inputs:
        return np.zeros((0, PATCH_SIZE)), np.zeros((0, len(DRUMS)))
    return np.array(inputs), np.array(targets)


LABEL_WINDOW = 0.03  # an onset belongs to a drum hit this close in time, either side


def make_song_batch(
    seed: int, songs: int, *, pool: Pool | None = None
) -> tuple[FloatArray, FloatArray]:
    """Mix ``songs`` songs; return a picture and drum labels for every onset the detector finds.

    Every onset is kept, including the ones that are not drums (a synth note, a riser), so the
    network learns what to ignore. A drum is labelled present when a hit of it was placed
    within 30 ms of the onset.
    """

    rng = np.random.default_rng(seed)
    pool = pool or make_pool(seed + 7919)
    inputs: list[FloatArray] = []
    targets: list[FloatArray] = []
    for _ in range(songs):
        audio, events = make_song(rng, pool)
        grid = log_mel(audio)
        rises = change_grid(grid)
        times = {d: np.array([t for t, name in events if name == d]) for d in DRUMS}
        for frame in pick_onsets(grid):
            when = frame * HOP / SAMPLE_RATE
            inputs.append(patch_at(grid, frame, rises))
            targets.append(
                np.array([float(np.any(np.abs(times[d] - when) <= LABEL_WINDOW)) for d in DRUMS])
            )
    return np.array(inputs), np.array(targets)
