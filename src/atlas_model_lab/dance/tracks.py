"""Tracks as lists of timed hits, and the ears that turn them into numbers for the brain.

A track is nothing but "which drum was hit, and when". The creature never sees audio.
Another part of the lab turns real audio into this same list, so the ears can be swapped
for Atlas's own music later without touching the creature.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

KINDS = ("kick", "snare", "hat")
EAR_FEATURES_PER_KIND = 4
EAR_FEATURES = EAR_FEATURES_PER_KIND * len(KINDS)


@dataclass(frozen=True)
class Track:
    """A named list of hits. ``hits[kind]`` holds sorted times in seconds."""

    name: str
    bpm: float
    duration: float
    hits: dict[str, FloatArray]

    def times(self, kind: str) -> FloatArray:
        return self.hits.get(kind, np.zeros(0))

    def to_json(self) -> dict[str, object]:
        return {
            "name": self.name,
            "bpm": self.bpm,
            "duration": self.duration,
            "hits": {k: [round(float(t), 4) for t in v] for k, v in self.hits.items()},
        }


def track_from_json(data: dict[str, object]) -> Track:
    """Build a track from the JSON shape written by :meth:`Track.to_json`."""

    raw = data["hits"]
    if not isinstance(raw, dict):
        raise ValueError("hits must be an object mapping drum names to lists of times")
    hits = {str(k): np.sort(np.asarray(v, dtype=np.float64)) for k, v in raw.items()}
    return Track(str(data["name"]), float(str(data["bpm"])), float(str(data["duration"])), hits)


def load_track(path: Path) -> Track:
    return track_from_json(json.loads(path.read_text(encoding="utf-8")))


# One bar is sixteen steps. Each pattern lists the steps (0 to 15) a drum plays on.
PATTERNS: dict[str, dict[str, tuple[int, ...]]] = {
    "four-floor": {"kick": (0, 4, 8, 12), "snare": (4, 12), "hat": (2, 6, 10, 14)},
    "half-time": {"kick": (0, 10), "snare": (8,), "hat": (0, 2, 4, 6, 8, 10, 12, 14)},
    "breakbeat": {"kick": (0, 6, 10), "snare": (4, 12), "hat": (0, 2, 4, 6, 8, 10, 12, 14)},
    "offbeat": {"kick": (0, 8), "snare": (4, 12), "hat": (2, 6, 10, 14)},
    "house": {"kick": (0, 4, 8, 12), "snare": (4, 12), "hat": (2, 6, 10, 14, 15)},
    "dnb": {"kick": (0, 10), "snare": (4, 12), "hat": (0, 2, 4, 6, 8, 10, 12, 14)},
    "trap": {"kick": (0, 7, 10), "snare": (8,), "hat": (0, 2, 4, 6, 8, 10, 12, 13, 14, 15)},
    "sparse": {"kick": (0, 8), "snare": (12,), "hat": (4,)},
    # Never used for training: a swung shuffle with a kick that lands off the grid.
    "shuffle": {"kick": (0, 7, 10), "snare": (4, 12), "hat": (0, 3, 4, 7, 8, 11, 12, 15)},
}
TRAINING_PATTERNS = (
    "four-floor",
    "half-time",
    "breakbeat",
    "offbeat",
    "house",
    "dnb",
    "trap",
    "sparse",
)
TRAINING_TEMPOS = (92.0, 100.0, 110.0, 120.0, 128.0, 138.0)
HELD_OUT_TEMPOS = (104.0, 117.0, 133.0)


def make_track(
    pattern: str, bpm: float, duration: float = 16.0, lead_in: float = 2.0, name: str | None = None
) -> Track:
    """Lay a pattern out at a tempo. Drums start after ``lead_in`` seconds of quiet."""

    steps = PATTERNS[pattern]
    step_length = 60.0 / bpm / 4.0
    hits: dict[str, FloatArray] = {}
    for kind in KINDS:
        times: list[float] = []
        bar = 0
        while True:
            start = lead_in + bar * 16 * step_length
            if start >= duration:
                break
            for step in steps[kind]:
                t = start + step * step_length
                # A shuffle swings every second sixteenth late.
                if pattern == "shuffle" and step % 2 == 1:
                    t += step_length * 0.18
                if t < duration:
                    times.append(t)
            bar += 1
        hits[kind] = np.sort(np.asarray(times, dtype=np.float64))
    return Track(name or f"{pattern} {bpm:g} bpm", bpm, duration, hits)


def corrupt(track: Track, rng: np.random.Generator, level: float = 1.0) -> Track:
    """Make a track sound like a hit list from an imperfect listener.

    Quiet hats are often missed, snares sometimes are, timing wobbles by a few
    milliseconds and a few hits are invented. ``level`` 1 is roughly the mistakes the
    hearing network makes on a full song.
    """

    drop = {"kick": 0.03, "snare": 0.12, "hat": 0.4}
    hits: dict[str, FloatArray] = {}
    for kind in KINDS:
        times = track.times(kind)
        keep = rng.random(times.size) > drop[kind] * level
        kept = times[keep] + rng.normal(0.0, 0.012 * level, int(keep.sum()))
        spurious = rng.uniform(
            0.5, track.duration, int(rng.poisson(0.04 * level * max(times.size, 1)))
        )
        hits[kind] = np.sort(np.clip(np.concatenate((kept, spurious)), 0.0, track.duration))
    return Track(track.name + " (as heard)", track.bpm, track.duration, hits)


def training_track(rng: np.random.Generator, duration: float = 14.0) -> Track:
    """Draw a random training track with a tempo and pattern from the training lists."""

    pattern = TRAINING_PATTERNS[int(rng.integers(len(TRAINING_PATTERNS)))]
    bpm = float(rng.uniform(84.0, 160.0))
    return make_track(pattern, bpm, duration, lead_in=float(rng.uniform(1.0, 2.5)))


def standin_track(beats_json: Path | None = None, duration: float = 20.0) -> Track:
    """The drum hits of the stand-in song used for the network film (atlas-motion).

    That song is 120 BPM with a kick on every beat from 4 s, hats on the off-beats and a
    clap on every second beat, each joining as the digit network gets better. When the
    film's ``beats.json`` is given, kick times are read from it; otherwise the same grid
    is generated. The creature meets this song after the first seconds of the film, so the
    hits are shifted to start at 2 s.
    """

    del beats_json  # the grid below is the song's grid; the file only repeats it
    beat = 0.5
    start = 2.0
    count = int((duration - start) / beat)
    kicks = (start + beat * np.arange(count)).astype(np.float64)
    hats = kicks + beat / 2.0
    claps = kicks[1::2]
    hats = hats[hats < duration]
    return Track(
        "film stand-in 120 bpm",
        120.0,
        duration,
        {"kick": kicks, "snare": claps, "hat": hats},
    )


GRID = 0.01  # seconds per sample of the onset signal the listener keeps
POLICY_DT = 1.0 / 30.0
KIND_WEIGHT = {"kick": 2.0, "snare": 1.5, "hat": 0.7}
_TABLES: dict[tuple[object, ...], FloatArray] = {}


def _onset_signal(track: Track) -> FloatArray:
    """All drums on a 100 Hz grid. A hit rings for about 30 ms, and only after it happened."""

    n = int(track.duration / GRID) + 2
    signal = np.zeros(n)
    stamp = np.arange(n) * GRID
    for kind in KINDS:
        for h in track.times(kind):
            start = int(np.ceil(h / GRID))
            if start < n:
                signal[start:] += KIND_WEIGHT.get(kind, 1.0) * np.exp(-(stamp[start:] - h) / 0.03)
    return signal


def estimate_period(signal: FloatArray, index: int) -> float | None:
    """Guess how long the pattern takes to repeat, from the last five seconds of hits.

    This is a listener's trick: the pattern is compared with itself shifted by every lag
    from 0.9 s to 3.2 s, and the shortest lag that fits nearly as well as the best one wins.
    It uses only what has already been played.
    """

    window = signal[max(0, index - 500) : index + 1]
    m = window.size
    if m < 250:
        return None
    size = 1 << int(np.ceil(np.log2(2 * m)))
    spectrum = np.fft.rfft(window, size)
    auto = np.fft.irfft(spectrum * np.conj(spectrum), size)[:m]
    energy = np.concatenate(([0.0], np.cumsum(window * window)))
    lags = np.arange(90, min(320, m - 100) + 1)
    if lags.size == 0:
        return None
    overlap_a = energy[m] - energy[lags]
    overlap_b = energy[m - lags]
    corr = auto[lags] / (np.sqrt(overlap_a * overlap_b) + 1e-9)
    best = float(corr.max())
    if best < 0.35:
        return None
    for position in range(lags.size):
        left = corr[position - 1] if position > 0 else -1.0
        right = corr[position + 1] if position + 1 < lags.size else -1.0
        if corr[position] >= 0.9 * best and corr[position] >= left and corr[position] >= right:
            return float(lags[position] * GRID)
    return float(lags[int(np.argmax(corr))] * GRID)


def ear_table(track: Track, steps: int) -> FloatArray:
    """Ear features for every policy step of a track, shape (steps, EAR_FEATURES).

    For each drum there are four numbers. ``pulse`` is how recently it was hit. ``ramp`` and
    ``sharp`` say how close we are to the next hit that the listener expects, because that
    hit happened one pattern-length ago (the ramp rises over the last half second, the sharp
    bump peaks at the expected moment). The last is the estimated pattern length.
    Everything at time t is computed from hits at or before t.
    """

    key: tuple[object, ...] = (
        track.name,
        round(track.bpm, 3),
        track.duration,
        round(float(sum(float(v.sum()) for v in track.hits.values())), 4),
        steps,
    )
    cached = _TABLES.get(key)
    if cached is not None:
        return cached
    signal = _onset_signal(track)
    out = np.zeros((steps, EAR_FEATURES))
    period: float | None = None
    for step in range(steps):
        t = step * POLICY_DT
        if step % 4 == 0:
            period = estimate_period(signal, int(t / GRID))
        for k, kind in enumerate(KINDS):
            times = track.times(kind)
            seen = int(np.searchsorted(times, t, side="right"))
            base = k * EAR_FEATURES_PER_KIND
            if seen:
                out[step, base] = np.exp(-(t - times[seen - 1]) / 0.12)
            if period is None:
                continue
            out[step, base + 3] = period - 2.0
            first = int(np.searchsorted(times, t - period, side="right"))
            if first < seen:
                wait = times[first] + period - t
                out[step, base + 1] = np.clip(1.0 - wait / 0.5, 0.0, 1.0)
                out[step, base + 2] = np.exp(-0.5 * (wait / 0.06) ** 2)
    if len(_TABLES) > 256:
        _TABLES.clear()
    _TABLES[key] = out
    return out


class Ears:
    """Turn tracks into features the brain can read, one policy step at a time.

    The ears are causal: at time ``t`` they know only about hits that already happened.
    ``deaf=True`` feeds zeros, which is the control run used to show that listening matters.
    """

    def __init__(self, tracks: list[Track], deaf: bool = False, steps: int = 480) -> None:
        self.tracks = tracks
        self.deaf = deaf
        self.steps = steps
        self._tables = [ear_table(t, steps) for t in tracks] if not deaf else []

    def at_step(self, step: int) -> FloatArray:
        if self.deaf:
            return np.zeros((len(self.tracks), EAR_FEATURES))
        return np.stack([table[min(step, table.shape[0] - 1)] for table in self._tables])

    def features(self, t: float) -> FloatArray:
        return self.at_step(int(round(t / POLICY_DT)))
