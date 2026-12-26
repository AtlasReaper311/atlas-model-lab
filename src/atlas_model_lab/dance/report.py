"""Honest numbers for the dancer: fresh tracks, a random brain, and a deaf control."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import numpy.typing as npt

from atlas_model_lab.dance import brain
from atlas_model_lab.dance.score import Score, score_record
from atlas_model_lab.dance.sim import rollout
from atlas_model_lab.dance.tracks import Track, corrupt, make_track

FloatArray = npt.NDArray[np.float64]


def fresh_tracks(duration: float = 14.0) -> dict[str, list[Track]]:
    """Tracks that no run ever trained or validated on.

    "familiar style" uses the four drum patterns from training at tempos the creature never
    met. "new style" uses the swung shuffle pattern, which training never contained.
    """

    familiar = [
        make_track(pattern, bpm, duration, lead_in=lead)
        for pattern, bpm, lead in (
            ("four-floor", 96.0, 1.4),
            ("four-floor", 115.0, 2.1),
            ("four-floor", 134.0, 1.7),
            ("half-time", 106.0, 1.2),
            ("half-time", 124.0, 2.3),
            ("breakbeat", 98.0, 1.6),
            ("breakbeat", 118.0, 2.0),
            ("breakbeat", 136.0, 1.3),
            ("offbeat", 102.0, 1.9),
            ("offbeat", 112.0, 1.1),
            ("offbeat", 126.0, 2.4),
            ("offbeat", 140.0, 1.5),
        )
    ]
    new_style = [
        make_track("shuffle", bpm, duration, lead_in=lead)
        for bpm, lead in (
            (96.0, 1.3),
            (102.0, 2.2),
            (108.0, 1.8),
            (114.0, 1.2),
            (118.0, 2.4),
            (122.0, 1.6),
            (126.0, 1.9),
            (130.0, 1.1),
            (134.0, 2.1),
            (138.0, 1.5),
            (110.0, 2.0),
            (128.0, 1.4),
        )
    ]
    return {"familiar style": familiar, "new style": new_style}


def summarise(scores: list[Score]) -> dict[str, float]:
    """Average a list of scores into the numbers shown to people."""

    out = {k: float(np.mean([asdict(s)[k] for s in scores])) for k in asdict(scores[0])}
    return out


def evaluate_group(
    vectors: FloatArray,
    tracks: list[Track],
    deaf: bool,
    ear_tracks: list[Track] | None = None,
) -> list[Score]:
    """Score brains on tracks. ``ear_tracks`` is what the ears are told, if not the truth."""

    record = rollout(vectors, tracks, ear_tracks=ear_tracks, deaf=deaf)
    return score_record(record, tracks, vectors.shape[0])


def as_heard(tracks: list[Track], seed: int = 11, level: float = 1.0) -> list[Track]:
    """The same tracks seen through an imperfect listener (see ``tracks.corrupt``)."""

    rng = np.random.default_rng(seed)
    return [corrupt(t, rng, level) for t in tracks]


def random_baseline(
    count: int, tracks: list[Track], seed: int = 7, ear_tracks: list[Track] | None = None
) -> dict[str, float]:
    """Average over ``count`` untrained brains. Their ears are on, but nothing was learned."""

    rng = np.random.default_rng(seed)
    vectors = np.stack([brain.init_vector(rng) for _ in range(count)])
    return summarise(evaluate_group(vectors, tracks, deaf=False, ear_tracks=ear_tracks))
