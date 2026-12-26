"""Score how well a creature kept time, and break the score into parts a person can read.

Three kinds of move are matched to three drums:

* a hard foot landing (a stomp) answers the kick,
* the head swinging to the top of a nod answers the snare,
* the tail reaching the top of a flick answers the hat.

For each drum, ``recall`` asks how close the nearest move was to each hit, and
``precision`` asks how close the nearest hit was to each move, so spamming moves does not
pay. Both use a bell curve with a width of 55 ms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from atlas_model_lab.dance import physics
from atlas_model_lab.dance.sim import Record
from atlas_model_lab.dance.tracks import Track

FloatArray = npt.NDArray[np.float64]

SIGMA = 0.055  # seconds
FIRST_SCORED = 1.0  # seconds; the music has not started before this
WEIGHTS = {"kick": 0.42, "snare": 0.18, "hat": 0.08, "bounce": 0.12}
PROMINENCE = 0.2
HIT_WINDOW = 0.07  # a stomp this close to a kick counts as "on the beat" in the summary


@dataclass(frozen=True)
class Score:
    fitness: float
    kick: float
    snare: float
    hat: float
    bounce: float
    variety: float
    alive: float
    drift: float
    kick_hit_rate: float  # share of kicks with a stomp within 70 ms
    kick_error_ms: float  # mean distance from a kick to the nearest stomp, in ms
    stray_stomps_per_bar: float


def peaks(
    signal: FloatArray, prominence: float = PROMINENCE, lookback: int = 6
) -> npt.NDArray[np.bool_]:
    """Mark local maxima of a (steps, batch) signal that rose by ``prominence`` first."""

    out = np.zeros(signal.shape, dtype=bool)
    if signal.shape[0] < lookback + 2:
        return out
    centre = signal[lookback:-1]
    rising = centre > signal[lookback - 1 : -2]
    falling = centre >= signal[lookback + 1 :]
    floor = np.min(
        np.stack([signal[lookback - k : signal.shape[0] - 1 - k] for k in range(1, lookback + 1)]),
        axis=0,
    )
    out[lookback:-1] = rising & falling & (centre - floor >= prominence)
    return out


def match(events: FloatArray, hits: FloatArray) -> tuple[float, float, FloatArray]:
    """Return (recall, precision, distance from each hit to its nearest event)."""

    if hits.size == 0:
        return 0.0, 0.0, np.zeros(0)
    if events.size == 0:
        return 0.0, 0.0, np.full(hits.size, 9.0)
    index = np.searchsorted(events, hits)
    left = events[np.clip(index - 1, 0, events.size - 1)]
    right = events[np.clip(index, 0, events.size - 1)]
    distance = np.minimum(np.abs(hits - left), np.abs(hits - right))
    recall = float(np.mean(np.exp(-0.5 * (distance / SIGMA) ** 2)))
    index2 = np.searchsorted(hits, events)
    left2 = hits[np.clip(index2 - 1, 0, hits.size - 1)]
    right2 = hits[np.clip(index2, 0, hits.size - 1)]
    near = np.minimum(np.abs(events - left2), np.abs(events - right2))
    precision = float(np.mean(np.exp(-0.5 * (near / SIGMA) ** 2)))
    return recall, precision, distance


def pose_variety(activation: FloatArray, times: FloatArray, step_length: float) -> float:
    """Entropy of the pose at each hit, in 3 levels per muscle, scaled so 8 poses is full marks."""

    if times.size == 0:
        return 0.0
    index = np.clip((times / step_length).astype(int), 0, activation.shape[0] - 1)
    levels = np.minimum((activation[index] * 3.0).astype(int), 2)
    codes = (levels * (3 ** np.arange(levels.shape[1]))).sum(axis=1)
    _, counts = np.unique(codes, return_counts=True)
    share = counts / counts.sum()
    return float(min(-(share * np.log(share)).sum() / np.log(8.0), 1.0))


def score_record(record: Record, tracks: list[Track], brains: int) -> list[Score]:
    """Score every run in a record. Output order is ``brain * tracks + track``."""

    track_count = len(tracks)
    dt = record.dt
    policy_dt = dt * physics.POLICY_EVERY
    fallen = (record.top_height < 0.24) | (np.abs(record.body_angle) > 1.2)
    alive = 1.0 - fallen.mean(axis=0)
    tall = np.clip((record.top_height - 0.30) / 0.25, 0.0, 1.0).mean(axis=0)
    head_peaks = peaks(record.activation[:, :, 4])
    tail_peaks = peaks(record.activation[:, :, 5])
    dips = peaks(-record.top_height, prominence=0.05, lookback=8)
    scores: list[Score] = []
    for i in range(brains * track_count):
        track = tracks[i % track_count]
        events = {
            "kick": (np.nonzero(record.strikes[:, i])[0] * dt).astype(np.float64),
            "snare": (np.nonzero(head_peaks[:, i])[0] * policy_dt).astype(np.float64),
            "hat": (np.nonzero(tail_peaks[:, i])[0] * policy_dt).astype(np.float64),
            "bounce": (np.nonzero(dips[:, i])[0] * dt).astype(np.float64),
        }
        parts: dict[str, float] = {}
        distance = np.zeros(0)
        for kind in ("kick", "snare", "hat", "bounce"):
            if kind == "bounce":
                hits = np.sort(np.concatenate([track.times("kick"), track.times("snare")]))
            else:
                hits = track.times(kind)
            hits = hits[hits >= FIRST_SCORED]
            recall, precision, distances = match(events[kind], hits)
            parts[kind] = recall * (0.1 + 0.9 * precision)
            if kind == "kick":
                distance = distances
        counted = np.concatenate([track.times("kick"), track.times("snare")])
        counted = np.sort(counted[counted >= FIRST_SCORED])
        variety = pose_variety(record.activation[:, i, :], counted, policy_dt)
        drift = float(min(np.mean(np.abs(record.back_x[:, i])) / 1.5, 1.0))
        fitness = (
            sum(WEIGHTS[k] * parts[k] for k in WEIGHTS)
            + 0.12 * variety * parts["kick"]
            + 0.08 * alive[i]
            + 0.06 * tall[i]
            - 0.1 * drift
        ) * (0.3 + 0.7 * alive[i])
        kicks = track.times("kick")
        bars = max((track.duration - FIRST_SCORED) / (60.0 / track.bpm * 4.0), 1.0)
        kick_events = events["kick"]
        matched_events = 0
        if kick_events.size and kicks.size:
            gap = np.min(np.abs(kick_events[:, None] - kicks[None, :]), axis=1)
            matched_events = int(np.sum(gap <= 0.12))
        scores.append(
            Score(
                fitness=float(fitness),
                kick=parts["kick"],
                snare=parts["snare"],
                hat=parts["hat"],
                bounce=parts["bounce"],
                variety=variety,
                alive=float(alive[i]),
                drift=drift,
                kick_hit_rate=float(np.mean(distance <= HIT_WINDOW)) if distance.size else 0.0,
                kick_error_ms=float(np.mean(np.minimum(distance, 0.5)) * 1000.0)
                if distance.size
                else 0.0,
                stray_stomps_per_bar=float((kick_events.size - matched_events) / bars),
            )
        )
    return scores
