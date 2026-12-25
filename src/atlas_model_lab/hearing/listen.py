"""Listen to a whole recording and write down every hit as a timed list."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from atlas_model_lab.hearing.features import (
    SAMPLE_RATE,
    FloatArray,
    change_grid,
    log_mel,
    patch_at,
)
from atlas_model_lab.hearing.model import HearingNet
from atlas_model_lab.hearing.onsets import frame_to_seconds, pick_onsets
from atlas_model_lab.hearing.synth import DRUMS

# the detector reports a peak about this long after the sound really starts
DETECTOR_DELAY_SECONDS = 0.0


@dataclass(frozen=True, slots=True)
class Hit:
    time: float
    drum: str
    confidence: float


def listen(
    net: HearingNet,
    samples: FloatArray,
    *,
    threshold: float = 0.5,
) -> list[Hit]:
    """Return one ``Hit`` per drum the network is at least ``threshold`` sure of, per onset."""

    grid = log_mel(samples)
    onsets = pick_onsets(grid)
    if not onsets:
        return []
    rises = change_grid(grid)
    pictures = np.array([patch_at(grid, frame, rises) for frame in onsets])
    probabilities = net.probabilities(pictures)
    hits: list[Hit] = []
    for frame, row in zip(onsets, probabilities, strict=True):
        for index, drum in enumerate(DRUMS):
            if row[index] >= threshold:
                time = max(0.0, frame_to_seconds(frame) - DETECTOR_DELAY_SECONDS)
                hits.append(Hit(round(time, 4), drum, round(float(row[index]), 3)))
    return hits


def estimate_bpm(hits: list[Hit]) -> float:
    """A rough tempo from the gaps between kicks (or any hits if there are no kicks)."""

    times = sorted(h.time for h in hits if h.drum == "kick") or sorted(h.time for h in hits)
    gaps = np.diff(times)
    gaps = gaps[gaps > 0.15]
    if gaps.size == 0:
        return 120.0
    bpm = 60.0 / float(np.median(gaps))
    while bpm < 70.0:
        bpm *= 2.0
    while bpm > 180.0:
        bpm /= 2.0
    return round(bpm, 1)


def hits_to_json(
    hits: list[Hit], *, duration: float, source: str, bpm: float | None = None
) -> dict[str, object]:
    """The simple timed list other projects read.

    ``hits`` maps each drum to its sorted times in seconds, which is the shape the dancing
    creature and Atlas Motion read. ``events`` is the same information as one flat list in
    time order, with the network's confidence. ``bpm`` is a rough estimate unless given.
    """

    ordered = sorted(hits, key=lambda h: (h.time, h.drum))
    return {
        "schema": "atlas-model-lab/hits/v2",
        "name": source,
        "source": source,
        "sampleRate": SAMPLE_RATE,
        "duration": round(duration, 3),
        "bpm": bpm if bpm is not None else estimate_bpm(hits),
        "hits": {d: [h.time for h in ordered if h.drum == d] for d in DRUMS},
        "events": [{"t": h.time, "drum": h.drum, "confidence": h.confidence} for h in ordered],
    }
