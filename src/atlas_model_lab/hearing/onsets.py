"""Find the moments in a recording where something new starts.

The idea is called spectral flux. Frame by frame, add up how much *louder* each band
has become compared with the recent past. Steady sounds add nothing; a drum hit makes
many bands jump at once, so the total spikes. Peaks in that total are the onsets.
The network then looks at the picture around each onset and says which drums it is.
"""

from __future__ import annotations

import numpy as np

from atlas_model_lab.hearing.features import FLOOR_DB, HOP, SAMPLE_RATE, FloatArray

MIN_GAP_SECONDS = 0.03
MEDIAN_SECONDS = 0.4
THRESHOLD_OFFSET = 6.0  # decibel-bands above the local median flux


def spectral_flux(grid: FloatArray) -> FloatArray:
    """Return the total rise in loudness at each frame, over the louder of two frames back."""

    clipped = np.maximum(grid, FLOOR_DB)
    previous = np.maximum(
        np.vstack([clipped[:1], clipped[:-1]]),
        np.vstack([clipped[:1], clipped[:1], clipped[:-2]])[: clipped.shape[0]],
    )
    return np.asarray(np.maximum(clipped - previous, 0.0).sum(axis=1), dtype=np.float64)


def pick_onsets(grid: FloatArray, *, offset: float = THRESHOLD_OFFSET) -> list[int]:
    """Return onset frame numbers: flux peaks above a moving threshold, at least 30 ms apart."""

    flux = spectral_flux(grid)
    half = max(1, int(MEDIAN_SECONDS * SAMPLE_RATE / HOP) // 2)
    gap = max(1, int(MIN_GAP_SECONDS * SAMPLE_RATE / HOP))
    padded = np.pad(flux, half, mode="edge")
    median = np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1), axis=1)
    threshold = median + offset
    peaks: list[int] = []
    for index in range(flux.size):
        lo, hi = max(0, index - 1), min(flux.size, index + 2)
        if flux[index] < threshold[index] or flux[index] < flux[lo:hi].max():
            continue
        if peaks and index - peaks[-1] < gap:
            if flux[index] > flux[peaks[-1]]:
                peaks[-1] = index
            continue
        peaks.append(index)
    return peaks


def frame_to_seconds(frame: int) -> float:
    return frame * HOP / SAMPLE_RATE
