"""Turn a run of samples into fixed-size windows the networks can read."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from atlas_model_lab.machine_state.samples import (
    FLOORS,
    GAMING_GPU_PCT,
    GAMING_POWER_W,
    METRICS,
    Sample,
    label_states,
)

FloatArray = npt.NDArray[np.float64]

WINDOW = 6  # samples; three minutes at the 30 second sampler interval
SAMPLE_INTERVAL_S = 30.0
MAX_GAP_S = 3.0 * SAMPLE_INTERVAL_S  # a longer silence ends a run (sleep, reboot, sampler down)

LOAD_AGE_CAP_H = 6.0
LOAD_AGE_RESET_GAP_S = 3600.0  # a silence this long means the PC was off or asleep: cold again

FEATURE_NAMES: tuple[str, ...] = (
    tuple(f"{name}.mean" for name in METRICS)
    + tuple(f"{name}.std" for name in METRICS)
    + ("load_age_h",)
)
FEATURE_FLOORS: FloatArray = np.array(
    [FLOORS[name] for name in METRICS] + [FLOORS[name] * 0.5 for name in METRICS] + [0.25],
    dtype=np.float64,
)


@dataclass(frozen=True, slots=True)
class Windows:
    """Features for every clean window, with where each one ends and which state it is in."""

    features: FloatArray  # shape (n, 10)
    end_ts: FloatArray  # shape (n,)
    states: list[str]
    sample_index: list[int]  # index of the last sample in each window


def split_runs(samples: Sequence[Sample], max_gap_s: float = MAX_GAP_S) -> list[tuple[int, int]]:
    """Return half-open ``(start, stop)`` index ranges with no gap above ``max_gap_s``."""

    runs: list[tuple[int, int]] = []
    start = 0
    for i in range(1, len(samples)):
        if samples[i].ts - samples[i - 1].ts > max_gap_s or samples[i].ts <= samples[i - 1].ts:
            runs.append((start, i))
            start = i
    if samples:
        runs.append((start, len(samples)))
    return runs


def load_ages(samples: Sequence[Sample]) -> FloatArray:
    """Hours since the last heavy load (gaming-level GPU work or Ramone's server busy), capped.

    A GPU that has just worked hard is allowed to be warm, so temperature only means something
    next to this number. The first reading of a recording counts as just loaded, since what came
    before is unknown. A long silence resets it to cold.
    """

    ages = np.zeros(len(samples), dtype=np.float64)
    last_heavy = samples[0].ts if samples else 0.0
    previous = samples[0].ts if samples else 0.0
    for i, sample in enumerate(samples):
        if sample.ts - previous > LOAD_AGE_RESET_GAP_S:
            last_heavy = sample.ts - LOAD_AGE_CAP_H * 3600.0
        if (
            sample.gpu_util_pct >= GAMING_GPU_PCT
            or (sample.gpu_power_w or 0.0) >= GAMING_POWER_W
            or sample.llm_busy
        ):
            last_heavy = sample.ts
        previous = sample.ts
        ages[i] = min(LOAD_AGE_CAP_H, (sample.ts - last_heavy) / 3600.0)
    return ages


def window_features(samples: Sequence[Sample], window: int = WINDOW) -> Windows:
    """Build windows over every gap-free run.

    A window is kept only when all its samples are in one state, and an idle window never holds a
    sample at gaming load. Windows that straddle a state change are skipped, so a game starting
    is never scored as an odd idle machine.
    """

    states_all = label_states(samples)
    ages = load_ages(samples)
    rows: list[FloatArray] = []
    ends: list[float] = []
    states: list[str] = []
    indexes: list[int] = []
    for start, stop in split_runs(samples):
        for last in range(start + window - 1, stop):
            first = last - window + 1
            block_states = states_all[first : last + 1]
            if len(set(block_states)) != 1:
                continue
            if any(samples[i].excluded for i in range(first, last + 1)):
                continue  # our own render or training was running; not normal to learn
            if block_states[0] in ("idle", "light_use") and any(
                samples[i].gpu_util_pct >= GAMING_GPU_PCT
                or (samples[i].gpu_power_w or 0.0) >= GAMING_POWER_W
                for i in range(first, last + 1)
            ):
                continue  # a single hot sample inside an "idle" window is a transition, not idle
            block = np.array(
                [samples[i].values() for i in range(first, last + 1)], dtype=np.float64
            )
            rows.append(np.concatenate([block.mean(axis=0), block.std(axis=0), [ages[last]]]))
            ends.append(samples[last].ts)
            states.append(block_states[0])
            indexes.append(last)
    features = np.array(rows, dtype=np.float64) if rows else np.zeros((0, len(FEATURE_NAMES)))
    return Windows(features, np.array(ends, dtype=np.float64), states, indexes)


def minutes_covered(windows: Windows, state: str) -> float:
    """Minutes of distinct sampling behind the windows of one state (stride is one sample)."""

    count = sum(1 for s in windows.states if s == state)
    return count * SAMPLE_INTERVAL_S / 60.0
