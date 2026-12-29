"""Load recordings, run the three detectors on data they have not seen, and report plainly.

Two things are measured and they are kept apart:

* False alarms on held-out *real* data. Nothing in that data is a fault, so every alert is false.
* Detection of faults that were *injected* into held-out real data. The faults are invented by
  this module, so that number says how well each detector finds the kinds of fault listed here
  and nothing more. It is not proof about real failures.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from atlas_model_lab.machine_state.detectors import (
    MIN_TRAIN_MINUTES,
    SUSTAIN_WINDOWS,
    FixedLimits,
    NeuralNormality,
    RobustZ,
)
from atlas_model_lab.machine_state.features import (
    MAX_GAP_S,
    SAMPLE_INTERVAL_S,
    WINDOW,
    Windows,
    split_runs,
    window_features,
)
from atlas_model_lab.machine_state.samples import STATES, Sample, label_states, parse_iso

FloatArray = npt.NDArray[np.float64]

REARM_S = 1800.0  # an episode ends after this long without a flagged window
TRAIN_FRACTION = 0.7
INJECT_SAMPLES = 40  # twenty minutes
DETECT_GRACE_S = 600.0

_DETECTOR_KEYS = {
    "cpu.overall_pct": "cpu_pct",
    "ram.pct": "ram_pct",
    "gpu.utilisation_pct": "gpu_util_pct",
    "gpu.temperature_c": "gpu_temp_c",
    "gpu.vram_used_mb": "vram_mb",
}


# ---------------------------------------------------------------- loading


def load_jsonl(paths: Iterable[Path]) -> list[Sample]:
    """Read recorder files; skip bad lines, sort by time, drop repeated timestamps."""

    found: dict[float, Sample] = {}
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if isinstance(record, dict):
                    sample = Sample.from_record(record)
                    if sample is not None:
                        found[sample.ts] = sample
    return [found[ts] for ts in sorted(found)]


def load_sampler_state(path: Path) -> list[Sample]:
    """Rebuild samples from the sampler's own saved detector state (about 512 recent readings).

    That file holds the five core numbers only, and no Ollama block, so ``ramone_busy`` cannot
    be told apart in this data.
    """

    payload = json.loads(path.read_text(encoding="utf-8"))
    series: dict[str, dict[float, float]] = {}
    for key, short in _DETECTOR_KEYS.items():
        detector = payload["detectors"][key]
        stamps = [parse_iso(t) for t in detector["times"]]
        series[short] = {
            t: float(v) for t, v in zip(stamps, detector["values"], strict=True) if t is not None
        }
    common = sorted(set.intersection(*(set(m) for m in series.values())))
    return [
        Sample(
            ts=ts,
            cpu_pct=series["cpu_pct"][ts],
            ram_pct=series["ram_pct"][ts],
            gpu_util_pct=series["gpu_util_pct"][ts],
            gpu_temp_c=series["gpu_temp_c"][ts],
            vram_mb=series["vram_mb"][ts],
        )
        for ts in common
    ]


# ---------------------------------------------------------------- alerts


def sustained_alerts(
    ratios: FloatArray, ends: FloatArray, *, k: int = SUSTAIN_WINDOWS, rearm_s: float = REARM_S
) -> list[float]:
    """Times at which a person would have been told: ``k`` flagged windows in a row, then quiet
    for ``rearm_s`` before the same episode may alert again. NaN (no verdict) is never a flag."""

    alerts: list[float] = []
    streak = 0
    in_episode = False
    last_flag = -np.inf
    previous = -np.inf
    for ratio, ts in zip(ratios, ends, strict=True):
        if ts - previous > MAX_GAP_S:
            streak = 0
        previous = float(ts)
        flagged = bool(ratio >= 1.0)
        if flagged:
            last_flag = float(ts)
            streak += 1
            if streak >= k and not in_episode:
                alerts.append(float(ts))
                in_episode = True
        else:
            streak = 0
            if in_episode and ts - last_flag > rearm_s:
                in_episode = False
    return alerts


# ---------------------------------------------------------------- faults


def _ramp(i: int, n: int, over: int) -> float:
    return min(1.0, (i + 1) / over) if over else 1.0


FAULTS: dict[str, tuple[str, Callable[[Sample, int, int], Sample]]] = {
    "gpu_runs_hot": (
        "GPU 12 C hotter than usual at the same load (fan or airflow trouble)",
        lambda s, i, n: replace(s, gpu_temp_c=s.gpu_temp_c + 12.0 * _ramp(i, n, 6)),
    ),
    "background_cpu_load": (
        "CPU held near 30 percent while nothing is running",
        lambda s, i, n: replace(s, cpu_pct=max(s.cpu_pct, 30.0 + (i % 5))),
    ),
    "ram_creep": (
        "RAM climbing 8 points over twenty minutes (a leak)",
        lambda s, i, n: replace(s, ram_pct=s.ram_pct + 8.0 * (i + 1) / n),
    ),
    "gpu_slightly_warm": (
        "GPU 4 C warmer than usual at the same load (a subtle one)",
        lambda s, i, n: replace(s, gpu_temp_c=s.gpu_temp_c + 4.0 * _ramp(i, n, 6)),
    ),
    "light_background_cpu": (
        "CPU held near 12 percent while nothing is running (a subtle one)",
        lambda s, i, n: replace(s, cpu_pct=max(s.cpu_pct, 12.0 + (i % 3))),
    ),
    "small_ram_creep": (
        "RAM climbing 3 points over twenty minutes (a subtle one)",
        lambda s, i, n: replace(s, ram_pct=s.ram_pct + 3.0 * (i + 1) / n),
    ),
    "gpu_far_too_hot": (
        "GPU at 90 C (obvious, the easy case)",
        lambda s, i, n: replace(s, gpu_temp_c=90.0),
    ),
}


def inject(samples: Sequence[Sample], fault: str, start: int, length: int) -> list[Sample]:
    """Return a copy of ``samples`` with ``fault`` applied to ``length`` samples from ``start``."""

    _, apply = FAULTS[fault]
    out = list(samples)
    for i in range(length):
        out[start + i] = apply(out[start + i], i, length)
    return out


# ---------------------------------------------------------------- evaluation


def _longest_run(samples: Sequence[Sample], cutoff: float, state: str) -> tuple[int, int]:
    labels = label_states(samples)
    best = (0, 0)
    for start, stop in split_runs(samples):
        i = start
        while i < stop:
            if labels[i] == state and samples[i].ts > cutoff:
                j = i
                while j < stop and labels[j] == state:
                    j += 1
                if j - i > best[1] - best[0]:
                    best = (i, j)
                i = j
            else:
                i += 1
    return best


def _longest_run_between(
    samples: Sequence[Sample], lo: float, hi: float, state: str
) -> tuple[int, int]:
    """Longest gap-free run of ``state`` readings that all fall in ``[lo, hi)``."""

    labels = label_states(samples)
    best = (0, 0)
    for start, stop in split_runs(samples):
        i = start
        while i < stop:
            if labels[i] == state and lo <= samples[i].ts < hi:
                j = i
                while j < stop and labels[j] == state and lo <= samples[j].ts < hi:
                    j += 1
                if j - i > best[1] - best[0]:
                    best = (i, j)
                i = j
            else:
                i += 1
    return best


def _state_cutoffs(samples: Sequence[Sample], windows: Windows) -> dict[str, float]:
    cuts: dict[str, float] = {}
    for state in STATES:
        pairs = zip(windows.end_ts, windows.states, strict=True)
        ends = np.array([e for e, s in pairs if s == state])
        if ends.size:
            cuts[state] = float(ends[max(0, int(ends.size * TRAIN_FRACTION) - 1)])
    return cuts


def _train_view(windows: Windows, cuts: Mapping[str, float]) -> Windows:
    keep = [i for i, (e, s) in enumerate(zip(windows.end_ts, windows.states, strict=True))
            if s in cuts and e <= cuts[s]]
    return Windows(
        windows.features[keep],
        windows.end_ts[keep],
        [windows.states[i] for i in keep],
        [windows.sample_index[i] for i in keep],
    )


def _scores(detectors: Mapping[str, Any], windows: Windows) -> dict[str, FloatArray]:
    return {name: det.score(windows) for name, det in detectors.items()}


def evaluate(
    samples: Sequence[Sample],
    *,
    seed: int = 0,
    trials: int = 30,
    epochs: int = 1500,
    noise: float = 1.0,
    holdout_before: float | None = None,
    train_after: float | None = None,
    blocks: Mapping[str, tuple[float, float]] | None = None,
    train_ranges: Sequence[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Train on the first 70 percent of each state's time, test on the rest.

    With ``holdout_before`` set, the test block is every reading before that time and training
    uses only windows ending after ``train_after``; the last quarter of those, in time order,
    sets the threshold. Nothing about the test block is used to choose anything.

    With ``blocks`` (state to ``(from, to)`` times) and ``train_ranges`` set, each state is
    tested on its own block and trained only on windows ending inside the training ranges.
    """

    windows = window_features(samples)
    if holdout_before is not None:
        blocks = {s: (-np.inf, holdout_before) for s in STATES}
        train_ranges = [(train_after or holdout_before, np.inf)]
    if blocks is None:
        cuts = _state_cutoffs(samples, windows)
        train = _train_view(windows, cuts)
    else:
        ranges = train_ranges or []
        keep = [
            i for i, e in enumerate(windows.end_ts) if any(a <= e < b for a, b in ranges)
        ]
        train = Windows(
            windows.features[keep],
            windows.end_ts[keep],
            [windows.states[i] for i in keep],
            [windows.sample_index[i] for i in keep],
        )
        cuts = {s: 0.0 for s in STATES}
    trained_states = [
        s for s in STATES if s in cuts and train.states.count(s) * 0.5 >= MIN_TRAIN_MINUTES
    ]
    neural = NeuralNormality(seed=seed, epochs=epochs, noise=noise)
    neural.fit(train, trained_states)
    robust = RobustZ()
    robust.fit(train, trained_states)
    detectors: dict[str, Any] = {
        "fixed_limits": FixedLimits(),
        "robust_z": robust,
        "neural": neural,
    }

    rng = np.random.default_rng(seed)
    report: dict[str, Any] = {
        "samples": len(samples),
        "hours_recorded": (samples[-1].ts - samples[0].ts) / 3600.0 if samples else 0.0,
        "states": {},
        "detectors": list(detectors),
        "sustain_windows": SUSTAIN_WINDOWS,
        "min_train_minutes": MIN_TRAIN_MINUTES,
    }
    for state in STATES:
        minutes = windows.states.count(state) * SAMPLE_INTERVAL_S / 60.0
        entry: dict[str, Any] = {"minutes_seen": round(minutes, 1)}
        if state not in trained_states:
            entry["status"] = "not enough history; no verdicts given"
            report["states"][state] = entry
            continue
        if blocks is None:
            start, stop = _longest_run(samples, cuts[state], state)
        else:
            if state not in blocks:
                entry["status"] = "no test block given"
                report["states"][state] = entry
                continue
            lo, hi = blocks[state]
            start, stop = _longest_run_between(samples, lo, hi, state)
        run = list(samples[start:stop])
        entry["status"] = "evaluated"
        entry["test_minutes"] = round(len(run) * SAMPLE_INTERVAL_S / 60.0, 1)
        if len(run) < WINDOW + INJECT_SAMPLES + 5:
            entry["status"] = "test run too short to evaluate"
            report["states"][state] = entry
            continue
        clean = window_features(run)
        test_hours = len(run) * SAMPLE_INTERVAL_S / 3600.0
        if blocks is not None:
            # False alarms are counted over every held-out window of this state, not just the
            # longest run; the longest run is only where faults are injected.
            block = [x for x in samples if lo <= x.ts < hi]
            every = window_features(block)
            keep = [i for i, st in enumerate(every.states) if st == state]
            clean = Windows(
                every.features[keep],
                every.end_ts[keep],
                [every.states[i] for i in keep],
                [every.sample_index[i] for i in keep],
            )
            test_hours = len(keep) * SAMPLE_INTERVAL_S / 3600.0
            entry["test_minutes"] = round(test_hours * 60.0, 1)
        clean_scores = _scores(detectors, clean)
        entry["false_alarms"] = {
            name: {
                "alerts": len(sustained_alerts(ratios, clean.end_ts)),
                "per_day_if_it_continued": round(
                    len(sustained_alerts(ratios, clean.end_ts)) / test_hours * 24.0, 1
                ),
            }
            for name, ratios in clean_scores.items()
        }
        entry["flagged_window_share"] = {
            name: round(float(np.mean(ratios[~np.isnan(ratios)] >= 1.0)), 4)
            for name, ratios in clean_scores.items()
            if (~np.isnan(ratios)).any()
        }
        entry["faults"] = {}
        for fault, (description, _) in FAULTS.items():
            hits: dict[str, list[float]] = {name: [] for name in detectors}
            for _ in range(trials):
                at = int(rng.integers(WINDOW, len(run) - INJECT_SAMPLES))
                bad = inject(run, fault, at, INJECT_SAMPLES)
                bad_windows = window_features(bad)
                t0 = bad[at].ts
                t1 = bad[at + INJECT_SAMPLES - 1].ts + DETECT_GRACE_S
                for name, ratios in _scores(detectors, bad_windows).items():
                    # rearm_s=0: a real blip earlier in the run must not hide a later fault.
                    alerts = sustained_alerts(ratios, bad_windows.end_ts, rearm_s=0.0)
                    inside = [a for a in alerts if t0 <= a <= t1]
                    hits[name].append((inside[0] - t0) / 60.0 if inside else np.nan)
            entry["faults"][fault] = {
                "description": description,
                "trials": trials,
                "detected": {
                    name: int(np.sum(~np.isnan(v))) for name, v in hits.items()
                },
                "median_minutes_to_alert": {
                    name: (round(float(np.nanmedian(v)), 1) if not np.all(np.isnan(v)) else None)
                    for name, v in hits.items()
                },
            }
        report["states"][state] = entry
    report["model_id"] = neural.model_id() if neural.nets else None
    return report


def render_markdown(report: Mapping[str, Any]) -> str:
    """A short plain-text table of the report, safe to paste (numbers only)."""

    lines = [
        f"Recorded: {report['hours_recorded']:.1f} hours, {report['samples']} samples.",
        f"An alert needs {report['sustain_windows']} odd windows in a row (about 5 minutes).",
        "",
    ]
    for state, entry in report["states"].items():
        lines.append(f"## {state}: {entry['minutes_seen']} minutes seen, {entry['status']}")
        if "false_alarms" not in entry:
            lines.append("")
            continue
        lines.append(f"Held-out test: {entry['test_minutes']} minutes of real data, no faults.")
        lines.append("False alarms (alerts per day if that rate held):")
        for name, v in entry["false_alarms"].items():
            lines.append(f"- {name}: {v['alerts']} alerts, {v['per_day_if_it_continued']} per day")
        lines.append("Injected faults found (of the trials, with median minutes to alert):")
        for fault, v in entry["faults"].items():
            row = ", ".join(
                f"{name} {v['detected'][name]}/{v['trials']}"
                + (
                    f" ({v['median_minutes_to_alert'][name]} min)"
                    if v["median_minutes_to_alert"][name] is not None
                    else ""
                )
                for name in report["detectors"]
            )
            lines.append(f"- {fault}: {row}")
        lines.append("")
    return "\n".join(lines)
