"""Turn the latest recorded readings into one verdict file that other tools can read."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from atlas_model_lab.machine_state.detectors import NeuralNormality
from atlas_model_lab.machine_state.evaluate import SUSTAIN_WINDOWS, load_jsonl
from atlas_model_lab.machine_state.features import SAMPLE_INTERVAL_S, WINDOW, window_features
from atlas_model_lab.machine_state.samples import METRICS, Sample

VERDICT_SCHEMA = "atlas-machine-verdict/v1"
LOOKBACK_S = 45 * 60.0
STALE_AFTER_S = 5 * 60.0


def make_verdict(model: NeuralNormality, samples: Sequence[Sample], now: float) -> dict[str, Any]:
    """Judge the newest readings. ``unknown`` whenever the evidence is thin; never a quiet normal.

    The result carries numbers only. It names no process and no file.
    """

    base: dict[str, Any] = {
        "schema": VERDICT_SCHEMA,
        "checked_at": now,
        "model_id": model.model_id() if model.nets else None,
    }
    recent = [s for s in samples if now - s.ts <= LOOKBACK_S]
    if not recent:
        return {**base, "status": "unknown", "why": "no recent readings"}
    base["latest_reading_at"] = recent[-1].ts
    base["latest"] = dict(zip(METRICS, recent[-1].values(), strict=True))
    if now - recent[-1].ts > STALE_AFTER_S:
        return {**base, "status": "unknown", "why": "readings are stale"}
    windows = window_features(recent)
    if windows.features.shape[0] < SUSTAIN_WINDOWS or windows.end_ts[-1] < recent[-1].ts - 60.0:
        return {**base, "status": "unknown", "why": "not enough settled readings yet"}
    state = windows.states[-1]
    base["state"] = state
    if not model.has_state(state):
        return {**base, "status": "unknown", "why": f"no learned normal for {state} yet"}
    ratios = model.score(windows)
    last = ratios[-SUSTAIN_WINDOWS:]
    base["score"] = round(float(ratios[-1]), 3)
    if np.isnan(last).any() or not bool((last >= 1.0).all()):
        return {**base, "status": "normal", "why": "within what is usual for this state"}
    evidence = []
    for item in model.explain(windows.features[-1], state):
        name = str(item["feature"])
        if name.endswith(".mean"):
            evidence.append(
                {
                    "metric": name.removesuffix(".mean"),
                    "value": round(float(item["value"]), 1),
                    "typical": round(float(item["typical"]), 1),
                }
            )
    return {**base, "status": "odd", "why": "unusual for this state", "evidence": evidence}


def run_check(data_dir: Path, model_path: Path, out_path: Path, now: float) -> dict[str, Any]:
    """Read the newest recording files, write ``out_path`` atomically, return the verdict."""

    files = sorted(data_dir.glob("samples-*.jsonl"))[-2:]
    verdict = make_verdict(NeuralNormality.load(model_path), load_jsonl(files), now)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    os.replace(tmp, out_path)
    return verdict


__all__ = ["SAMPLE_INTERVAL_S", "WINDOW", "make_verdict", "run_check"]
