"""Three ways to say "this window is odd", scored on one common scale.

Every detector returns a ratio per window. A ratio of 1.0 or more is a flag. That keeps the
comparison honest: the same windows, the same flag rule, only the notion of normal differs.

* ``FixedLimits``: plain limits that never change, the check a person would write first.
* ``RobustZ``: a median and spread per state per feature, learned from normal data.
* ``NeuralNormality``: one small autoencoder per state, built from this repository's own
  ``Dense`` and ``ReLU`` layers, trained to rebuild normal windows. A window it cannot rebuild
  is one it has not seen the like of.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from atlas_model_lab.layers import Dense, ReLU
from atlas_model_lab.machine_state.features import (
    FEATURE_FLOORS,
    FEATURE_NAMES,
    MAX_GAP_S,
    Windows,
)
from atlas_model_lab.machine_state.samples import METRICS

FloatArray = npt.NDArray[np.float64]

# A state needs at least this much distinct sampling before a model for it is trusted. Below it
# the engine says "not enough history" and gives no verdict, never an apparent "normal".
MIN_TRAIN_MINUTES = 120.0
THRESHOLD_MARGIN = 1.1
SUSTAIN_WINDOWS = 10  # must match the alert rule in evaluate.py


@dataclass(frozen=True, slots=True)
class FixedLimits:
    """Static limits on the window means. Does not depend on state or on any training."""

    cpu_pct: float = 90.0
    ram_pct: float = 90.0
    gpu_temp_c: float = 83.0
    vram_mb: float = 11990.0  # about 98 percent of a 12 GB card

    def score(self, windows: Windows) -> FloatArray:
        means = windows.features[:, : len(METRICS)]
        limits = np.array(
            [self.cpu_pct, self.ram_pct, np.inf, self.gpu_temp_c, self.vram_mb], dtype=np.float64
        )
        return np.asarray(np.max(means / limits, axis=1), dtype=np.float64)


def _scale(train: FloatArray) -> tuple[FloatArray, FloatArray]:
    centre = np.median(train, axis=0)
    mad = np.median(np.abs(train - centre), axis=0) * 1.4826
    return centre, np.maximum(mad, FEATURE_FLOORS)


def sustained_floor(raw: FloatArray, ends: FloatArray, k: int) -> float:
    """The smallest threshold at which ``raw`` never holds ``k`` flagged windows in a row.

    A sustained alert needs the smallest of ``k`` consecutive scores to reach the threshold, so
    the answer is the largest such minimum anywhere in the data. Runs are split at gaps.
    """

    best = 0.0
    start = 0
    for i in range(1, raw.size + 1):
        if i == raw.size or ends[i] - ends[i - 1] > MAX_GAP_S:
            run = raw[start:i]
            if run.size >= k:
                rolling = np.lib.stride_tricks.sliding_window_view(run, k).min(axis=1)
                best = max(best, float(rolling.max()))
            start = i
    return best


def _calibrated(raw: FloatArray, ends: FloatArray) -> float:
    """Threshold set for the alert rule that is actually used, not for single windows."""

    floor = sustained_floor(raw, ends, SUSTAIN_WINDOWS)
    return float(max(floor, np.quantile(raw, 0.99)) * THRESHOLD_MARGIN) if floor == 0.0 else float(
        floor * THRESHOLD_MARGIN
    )


def _split_calibration(count: int) -> int:
    """Index where the calibration tail starts: the last quarter, in time order."""

    return max(1, int(count * 0.75))


class RobustZ:
    """Per-state median and spread; score is the worst feature's distance in spreads."""

    def __init__(self) -> None:
        self.centre: dict[str, FloatArray] = {}
        self.scale: dict[str, FloatArray] = {}
        self.threshold: dict[str, float] = {}

    def fit(self, windows: Windows, states: Sequence[str]) -> None:
        for state in states:
            mask = np.array([s == state for s in windows.states])
            rows, ends = windows.features[mask], windows.end_ts[mask]
            if rows.shape[0] < 8:
                continue
            cut = _split_calibration(rows.shape[0])
            centre, scale = _scale(rows[:cut])
            raw = np.max(np.abs((rows - centre) / scale), axis=1)
            self.centre[state], self.scale[state] = centre, scale
            self.threshold[state] = _calibrated(raw[cut:], ends[cut:])

    def score(self, windows: Windows) -> FloatArray:
        out = np.full(windows.features.shape[0], np.nan, dtype=np.float64)
        for i, state in enumerate(windows.states):
            if state in self.centre:
                z = np.abs((windows.features[i] - self.centre[state]) / self.scale[state])
                out[i] = float(np.max(z)) / self.threshold[state]
        return out


class _Autoencoder:
    """10 -> 6 -> 3 -> 6 -> 10 with ReLU between, trained by Adam on mean squared error."""

    def __init__(self, width: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        sizes = [width, 6, 3, 6, width]
        self.dense = [
            Dense(a, b, weights=rng.normal(0.0, np.sqrt(2.0 / a), size=(a, b)))
            for a, b in zip(sizes[:-1], sizes[1:], strict=True)
        ]
        self.relus = [ReLU() for _ in self.dense[:-1]]

    def forward(self, x: FloatArray) -> FloatArray:
        values = x
        for i, layer in enumerate(self.dense):
            values = layer.forward(values)
            if i < len(self.relus):
                values = self.relus[i].forward(values)
        return values

    def fit(self, x: FloatArray, *, epochs: int, lr: float, noise: float, seed: int) -> float:
        rng = np.random.default_rng(seed + 1)
        params = self.parameters()
        first = [np.zeros_like(p) for p in params]
        second = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        loss = float("nan")
        for step in range(1, epochs + 1):
            noisy = x + rng.normal(0.0, noise, size=x.shape)
            diff = self.forward(noisy) - x
            loss = float(np.mean(diff**2))
            grad = 2.0 * diff / diff.size
            grads: list[FloatArray] = [np.empty(0)] * len(params)
            for index in range(len(self.dense) - 1, -1, -1):
                grad, dw, db = self.dense[index].backward(grad)
                if index > 0:
                    grad = self.relus[index - 1].backward(grad)
                grads[2 * index], grads[2 * index + 1] = dw, db
            for k, (param, g) in enumerate(zip(params, grads, strict=True)):
                first[k] = beta1 * first[k] + (1 - beta1) * g
                second[k] = beta2 * second[k] + (1 - beta2) * g * g
                m_hat = first[k] / (1 - beta1**step)
                v_hat = second[k] / (1 - beta2**step)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
        return loss

    def parameters(self) -> list[FloatArray]:
        out: list[FloatArray] = []
        for layer in self.dense:
            out.extend([layer.weights, layer.bias])
        return out


class NeuralNormality:
    """One autoencoder per state, each trained only on that state's normal windows."""

    def __init__(
        self,
        *,
        seed: int = 0,
        epochs: int = 1500,
        lr: float = 0.01,
        noise: float = 1.0,
        ensemble: int = 5,
    ):
        self.seed, self.epochs, self.lr, self.noise = seed, epochs, lr, noise
        self.ensemble = ensemble
        self.centre: dict[str, FloatArray] = {}
        self.scale: dict[str, FloatArray] = {}
        self.nets: dict[str, list[_Autoencoder]] = {}
        self.threshold: dict[str, float] = {}
        self.train_minutes: dict[str, float] = {}

    def _errors(self, state: str, rows: FloatArray) -> FloatArray:
        z = (rows - self.centre[state]) / self.scale[state]
        return np.asarray((self._rebuild(state, z) - z) ** 2, dtype=np.float64)

    def _rebuild(self, state: str, z: FloatArray) -> FloatArray:
        """Mean rebuild across the ensemble; averaging steadies what one small net does by luck."""

        return np.asarray(np.mean([net.forward(z) for net in self.nets[state]], axis=0))

    def fit(self, windows: Windows, states: Sequence[str] | None = None) -> None:
        wanted = list(states) if states is not None else sorted(set(windows.states))
        for state in wanted:
            mask = np.array([s == state for s in windows.states])
            rows, ends = windows.features[mask], windows.end_ts[mask]
            minutes = rows.shape[0] * 0.5
            self.train_minutes[state] = minutes
            if minutes < MIN_TRAIN_MINUTES:
                continue  # not enough history: no model, no verdict
            cut = _split_calibration(rows.shape[0])
            centre, scale = _scale(rows[:cut])
            self.centre[state], self.scale[state] = centre, scale
            # Train extra members and keep the best fits: a ReLU net sometimes dies on a bad
            # start, and one dead member would blunt the whole ensemble.
            fitted: list[tuple[float, _Autoencoder]] = []
            for member in range(self.ensemble + 3):
                net = _Autoencoder(rows.shape[1], self.seed * 100 + member)
                loss = net.fit(
                    (rows[:cut] - centre) / scale,
                    epochs=self.epochs,
                    lr=self.lr,
                    noise=self.noise,
                    seed=self.seed * 100 + member,
                )
                fitted.append((loss, net))
            fitted.sort(key=lambda pair: pair[0])
            self.nets[state] = [net for _, net in fitted[: self.ensemble]]
            per_window = self._errors(state, rows).mean(axis=1)
            self.threshold[state] = _calibrated(per_window[cut:], ends[cut:])

    def has_state(self, state: str) -> bool:
        return state in self.nets

    def score(self, windows: Windows) -> FloatArray:
        out = np.full(windows.features.shape[0], np.nan, dtype=np.float64)
        for state in self.nets:
            mask = np.array([s == state for s in windows.states])
            if mask.any():
                err = self._errors(state, windows.features[mask]).mean(axis=1)
                out[mask] = err / self.threshold[state]
        return out

    def explain(
        self, features: FloatArray, state: str, top: int = 2
    ) -> list[dict[str, float | str]]:
        """The features that moved furthest from normal, with the typical value for each."""

        z = (features - self.centre[state]) / self.scale[state]
        recon = self._rebuild(state, z.reshape(1, -1))[0]
        order = np.argsort(-np.abs(z - recon))
        found: list[dict[str, float | str]] = []
        for index in order[: top * 3]:
            name = FEATURE_NAMES[int(index)]
            if not name.endswith(".mean") and len(found) >= top:
                continue
            found.append(
                {
                    "feature": name,
                    "value": float(features[index]),
                    "typical": float(self.centre[state][index]),
                }
            )
            if len(found) >= top:
                break
        return found

    def model_id(self) -> str:
        digest = hashlib.sha256()
        for state in sorted(self.nets):
            for net in self.nets[state]:
                for array in net.parameters():
                    digest.update(np.asarray(array, dtype=np.float32).tobytes())
            digest.update(self.centre[state].astype(np.float32).tobytes())
        return digest.hexdigest()[:16]

    def save(self, path: Path) -> None:
        arrays: dict[str, FloatArray] = {}
        meta: dict[str, object] = {
            "schema": "atlas-machine-state-model/v1",
            "features": list(FEATURE_NAMES),
            "threshold": self.threshold,
            "train_minutes": self.train_minutes,
            "seed": self.seed,
            "ensemble": self.ensemble,
        }
        for state, nets in self.nets.items():
            arrays[f"{state}__centre"] = self.centre[state]
            arrays[f"{state}__scale"] = self.scale[state]
            for member, net in enumerate(nets):
                for i, param in enumerate(net.parameters()):
                    arrays[f"{state}__m{member}__p{i}"] = param
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)

    @classmethod
    def load(cls, path: Path) -> NeuralNormality:
        model = cls()
        with np.load(path, allow_pickle=False) as archive:
            meta: Mapping[str, object] = json.loads(str(archive["meta"]))
            if meta.get("schema") != "atlas-machine-state-model/v1":
                raise ValueError("unrecognised model file")
            thresholds: Mapping[str, float] = meta["threshold"]  # type: ignore[assignment]
            minutes: Mapping[str, float] = meta["train_minutes"]  # type: ignore[assignment]
            model.threshold = {k: float(v) for k, v in thresholds.items()}
            model.train_minutes = {k: float(v) for k, v in minutes.items()}
            for state in model.threshold:
                model.centre[state] = np.asarray(archive[f"{state}__centre"], dtype=np.float64)
                model.scale[state] = np.asarray(archive[f"{state}__scale"], dtype=np.float64)
                members: list[_Autoencoder] = []
                for member in range(int(meta.get("ensemble", 1))):  # type: ignore[call-overload]
                    net = _Autoencoder(len(FEATURE_NAMES), 0)
                    for i, layer in enumerate(net.dense):
                        prefix = f"{state}__m{member}__p"
                        layer.weights = np.asarray(archive[f"{prefix}{2 * i}"], dtype=np.float64)
                        layer.bias = np.asarray(archive[f"{prefix}{2 * i + 1}"], dtype=np.float64)
                    members.append(net)
                model.nets[state] = members
        return model
