"""Honest measurement: every snapshot plays every other snapshot, and the hand-written players.

All numbers come from the same fixed set of games that training never saw (different layouts and
different random seed). Two measures are used. ``survival`` is the share of the clock a hider lasts,
averaged over both hiders (1 means untouched). ``caught`` is the share of hiders that were tagged
before the clock ran out.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from atlas_model_lab.hunt import arena as A
from atlas_model_lab.hunt.policies import ChaserPolicy, FrozenPolicy, NeuralPolicy, RunnerPolicy
from atlas_model_lab.hunt.sim import Policy, play

FloatArray = npt.NDArray[np.float64]


def load_snapshots(path: Path) -> tuple[list[int], FloatArray, FloatArray]:
    data = np.load(path)
    gens = sorted({int(n.split("_")[1]) for n in data.files})
    hunters = np.stack([data[f"hunters_{g:05d}"] for g in gens])
    hiders = np.stack([data[f"hiders_{g:05d}"] for g in gens])
    return gens, hunters, hiders


def test_layouts(count: int = 300) -> A.Layout:
    """Games the trainer never saw: a separate seed and a separate draw of walls and spawns."""

    return A.make_layouts(np.random.default_rng(777_001), count)


def _team(vector: FloatArray, games: int) -> NeuralPolicy:
    return NeuralPolicy(np.tile(vector, (games, 1)))


def measure(layouts: A.Layout, hunters: Policy, hiders: Policy) -> dict[str, float]:
    result = play(layouts, hunters, hiders)
    return {
        "survival": float(result.hider_score.mean()),
        "caught": float(result.caught_fraction.mean()),
    }


def evaluate(
    gens: list[int], hunters: FloatArray, hiders: FloatArray, games: int = 300
) -> dict[str, Any]:
    layouts = test_layouts(games)
    count = len(gens)
    cross_survival = np.zeros((count, count))
    cross_caught = np.zeros((count, count))
    for i in range(count):
        for j in range(count):
            m = measure(layouts, _team(hunters[i], games), _team(hiders[j], games))
            cross_survival[i, j] = m["survival"]
            cross_caught[i, j] = m["caught"]
    versus_runner = [
        measure(layouts, _team(hunters[i], games), RunnerPolicy()) for i in range(count)
    ]
    versus_frozen = [
        measure(layouts, _team(hunters[i], games), FrozenPolicy()) for i in range(count)
    ]
    versus_chaser = [
        measure(layouts, ChaserPolicy(), _team(hiders[j], games)) for j in range(count)
    ]
    scripted = {
        "chaser_vs_runner": measure(layouts, ChaserPolicy(), RunnerPolicy()),
        "chaser_vs_frozen": measure(layouts, ChaserPolicy(), FrozenPolicy()),
    }
    return {
        "games": games,
        "generations": gens,
        "cross_survival": cross_survival.round(4).tolist(),
        "cross_caught": cross_caught.round(4).tolist(),
        "hunters_vs_runner": versus_runner,
        "hunters_vs_frozen": versus_frozen,
        "hiders_vs_chaser": versus_chaser,
        "scripted": scripted,
    }
