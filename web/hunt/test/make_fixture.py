"""Record games from the Python simulation so the JavaScript engine can be checked against them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from atlas_model_lab.hunt import arena as A
from atlas_model_lab.hunt import brain
from atlas_model_lab.hunt.policies import ChaserPolicy, NeuralPolicy, RunnerPolicy
from atlas_model_lab.hunt.sim import World, play


def record(
    hunter_vec: np.ndarray | None, hider_vec: np.ndarray | None, seed: int, games: int
) -> dict[str, object]:
    layout = A.make_layouts(np.random.default_rng(seed), games)
    hunters = (
        ChaserPolicy() if hunter_vec is None else NeuralPolicy(np.tile(hunter_vec, (games, 1)))
    )
    hiders = RunnerPolicy() if hider_vec is None else NeuralPolicy(np.tile(hider_vec, (games, 1)))
    frames: list[np.ndarray] = []

    def keep(_: int, world: World) -> None:
        frames.append(world.xy.copy())

    outcome = play(layout, hunters, hiders, on_step=keep)
    stacked = np.stack(frames, axis=1)  # (games, steps, 4, 2)
    return {
        "hunters": None if hunter_vec is None else hunter_vec.tolist(),
        "hiders": None if hider_vec is None else hider_vec.tolist(),
        "layouts": [
            {
                "walls": layout.walls[i].tolist(),
                "xy": layout.xy[i].tolist(),
                "heading": layout.heading[i].tolist(),
            }
            for i in range(games)
        ],
        "positions": np.round(stacked, 12).tolist(),
        "survival": outcome.survival.tolist(),
    }


def make(
    path: Path, hunter_vec: np.ndarray, hider_vec: np.ndarray, expected_survival: float
) -> None:
    cases = {
        "brains": record(hunter_vec, hider_vec, 11, 6),
        "chaser_vs_runner": record(None, None, 12, 6),
        "brain_hunters_vs_runner": record(hunter_vec, None, 13, 6),
        "chaser_vs_brain_hiders": record(None, hider_vec, 14, 6),
    }
    cases["expected_survival"] = expected_survival  # type: ignore[assignment]
    path.write_text(json.dumps(cases), encoding="utf-8")


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    make(
        Path("/tmp/hunt/fixture.json"),
        brain.init_vector(rng) * 2,
        brain.init_vector(rng) * 2,
        0.0,
    )
