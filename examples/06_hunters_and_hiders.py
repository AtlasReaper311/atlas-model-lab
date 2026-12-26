"""Stage 6: two teams of tiny networks learn hunters and hiders by playing each other.

This runs a short version of the training (about two minutes) and compares the result with the
networks you start from and with two hand-written players. The full run behind the preview page is
``python scripts/train_hunt.py``, which takes about an hour.
"""

from __future__ import annotations

import numpy as np

from atlas_model_lab.hunt import arena as A
from atlas_model_lab.hunt.evolve import HuntConfig, evolve
from atlas_model_lab.hunt.policies import ChaserPolicy, FrozenPolicy, NeuralPolicy, RunnerPolicy
from atlas_model_lab.hunt.report import test_layouts
from atlas_model_lab.hunt.sim import Policy, play


def main() -> None:
    config = HuntConfig(generations=30, snapshot_at=(0, 30), shaping_fades_at=15)
    print(f"Training for {config.generations} generations on {2 * config.pairs} brains a team...")
    run = evolve(config)
    games = 120
    layouts = test_layouts(games)

    def team(vector: np.ndarray) -> NeuralPolicy:
        return NeuralPolicy(np.tile(vector, (games, 1)))

    start_h, start_d = run.snapshots[0]
    end_h, end_d = run.snapshots[30]
    rows: dict[str, tuple[Policy, Policy]] = {
        "untrained hunters v untrained hiders": (team(start_h), team(start_d)),
        "trained hunters v untrained hiders": (team(end_h), team(start_d)),
        "untrained hunters v trained hiders": (team(start_h), team(end_d)),
        "trained hunters v trained hiders": (team(end_h), team(end_d)),
        "trained hunters v hand-written runner": (team(end_h), RunnerPolicy()),
        "hand-written chaser v trained hiders": (ChaserPolicy(), team(end_d)),
        "hand-written chaser v hiders standing still": (ChaserPolicy(), FrozenPolicy()),
    }
    print(
        f"\n{games} unseen games, {A.STEPS} steps each. Hiders caught, and share of clock lasted."
    )
    for name, (hunters, hiders) in rows.items():
        result = play(layouts, hunters, hiders)
        print(
            f"  {name:46s} caught {result.caught_fraction.mean():5.1%}"
            f"   hiders lasted {result.hider_score.mean():5.1%}"
        )


if __name__ == "__main__":
    main()
