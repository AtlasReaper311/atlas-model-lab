"""Stage 5 side quest: a creature that learns to keep time to drums.

Loads the trained brain, lets it dance to a song it never trained on, and prints how well it
kept time next to an untrained brain. Train your own with ``scripts/train_dancer.py``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from atlas_model_lab.dance import brain
from atlas_model_lab.dance.report import evaluate_group, summarise
from atlas_model_lab.dance.tracks import make_track

MODEL = Path(__file__).resolve().parent.parent / "models" / "dancer" / "ears" / "snapshots.npz"


def main() -> None:
    snapshots = np.load(MODEL)
    names = sorted(snapshots.files)
    trained = snapshots[names[-1]]
    untrained = snapshots[names[0]]
    song = [make_track("shuffle", 117.0, duration=14.0, name="a swung shuffle, never trained on")]

    print(f"{brain.parameter_count():,} numbers to learn, {len(names)} saved generations")
    for label, vector in (("generation 0", untrained), (f"{names[-1]}", trained)):
        result = summarise(evaluate_group(vector[None, :], song, deaf=False))
        print(
            f"{label:>14}: timing score {result['kick'] * 100:5.1f} / 100, "
            f"stomps within 70 ms of a kick {result['kick_hit_rate'] * 100:3.0f}%, "
            f"{result['stray_stomps_per_bar']:.1f} extra stomps per bar"
        )


if __name__ == "__main__":
    main()
