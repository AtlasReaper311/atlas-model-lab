"""Hear three drums with the saved hearing network.

Makes a kick, a snare and a hat from a seed the network never trained on, draws each as the
picture the network sees (low notes at the bottom, time going across), and prints what it
thinks it heard. Needs no downloads: every sound is made by code.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from atlas_model_lab.hearing import DRUMS, HearingNet, log_mel, patch_at, pick_onsets, synth

ROOT = Path(__file__).resolve().parent.parent
SHADES = " .:-=+*#%@"


def ascii_picture(patch: np.ndarray) -> str:
    """32 rows of pitch (high at the top) by 28 moments of time, as text."""

    rows = patch.reshape(32, 28)[::-1]
    return "\n".join("".join(SHADES[min(int(v * 9.99), 9)] for v in row) for row in rows[::2])


def main() -> None:
    net = HearingNet.load(ROOT / "models" / "hearing-mlp.npz")
    rng = np.random.default_rng(31415)
    print("ATLAS MODEL LAB // 06 HEARING")
    print(f"network: {' -> '.join(str(size) for size in net.layer_sizes)}\n")
    for name in DRUMS:
        sound = synth.scene(rng, hits=(name,))
        grid = log_mel(sound)
        onset = min(pick_onsets(grid), key=lambda frame: abs(frame - 24))
        patch = patch_at(grid, onset)
        probabilities = net.probabilities(patch[None, :])[0]
        print(f"a {name}, as the network sees it:")
        print(ascii_picture(patch))
        answers = "  ".join(f"{d} {p:.0%}" for d, p in zip(DRUMS, probabilities, strict=True))
        print(f"it says: {answers}\n")


if __name__ == "__main__":
    main()
