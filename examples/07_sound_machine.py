"""Invent a few drum hits with the trained sound machine and save them as WAV files.

    python examples/07_sound_machine.py [output-folder]

Needs ``models/sound-machine.npz`` (train it with ``scripts/train_sound_machine.py``). Each
hit is a ten number code decoded by the network; the same seed always gives the same hit.
The last part of the example slides between two kicks to show that the space in between is
made of sounds too.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from atlas_model_lab.sounds import drums, representation, wavio
from atlas_model_lab.sounds.vae import DrumVAE

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "sound-machine-out"
    out.mkdir(parents=True, exist_ok=True)
    model = DrumVAE.load(ROOT / "models" / "sound-machine.npz")
    rng = np.random.default_rng(2026)

    def hit(family: int, code: np.ndarray, noise: np.ndarray) -> np.ndarray:
        one_hot = np.zeros((1, 3))
        one_hot[0, family] = 1.0
        return representation.render_with_noise(model.decode(code[None, :], one_hot)[0], noise)

    for number, name in enumerate(drums.CLASSES):
        for index in range(4):
            code = rng.standard_normal(model.config.latent) * 0.85
            sound = hit(number, code, rng.standard_normal(drums.LENGTH))
            path = out / f"{name}-{index + 1:02d}.wav"
            path.write_bytes(wavio.encode_wav(sound, bits=24))
            print(f"wrote {path.name}  ({len(sound) / drums.SAMPLE_RATE:.2f} s)")

    start, end = rng.standard_normal(model.config.latent), rng.standard_normal(model.config.latent)
    noise = rng.standard_normal(drums.LENGTH)
    for step, t in enumerate(np.linspace(0.0, 1.0, 5)):
        sound = hit(0, (1.0 - t) * start + t * end, noise)
        (out / f"kick-slide-{step}.wav").write_bytes(wavio.encode_wav(sound, bits=24))
    print("wrote kick-slide-0.wav to kick-slide-4.wav, a slide between two kicks")


if __name__ == "__main__":
    main()
