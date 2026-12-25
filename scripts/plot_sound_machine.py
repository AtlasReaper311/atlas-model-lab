#!/usr/bin/env python3
"""Draw what the sound machine makes, next to the code-made drums it learned from.

    pip install matplotlib
    python scripts/plot_sound_machine.py

Writes PNG files to ``docs/sound-machine/``: a sheet of waveforms and spectrograms, the average
spectrum of each family, and a slide between two sounds. matplotlib is only needed here, not by
the library.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from atlas_model_lab.sounds import drums, representation  # noqa: E402
from atlas_model_lab.sounds.vae import DrumVAE  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "sound-machine"
RATE = drums.SAMPLE_RATE
BACKGROUND = "#07070b"
AMBER = "#f5a623"


def spectrogram(sound: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frames = representation._frames(sound)
    power = np.abs(np.fft.rfft(frames, axis=-1)) ** 2
    db = 10 * np.log10(power + 1e-12)
    return db.T - db.max(), np.fft.rfftfreq(representation.N_FFT, 1 / RATE)


def make(model: DrumVAE, family: int, codes: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    one_hot = np.zeros((codes.shape[0], 3))
    one_hot[:, family] = 1.0
    features = model.decode(codes, one_hot)
    return np.stack([representation.render(row, rng) for row in features])


def style(axis: plt.Axes) -> None:
    axis.set_facecolor("black")
    axis.tick_params(colors="#aaa", labelsize=7)
    for spine in axis.spines.values():
        spine.set_color("#333")


def draw_pair(fig: plt.Figure, cell: object, sound: np.ndarray, title: str) -> None:
    inner = cell.subgridspec(2, 1, height_ratios=[1, 2], hspace=0.05)  # type: ignore[attr-defined]
    wave = fig.add_subplot(inner[0])
    style(wave)
    t = np.arange(sound.size) / RATE
    wave.plot(t, sound, color=AMBER, linewidth=0.5)
    wave.set_xlim(0, 0.5)
    wave.set_ylim(-1, 1)
    wave.set_xticks([])
    wave.set_yticks([])
    wave.set_title(title, color="#ddd", fontsize=8)
    spec = fig.add_subplot(inner[1])
    style(spec)
    db, hertz = spectrogram(sound)
    keep = hertz > 30
    spec.imshow(
        np.clip(db[keep][::-1], -70, 0),
        aspect="auto",
        cmap="inferno",
        extent=(0, 0.5, 0, 1),
        vmin=-70,
        vmax=0,
    )
    spec.set_yticks([])
    spec.set_xlabel("seconds", color="#aaa", fontsize=7)


def sheet(model: DrumVAE) -> None:
    rng = np.random.default_rng(31)
    fig = plt.figure(figsize=(14, 11), facecolor=BACKGROUND)
    outer = fig.add_gridspec(6, 4, hspace=0.45, wspace=0.12)
    for number, name in enumerate(drums.CLASSES):
        made = make(model, number, rng.standard_normal((4, model.config.latent)), rng)
        real = [drums.VOICES[name](rng) for _ in range(4)]
        for column in range(4):
            draw_pair(fig, outer[2 * number, column], made[column], f"network {name} {column + 1}")
            draw_pair(fig, outer[2 * number + 1, column], real[column], f"code-made {name}")
    fig.savefig(OUT / "sheet.png", dpi=110, facecolor=BACKGROUND)
    plt.close(fig)


def averages(model: DrumVAE) -> None:
    rng = np.random.default_rng(32)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6), facecolor=BACKGROUND)
    for number, name in enumerate(drums.CLASSES):
        made = make(model, number, rng.standard_normal((200, model.config.latent)), rng)
        real = np.stack([drums.VOICES[name](rng) for _ in range(200)])
        axis = axes[number]
        style(axis)
        for sounds, colour, label in ((real, "#5aa9ff", "code-made"), (made, AMBER, "network")):
            power = np.mean(np.abs(np.fft.rfft(sounds, axis=1)) ** 2, axis=0)
            hertz = np.fft.rfftfreq(sounds.shape[1], 1 / RATE)
            smooth = np.convolve(power, np.ones(15) / 15, mode="same")
            axis.semilogx(hertz[1:], 10 * np.log10(smooth[1:] + 1e-12), color=colour, label=label)
        axis.set_xlim(30, 20000)
        axis.set_title(f"{name}: average spectrum", color="#ddd", fontsize=9)
        axis.set_xlabel("Hz", color="#aaa", fontsize=8)
        axis.set_ylabel("dB", color="#aaa", fontsize=8)
        axis.legend(facecolor="#111", labelcolor="#ddd", fontsize=7)
        axis.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(OUT / "average-spectra.png", dpi=110, facecolor=BACKGROUND)
    plt.close(fig)


def slide(model: DrumVAE) -> None:
    rng = np.random.default_rng(33)
    fig = plt.figure(figsize=(14, 6.2), facecolor=BACKGROUND)
    outer = fig.add_gridspec(3, 7, hspace=0.5, wspace=0.1)
    for number, name in enumerate(drums.CLASSES):
        a, b = rng.standard_normal(model.config.latent), rng.standard_normal(model.config.latent)
        noise = rng.standard_normal(drums.LENGTH)
        one_hot = np.zeros((1, 3))
        one_hot[0, number] = 1.0
        for column, t in enumerate(np.linspace(0, 1, 7)):
            code = ((1 - t) * a + t * b)[None, :]
            sound = representation.render_with_noise(model.decode(code, one_hot)[0], noise)
            draw_pair(fig, outer[number, column], sound, f"{name} {t:.2f}")
    fig.savefig(OUT / "slide.png", dpi=100, facecolor=BACKGROUND)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    model = DrumVAE.load(ROOT / "models" / "sound-machine.npz")
    sheet(model)
    averages(model)
    slide(model)
    print(f"wrote pictures to {OUT}")


if __name__ == "__main__":
    main()
