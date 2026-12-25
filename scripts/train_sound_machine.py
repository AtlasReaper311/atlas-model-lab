#!/usr/bin/env python3
"""Train the sound machine: a network that learns to invent kicks, snares and hats.

    python scripts/train_sound_machine.py                 # about 12 minutes on 4 CPU cores
    python scripts/train_sound_machine.py --quick         # a one-minute smoke run
    python scripts/train_sound_machine.py --sounds my-kit # also learn from your own WAV files

``--sounds DIR`` expects ``DIR/kick``, ``DIR/snare`` and ``DIR/hat`` folders of WAV files
(see ``atlas_model_lab.sounds.wavio.load_kit``). Your sounds are mixed in with the code-made
corpus, repeated so they carry weight, and nothing about them is committed anywhere.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from atlas_model_lab.sounds import controls, corpus, drums, representation, wavio
from atlas_model_lab.sounds.vae import Adam, DrumVAE, VAEConfig

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--per-class", type=int, default=8000)
    parser.add_argument("--steps", type=int, default=24_000)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--beta", type=float, default=0.8)
    parser.add_argument("--latent", type=int, default=12)
    parser.add_argument("--sounds", type=Path, default=None)
    parser.add_argument("--repeat-mine", type=int, default=40)
    parser.add_argument("--out", type=Path, default=ROOT / "models" / "sound-machine.npz")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.per_class, args.steps = 600, 1500

    started = time.time()
    features, labels = corpus.build_features(
        args.seed, args.per_class, cache=ROOT / ".cache" / "sound-machine"
    )
    print(f"corpus: {features.shape[0]} sounds ({time.time() - started:.0f} s)")
    if args.sounds is not None:
        mine, mine_labels = wavio.load_kit(args.sounds)
        mine_features = representation.analyse(mine)
        features = np.concatenate([features] + [mine_features] * args.repeat_mine)
        labels = np.concatenate([labels] + [mine_labels] * args.repeat_mine)
        print(f"added {mine.shape[0]} of your own sounds, repeated {args.repeat_mine} times")

    train_rows, val_rows = corpus.split_indices(features.shape[0], args.seed)
    config = VAEConfig(
        features=representation.N_FEATURES,
        latent=args.latent,
        beta=args.beta,
        tone_features=representation.N_TONE,
    )
    model = DrumVAE(config, seed=args.seed)
    model.feature_mean = features[train_rows].mean(axis=0)
    optimiser = Adam()
    rng = np.random.default_rng(args.seed + 1)
    history: list[dict[str, float]] = []
    warm = max(1, args.steps // 5)
    print(f"{model.parameter_count():,} learned numbers, {args.steps} steps")
    for step in range(args.steps):
        progress = step / args.steps
        optimiser.learning_rate = 1e-4 + 0.9e-3 * 0.5 * (1.0 + np.cos(np.pi * progress))
        model.config = dataclasses.replace(config, beta=args.beta * min(1.0, step / warm))
        pick = rng.choice(train_rows, args.batch)
        total, recon, kl = model.train_step(
            features[pick],
            labels[pick],
            rng.standard_normal((args.batch, args.latent)),
            optimiser,
            representation.loss_weights(features[pick]),
        )
        if step % 500 == 0 or step == args.steps - 1:
            history.append({"step": step, "loss": total, "recon": recon / args.batch, "kl": kl})
            print(f"step {step:6d}  recon/sound {recon / args.batch:.4f}  KL {kl:.2f}")
    model.config = config

    report = evaluate_reconstruction(model, features[val_rows], labels[val_rows])
    report["steps"] = args.steps
    report["batch"] = args.batch
    report["seed"] = args.seed
    report["sounds_per_class"] = args.per_class
    report["beta"] = args.beta
    report["seconds"] = round(time.time() - started)
    report["learned_numbers"] = model.parameter_count()
    report["history"] = history

    print("measuring the sliders ...")
    knobs = controls.fit_controls(model, np.random.default_rng(args.seed + 2))
    model.save(args.out, **controls.pack(knobs))
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "sound-machine-training.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2))
    print(f"saved {args.out}")


def evaluate_reconstruction(
    model: DrumVAE, features: np.ndarray, labels: np.ndarray
) -> dict[str, object]:
    """How closely the network rebuilds sounds it never trained on (using the mean code)."""

    mean, _ = model.encode(features, labels)
    one_hot = np.zeros((labels.size, 3))
    one_hot[np.arange(labels.size), labels] = 1.0
    rebuilt = model.decode(mean, one_hot)
    result: dict[str, object] = {}
    for number, name in enumerate(drums.CLASSES):
        rows = labels == number
        pitch_true, level_true, _, ring_true = representation.unscale_tone(
            features[rows, : representation.N_TONE]
        )
        pitch_pred, level_pred, _, ring_pred = representation.unscale_tone(
            rebuilt[rows, : representation.N_TONE]
        )
        tonal = level_true > -40.0
        pitch_cents = 1200.0 * np.abs(pitch_true - pitch_pred) / np.log(2.0)
        db_true = representation.unscale_map(features[rows, representation.N_TONE :])
        db_pred = representation.unscale_map(rebuilt[rows, representation.N_TONE :])
        loud = db_true > -55.0
        result[name] = {
            "tone_pitch_median_error_cents": round(float(np.median(pitch_cents[tonal])), 1)
            if tonal.any()
            else None,
            "tone_loudness_mean_abs_error_db": round(
                float(np.mean(np.abs(level_true - level_pred)[level_true > -60.0])), 2
            )
            if (level_true > -60.0).any()
            else None,
            "ring_mean_abs_error": round(float(np.mean(np.abs(ring_true - ring_pred))), 3),
            "air_mean_abs_error_db": round(float(np.mean(np.abs(db_true - db_pred)[loud])), 3),
            "validation_sounds": int(rows.sum()),
        }
    return result


if __name__ == "__main__":
    main()
