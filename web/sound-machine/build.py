#!/usr/bin/env python3
"""Build the single-file sound machine page, and the data its JavaScript test needs.

    python web/sound-machine/build.py            # writes web/sound-machine/dist/index.html
    python web/sound-machine/build.py --check    # also writes test/check.json for the JS test

The page carries the trained decoder (about 2 MB as base64), the slider settings measured by
``atlas_model_lab.sounds.controls`` and the engine, so it needs no network.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from atlas_model_lab.sounds import drums, representation  # noqa: E402
from atlas_model_lab.sounds.vae import DrumVAE  # noqa: E402

FAMILIES = drums.CLASSES


def weight_block(model: DrumVAE) -> bytes:
    decoder = model.layers()[len(model.encoder) :]
    parts = [model.feature_mean.astype("<f4").ravel()]
    for layer in decoder:
        parts.append(layer.weights.astype("<f4").ravel())
        parts.append(layer.bias.astype("<f4").ravel())
    return np.concatenate(parts).tobytes()


def decoder_sizes(model: DrumVAE) -> list[int]:
    config = model.config
    return [config.latent + config.classes, *config.decoder_hidden, config.features]


def knobs_json(archive: dict[str, np.ndarray]) -> dict[str, object]:
    from atlas_model_lab.sounds.controls import CONTROL_SETS, LOG_DESCRIPTORS

    out: dict[str, object] = {}
    for family in FAMILIES:
        chosen = CONTROL_SETS[family]
        out[family] = {
            "labels": [label for _, label, _ in chosen],
            "units": [unit for _, _, unit in chosen],
            "log": [index in LOG_DESCRIPTORS for index, _, _ in chosen],
            "centre": archive[f"{family}_centre"].round(5).tolist(),
            "reading": archive[f"{family}_reading"].round(5).tolist(),
            "steer": archive[f"{family}_steer"].round(5).tolist(),
            "mean": archive[f"{family}_mean"].round(5).tolist(),
            "spread": archive[f"{family}_spread"].round(5).tolist(),
            "wild": archive[f"{family}_wild"].round(5).tolist(),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "sound-machine.npz")
    args = parser.parse_args()

    model = DrumVAE.load(args.model)
    with np.load(args.model) as handle:
        archive = {key: np.asarray(handle[key]) for key in handle.files}
    report_path = ROOT / "reports" / "sound-machine-training.json"
    report = json.loads(report_path.read_text("utf-8")) if report_path.exists() else {}
    block = weight_block(model)
    meta = {
        "sizes": decoder_sizes(model),
        "latent": model.config.latent,
        "parameters_decoder": len(block) // 4 - model.config.features,
        "parameters_total": model.parameter_count(),
        "sounds": int(report.get("sounds_per_class", 0)) * len(FAMILIES),
        "steps": report.get("steps", 0),
        "knobs": knobs_json(archive),
    }
    template = (HERE / "index.template.html").read_text("utf-8")
    page = (
        template.replace("/*__ENGINE__*/", (HERE / "engine.js").read_text("utf-8"))
        .replace("__META__", json.dumps(meta).replace("<", "\\u003c"))
        .replace("__WEIGHTS__", base64.b64encode(block).decode("ascii"))
    )
    dist = HERE / "dist"
    dist.mkdir(exist_ok=True)
    (dist / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {dist / 'index.html'} ({len(page) / 1024:.0f} KB)")

    if args.check:
        rng = np.random.default_rng(99)
        cases = []
        for number in range(len(FAMILIES)):
            for _ in range(2):
                code = rng.standard_normal(model.config.latent) * 0.9
                one_hot = np.zeros((1, 3))
                one_hot[0, number] = 1.0
                features = model.decode(code[None, :], one_hot)[0]
                noise = rng.standard_normal(drums.LENGTH)
                stretch = float(rng.uniform(0.8, 1.45))
                audio = representation.render_with_noise(features, noise, stretch)
                cases.append(
                    {
                        "family": number,
                        "code": code.round(8).tolist(),
                        "features": features.round(6).tolist(),
                        "noise": noise.round(6).tolist(),
                        "stretch": stretch,
                        "audio": audio.round(6).tolist(),
                    }
                )
        (HERE / "test").mkdir(exist_ok=True)
        (HERE / "test" / "weights.f32").write_bytes(block)
        (HERE / "test" / "check.json").write_text(
            json.dumps({"sizes": decoder_sizes(model), "cases": cases}), encoding="utf-8"
        )
        print(f"wrote check data for {len(cases)} sounds")


if __name__ == "__main__":
    main()
