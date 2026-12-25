#!/usr/bin/env python3
"""Build the single-file hearing page and the data its test needs.

    python web/hearing/build.py --check

Writes ``web/hearing/dist/index.html`` (weights, engine and demo sounds embedded) and,
with ``--check``, ``web/hearing/test/check.json``: patches and probabilities from the
Python network for the JavaScript test to match.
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

from atlas_model_lab.hearing import (  # noqa: E402
    PATCH_SIZE,
    SAMPLE_RATE,
    HearingNet,
    log_mel,
    patch_at,
    pick_onsets,
    synth,  # noqa: E402
)
from atlas_model_lab.hearing.data import resample as load_resample  # noqa: E402
from atlas_model_lab.hearing.features import change_grid  # noqa: E402


def pcm16(samples: np.ndarray) -> str:
    data = np.clip(samples, -1.0, 1.0)
    return base64.b64encode((data * 32767).astype("<i2").tobytes()).decode("ascii")


def one_hit(name: str, seed: int) -> np.ndarray:
    return synth.scene(np.random.default_rng(seed), hits=(name,) if name else ())


def demo_beat(seed: int = 424242) -> np.ndarray:
    """Four seconds of kick, snare and hat at 120 BPM, from a seed no training run used."""

    rng = np.random.default_rng(seed)
    out = np.zeros(4 * SAMPLE_RATE)

    def put(name: str, time: float, gain: float) -> None:
        sound = synth.reverb(rng, synth.VOICES[name](rng), 0.15) * gain
        start = int(time * SAMPLE_RATE)
        end = min(out.size, start + sound.size)
        out[start:end] += sound[: end - start]

    for beat in range(8):
        time = 0.1 + beat * 0.5
        put("kick", time, 0.9)
        put("hat", time + 0.25, 0.45)
        if beat % 2 == 1:
            put("snare", time, 0.7)
        if beat in (3, 7):
            put("hat", time + 0.125, 0.3)
    return out / np.abs(out).max() * 0.9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "hearing-mlp.npz")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "hearing-evaluation.json")
    parser.add_argument("--clip", type=Path, default=None, help="optional WAV excerpt to include")
    parser.add_argument("--out", type=Path, default=HERE / "dist" / "index.html")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    net = HearingNet.load(args.model)
    block = np.concatenate(
        [
            part.astype("<f4").reshape(-1)
            for layer in net.dense
            for part in (layer.weights, layer.bias)
        ]
    )
    sounds = {
        "kick": pcm16(one_hit("kick", 91001)),
        "snare": pcm16(one_hit("snare", 91002)),
        "hat": pcm16(one_hit("hat", 91003)),
        "mix": pcm16(synth.scene(np.random.default_rng(91004), hits=("kick", "hat"))),
        "beat": pcm16(demo_beat()),
    }
    labels = [
        ("kick", "A kick"),
        ("snare", "A snare"),
        ("hat", "A hat"),
        ("mix", "Kick + hat together"),
        ("beat", "A 4 s beat"),
    ]
    if args.clip:
        from atlas_model_lab.hearing import load_audio

        sounds["clip"] = pcm16(load_audio(args.clip))
        labels.append(("clip", "Excerpt of the film track"))

    evaluation = json.loads(args.report.read_text()) if args.report.exists() else {}
    facts = {
        "line": evaluation.get(
            "headline", "NumPy only. Made by code. Tested on sounds it never heard."
        ),
        "honest": evaluation.get("honest", ""),
        "sounds": [{"id": key, "label": label} for key, label in labels],
    }
    template = (HERE / "index.template.html").read_text()
    page = (
        template.replace("/*ENGINE_JS*/", (HERE / "engine.js").read_text())
        .replace("/*WEIGHTS_B64*/", base64.b64encode(block.tobytes()).decode("ascii"))
        .replace("/*SOUNDS_JSON*/", json.dumps(sounds))
        .replace("/*FACTS_JSON*/", json.dumps(facts))
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page)
    print(f"wrote {args.out} ({len(page) / 1024:.0f} KB)")

    if args.check:
        rng = np.random.default_rng(77)
        cases = []
        for index in range(12):
            names = tuple(
                str(n) for n in rng.choice(synth.DRUMS, size=int(rng.integers(0, 3)), replace=False)
            )
            samples = synth.scene(rng, hits=names)
            quantised = (np.clip(samples, -1, 1) * 32767).astype("<i2")
            heard = quantised.astype(np.float64) / 32768.0
            grid = log_mel(heard)
            onsets = pick_onsets(grid)
            rises = change_grid(grid)
            patches = (
                np.array([patch_at(grid, f, rises) for f in onsets])
                if onsets
                else np.zeros((0, PATCH_SIZE))
            )
            cases.append(
                {
                    "name": f"case-{index}",
                    "pcm16": base64.b64encode(quantised.tobytes()).decode("ascii"),
                    "onsets": [int(f) for f in onsets],
                    "grid_sample": [grid[t].round(6).tolist() for t in (10, 40, 90)],
                    "patches": [p.round(6).tolist() for p in patches[:2]],
                    "probabilities": net.probabilities(patches).round(6).tolist() if onsets else [],
                }
            )
        tone = np.arange(48000) / 48000.0
        signal = 0.4 * np.sin(2 * np.pi * 3000.0 * tone) + 0.1 * rng.standard_normal(48000)
        signal16 = (np.clip(signal, -1, 1) * 32767).astype("<i2")
        reference = load_resample(signal16.astype(np.float64) / 32768.0, 48000)
        resample_case = {
            "pcm16": base64.b64encode(signal16.tobytes()).decode("ascii"),
            "rate": 48000,
            "length": int(reference.size),
            "head": reference[:300].round(7).tolist(),
            "middle": reference[10000:10300].round(7).tolist(),
        }
        (HERE / "test" / "check.json").write_text(
            json.dumps(
                {
                    "weights": base64.b64encode(block.tobytes()).decode("ascii"),
                    "cases": cases,
                    "resample": resample_case,
                }
            )
        )
        print("wrote web/hearing/test/check.json")


if __name__ == "__main__":
    main()
