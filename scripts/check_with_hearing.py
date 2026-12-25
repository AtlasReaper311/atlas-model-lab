#!/usr/bin/env python3
"""Ask a different network what the sound machine's sounds are.

The hearing network (draft PR 21, branch ``feat/model-lab-hearing``) listens to audio and says
which of kick, snare and hat it hears. It was trained on its own code-made drums, never on
anything from the sound machine, so it makes a fair second opinion. This script is optional
because that branch may not be merged where you run it:

    python scripts/check_with_hearing.py --hearing path/to/hearing-branch

The folder must hold the branch's ``src/`` and ``models/``.

It writes ``reports/sound-machine-hearing-check.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from atlas_model_lab.sounds import drums, representation
from atlas_model_lab.sounds.vae import DrumVAE

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hearing", type=Path, required=True)
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    import atlas_model_lab

    # let the package find the hearing code that sits in the other checkout
    atlas_model_lab.__path__.append(str(args.hearing / "src" / "atlas_model_lab"))
    from atlas_model_lab.hearing import SAMPLE_RATE, HearingNet, listen, resample

    net = HearingNet.load(args.hearing / "models" / "hearing-mlp.npz")
    model = DrumVAE.load(ROOT / "models" / "sound-machine.npz")
    rng = np.random.default_rng(4242)
    report: dict[str, object] = {"hearing_network": "feat/model-lab-hearing", "sounds": args.count}

    def hear(sound: np.ndarray) -> dict[str, int]:
        quiet = np.zeros(int(0.14 * drums.SAMPLE_RATE))
        padded = np.concatenate([quiet, sound, np.zeros(int(0.1 * drums.SAMPLE_RATE))])
        heard = listen(net, resample(padded, drums.SAMPLE_RATE, SAMPLE_RATE))
        counts = {name: 0 for name in drums.CLASSES}
        for hit in heard:
            if hit.time < 0.4:  # the first onset only, not later ripples in the tail
                counts[hit.drum] += 1
        return counts

    for source in ("network", "code-made"):
        table: dict[str, object] = {}
        for number, name in enumerate(drums.CLASSES):
            if source == "network":
                codes = rng.standard_normal((args.count, model.config.latent))
                one_hot = np.zeros((args.count, 3))
                one_hot[:, number] = 1.0
                features = model.decode(codes, one_hot)
                sounds = [representation.render(row, rng) for row in features]
            else:
                sounds = [drums.VOICES[name](rng) for _ in range(args.count)]
            right = [hear(sound)[name] > 0 for sound in sounds]
            only = [
                (lambda c: c[name] > 0 and sum(c.values()) == c[name])(hear(sound))
                for sound in sounds[: args.count // 4]
            ]
            table[name] = {
                "called_what_it_is": round(float(np.mean(right)), 3),
                "called_only_that": round(float(np.mean(only)), 3),
            }
            print(source, name, table[name])
        report[source] = table
    out = ROOT / "reports" / "sound-machine-hearing-check.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
