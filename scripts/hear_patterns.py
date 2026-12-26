#!/usr/bin/env python3
"""Score the network on a folder of drum patterns (``NN.wav`` with ``NN.json`` truth).

Make the folder with ``scripts/hearing/motion-patterns.mjs``. Hits are pooled over all files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atlas_model_lab.hearing import DRUMS, HearingNet, listen
from atlas_model_lab.hearing.data import load_audio
from atlas_model_lab.hearing.evaluate import score_hits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/hearing-mlp.npz"))
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--tolerance", type=float, default=0.04)
    args = parser.parse_args()

    net = HearingNet.load(args.model)
    totals = {d: [0, 0, 0] for d in DRUMS}  # true, heard, right
    for wav in sorted(args.folder.glob("*.wav")):
        truth_file = wav.with_suffix(".json")
        truth = [
            (float(h["t"]), str(h["drum"])) for h in json.loads(truth_file.read_text())["hits"]
        ]
        scores = score_hits(listen(net, load_audio(wav)), truth, tolerance=args.tolerance)
        line = ", ".join(f"{s.drum} {s.matched}/{s.true_hits}" for s in scores)
        print(f"{wav.name}: {line}")
        for s in scores:
            totals[s.drum][0] += s.true_hits
            totals[s.drum][1] += s.heard
            totals[s.drum][2] += s.matched
    print(
        f"\n{'drum':6} {'true':>5} {'heard':>6} {'right':>6} "
        f"{'precision':>10} {'recall':>7} {'F1':>6}"
    )
    report: dict[str, object] = {}
    for drum, (true, heard, right) in totals.items():
        precision = right / heard if heard else 0.0
        recall = right / true if true else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        print(f"{drum:6} {true:5d} {heard:6d} {right:6d} {precision:10.1%} {recall:7.1%} {f1:6.1%}")
        report[drum] = {
            "true": true,
            "heard": heard,
            "right": right,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
