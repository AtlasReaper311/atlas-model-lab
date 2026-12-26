#!/usr/bin/env python3
"""Listen to a recording, write its drum hits as a timed list, and score it if the truth is known.

Usage:
    python scripts/hear_track.py track.wav --out hits.json
    python scripts/hear_track.py track.wav --truth data/hearing/standin-truth.json

The WAV can be any sample rate or channel count. For other formats, convert first, for
example ``ffmpeg -i film.mp4 -vn -ac 1 track.wav``. The output is the small JSON list in
``docs/HEARING.md`` that other projects can read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atlas_model_lab.hearing import SAMPLE_RATE, HearingNet, hits_to_json, listen
from atlas_model_lab.hearing.data import load_audio
from atlas_model_lab.hearing.evaluate import confusions, load_truth, score_hits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/hearing-mlp.npz"))
    parser.add_argument("--out", type=Path, default=None, help="write the timed hit list here")
    parser.add_argument("--truth", type=Path, default=None, help="true hit times, to score against")
    parser.add_argument("--report", type=Path, default=None, help="write the scores here")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--tolerance", type=float, default=0.04, help="seconds allowed either way")
    args = parser.parse_args()

    net = HearingNet.load(args.model)
    samples = load_audio(args.wav)
    hits = listen(net, samples, threshold=args.threshold)
    duration = samples.size / SAMPLE_RATE
    print(f"heard {len(hits)} hits in {duration:.1f} s")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(hits_to_json(hits, duration=duration, source=args.wav.name), indent=1) + "\n"
        )
        print(f"wrote {args.out}")

    if args.truth:
        truth = load_truth(args.truth)
        scores = score_hits(hits, truth, tolerance=args.tolerance)
        print(f"\nscored against {len(truth)} true hits, within {args.tolerance * 1000:.0f} ms")
        print(
            f"{'drum':6} {'true':>5} {'heard':>6} {'right':>6} "
            f"{'precision':>10} {'recall':>7} {'F1':>6}"
        )
        for s in scores:
            print(
                f"{s.drum:6} {s.true_hits:5d} {s.heard:6d} {s.matched:6d} "
                f"{s.precision:10.1%} {s.recall:7.1%} {s.f1:6.1%}"
            )
        table = confusions(hits, truth, tolerance=args.tolerance)
        print("\nwhat was heard at each true hit:")
        for drum, row in table.items():
            print(f"  {drum:6} " + ", ".join(f"{k}: {v}" for k, v in sorted(row.items())))
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(
                json.dumps(
                    {
                        "tolerance_ms": args.tolerance * 1000,
                        "threshold": args.threshold,
                        "drums": [
                            {
                                "drum": s.drum,
                                "true": s.true_hits,
                                "heard": s.heard,
                                "right": s.matched,
                                "precision": round(s.precision, 4),
                                "recall": round(s.recall, 4),
                                "f1": round(s.f1, 4),
                                "median_error_ms": round(s.median_error_ms, 2),
                            }
                            for s in scores
                        ],
                        "what_was_heard": table,
                    },
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    main()
