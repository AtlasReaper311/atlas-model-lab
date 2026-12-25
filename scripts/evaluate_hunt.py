#!/usr/bin/env python3
"""Evaluate saved hunters-and-hiders snapshots on unseen games and write a results file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atlas_model_lab.hunt.report import evaluate, load_snapshots


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="a seed directory containing snapshots.npz")
    parser.add_argument("--games", type=int, default=300)
    args = parser.parse_args()
    gens, hunters, hiders = load_snapshots(args.run / "snapshots.npz")
    result = evaluate(gens, hunters, hiders, args.games)
    (args.run / "evaluation.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {args.run / 'evaluation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
