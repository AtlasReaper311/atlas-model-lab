#!/usr/bin/env python3
"""Train hunters and hiders against each other and save snapshots and a log."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from atlas_model_lab.hunt.evolve import HuntConfig, evolve


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--generations", type=int, default=900)
    parser.add_argument("--hider-speed", type=float, default=0.0135)
    parser.add_argument("--out", type=Path, default=Path("models/hunt"))
    args = parser.parse_args()
    config = HuntConfig(generations=args.generations, seed=args.seed, hider_speed=args.hider_speed)
    if args.generations != 900:
        config.snapshot_at = tuple(sorted({0, args.generations // 4, args.generations // 2}))
        config.shaping_fades_at = max(1, int(args.generations * 0.4))
    started = time.time()

    def show(row: dict[str, float]) -> None:
        print(
            f"gen {int(row['generation']):5d}  hider score {row['hider_score']:.3f}  "
            f"caught {row['caught']:.3f}  vs runner {row['hunters_vs_runner_caught']:.3f}  "
            f"vs chaser {row['hiders_vs_chaser_score']:.3f}  [{time.time() - started:.0f}s]",
            flush=True,
        )

    run = evolve(config, show)
    run.save(args.out / f"seed-{args.seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
