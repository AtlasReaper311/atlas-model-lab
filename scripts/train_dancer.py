#!/usr/bin/env python3
"""Train the dancing creature by evolution and write snapshots to a folder."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from atlas_model_lab.dance.evolve import EvolutionConfig, evolve, save


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generations", type=int, default=250)
    parser.add_argument("--pairs", type=int, default=56)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--deaf", action="store_true", help="train a creature with its ears off")
    args = parser.parse_args()

    config = EvolutionConfig(
        generations=args.generations, pairs=args.pairs, seed=args.seed, deaf=args.deaf
    )
    started = time.time()

    def show(row: dict[str, float]) -> None:
        print(
            f"gen {int(row['generation']):4d}  {time.time() - started:6.0f}s  "
            f"seen fit {row['seen_fitness']:.3f} hit {row['seen_kick_hit_rate']:.2f}  "
            f"unseen fit {row['unseen_fitness']:.3f} hit {row['unseen_kick_hit_rate']:.2f} "
            f"err {row['unseen_kick_error_ms']:.0f} ms  alive {row['alive']:.2f}",
            flush=True,
        )

    result = evolve(config, progress=show)
    save(result, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
