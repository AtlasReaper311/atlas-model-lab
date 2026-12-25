"""Evolution strategies: improve a brain by trying many small mutations and keeping what works.

Each generation draws random nudges to the weights, mirrored in pairs so that luck cancels.
Every mutated brain dances to the same freshly drawn tracks and gets a fitness. The weights
then move toward the nudges that scored well, weighted by rank so that one lucky run cannot
dominate. This is the algorithm of Salimans et al. (2017), written out in NumPy. Nothing
here tells the creature what a dance looks like.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from atlas_model_lab.dance import brain
from atlas_model_lab.dance.score import Score, score_record
from atlas_model_lab.dance.sim import rollout
from atlas_model_lab.dance.tracks import Track, corrupt, make_track, training_track

FloatArray = npt.NDArray[np.float64]


@dataclass
class EvolutionConfig:
    generations: int = 250
    pairs: int = 56  # mutated brains per generation is twice this
    tracks_per_generation: int = 4
    sigma: float = 0.08
    learning_rate: float = 0.04
    weight_decay: float = 0.005
    seed: int = 2026
    noisy_ears: float = 0.65  # share of training tracks heard through an imperfect listener
    deaf: bool = False
    snapshot_at: tuple[int, ...] = (
        0,
        1,
        2,
        3,
        5,
        8,
        12,
        18,
        26,
        36,
        48,
        62,
        80,
        100,
        125,
        150,
        200,
        250,
    )


@dataclass
class Evolution:
    config: EvolutionConfig
    theta: FloatArray
    snapshots: dict[int, FloatArray] = field(default_factory=dict)
    log: list[dict[str, float]] = field(default_factory=list)


def rank_shape(values: FloatArray) -> FloatArray:
    """Replace scores by evenly spaced ranks in [-0.5, 0.5]."""

    order = np.argsort(np.argsort(values))
    return order / (len(values) - 1) - 0.5


def validation_tracks() -> tuple[list[Track], list[Track]]:
    """Fixed tracks for progress checks: in the style of training, and never seen."""

    seen = [
        make_track("four-floor", 120.0, 14.0),
        make_track("half-time", 100.0, 14.0),
        make_track("breakbeat", 128.0, 14.0),
    ]
    unseen = [
        make_track("shuffle", 117.0, 14.0),
        make_track("four-floor", 104.0, 14.0),
        make_track("breakbeat", 133.0, 14.0),
    ]
    return seen, unseen


def evaluate(theta: FloatArray, tracks: list[Track], deaf: bool) -> list[Score]:
    record = rollout(theta[None, :], tracks, deaf=deaf)
    return score_record(record, tracks, 1)


def evolve(
    config: EvolutionConfig,
    progress: Callable[[dict[str, float]], None] | None = None,
) -> Evolution:
    rng = np.random.default_rng(config.seed)
    theta = brain.init_vector(rng)
    result = Evolution(config, theta.copy())
    seen, unseen = validation_tracks()
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    for generation in range(config.generations + 1):
        if generation in config.snapshot_at or generation == config.generations:
            result.snapshots[generation] = theta.copy()
        if generation % 3 == 0 or generation == config.generations:
            a = evaluate(theta, seen, config.deaf)
            b = evaluate(theta, unseen, config.deaf)
            row = {
                "generation": float(generation),
                "seen_fitness": float(np.mean([s.fitness for s in a])),
                "seen_kick_hit_rate": float(np.mean([s.kick_hit_rate for s in a])),
                "unseen_fitness": float(np.mean([s.fitness for s in b])),
                "unseen_kick_hit_rate": float(np.mean([s.kick_hit_rate for s in b])),
                "unseen_kick_error_ms": float(np.mean([s.kick_error_ms for s in b])),
                "alive": float(np.mean([s.alive for s in a + b])),
            }
            result.log.append(row)
            if progress:
                progress(row)
        if generation == config.generations:
            break
        tracks = [training_track(rng) for _ in range(config.tracks_per_generation)]
        noise = rng.normal(size=(config.pairs, theta.size))
        noise = np.concatenate((noise, -noise))
        candidates = theta[None, :] + config.sigma * noise
        heard = [
            corrupt(t, rng, float(rng.uniform(0.5, 1.5))) if rng.random() < config.noisy_ears else t
            for t in tracks
        ]
        record = rollout(candidates, tracks, ear_tracks=heard, deaf=config.deaf)
        scores = score_record(record, tracks, candidates.shape[0])
        fitness = (
            np.array([s.fitness for s in scores]).reshape(candidates.shape[0], -1).mean(axis=1)
        )
        shaped = rank_shape(fitness)
        gradient = (shaped[:, None] * noise).sum(axis=0) / (candidates.shape[0] * config.sigma)
        gradient -= config.weight_decay * theta
        m = 0.9 * m + 0.1 * gradient
        v = 0.999 * v + 0.001 * gradient**2
        step = (
            config.learning_rate
            * (m / (1 - 0.9 ** (generation + 1)))
            / (np.sqrt(v / (1 - 0.999 ** (generation + 1))) + 1e-8)
        )
        theta = theta + step
    result.theta = theta
    return result


def save(result: Evolution, directory: Path) -> None:
    """Write weights and the progress log. Weights are plain .npz, the log is JSON."""

    directory.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {f"gen_{g:04d}": w for g, w in sorted(result.snapshots.items())}
    np.savez(directory / "snapshots.npz", **arrays)
    (directory / "log.json").write_text(
        json.dumps({"config": result.config.__dict__, "log": result.log}, indent=1),
        encoding="utf-8",
    )
