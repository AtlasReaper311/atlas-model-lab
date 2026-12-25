"""Co-evolution: hunters and hiders improve by playing each other.

Both teams use evolution strategies (Salimans et al., 2017), written out in NumPy. Each generation
draws mirrored random nudges to the hunters' weights and to the hiders' weights. Every nudged brain
plays several games: two against nudged brains of the other team from this generation, and one
against a frozen copy of the other team from earlier in training. The earlier copies keep either
side from winning by learning a trick that only works on the opponent of the moment. Each team then
moves its weights toward the nudges that scored well.

Games are zero-sum, hiders score the share of the clock they last and hunters the rest. Early on a
small bonus rewards hunters for getting near and hiders for keeping away, because a brain that has
never caught anything gives evolution nothing to follow. That bonus is faded to zero by a fixed
generation, and everything after it is pure win and loss.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from atlas_model_lab.hunt import arena as A
from atlas_model_lab.hunt import brain
from atlas_model_lab.hunt.policies import ChaserPolicy, NeuralPolicy, RunnerPolicy
from atlas_model_lab.hunt.sim import Outcome, play

FloatArray = npt.NDArray[np.float64]


@dataclass
class HuntConfig:
    generations: int = 900
    hider_speed: float = 0.0135  # world units per step; hunters use arena.HUNTER_SPEED
    pairs: int = 48  # nudged brains per team per generation is twice this
    sigma: float = 0.10
    learning_rate: float = 0.03
    weight_decay: float = 0.002
    shaping: float = 0.30
    shaping_fades_at: int = 500  # generation by which the closeness bonus reaches zero
    archive_every: int = 20
    layout_pool: int = 6000
    shared_layouts: int = 12  # arenas drawn per generation, shared by every game in it
    seed: int = 2026
    snapshot_at: tuple[int, ...] = (0, 5, 15, 40, 80, 150, 250, 400, 550, 700, 900)


@dataclass
class HuntRun:
    config: HuntConfig
    hunters: FloatArray
    hiders: FloatArray
    snapshots: dict[int, tuple[FloatArray, FloatArray]] = field(default_factory=dict)
    log: list[dict[str, float]] = field(default_factory=list)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, FloatArray] = {}
        for g, (hunter, hider) in self.snapshots.items():
            arrays[f"hunters_{g:05d}"] = hunter
            arrays[f"hiders_{g:05d}"] = hider
        np.savez_compressed(directory / "snapshots.npz", **arrays)  # type: ignore[arg-type]
        (directory / "log.json").write_text(
            json.dumps({"config": asdict(self.config), "log": self.log}, indent=1) + "\n"
        )


def rank_shape(values: FloatArray) -> FloatArray:
    """Replace scores by evenly spaced ranks in [-0.5, 0.5]."""

    order = np.argsort(np.argsort(values))
    return np.asarray(order / (len(values) - 1) - 0.5)


def to_float32(vector: FloatArray) -> FloatArray:
    """The page stores weights as float32, so snapshots are rounded the same way up front."""

    return vector.astype(np.float32).astype(np.float64)


class Adam:
    def __init__(self, size: int, lr: float) -> None:
        self.m = np.zeros(size)
        self.v = np.zeros(size)
        self.t = 0
        self.lr = lr

    def ascend(self, theta: FloatArray, gradient: FloatArray) -> FloatArray:
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * gradient
        self.v = 0.999 * self.v + 0.001 * gradient**2
        m_hat = self.m / (1 - 0.9**self.t)
        v_hat = self.v / (1 - 0.999**self.t)
        return np.asarray(theta + self.lr * m_hat / (np.sqrt(v_hat) + 1e-8))


def fitness(outcome: Outcome, shaping: float) -> tuple[FloatArray, FloatArray]:
    """Per-game ``(hunter, hider)`` fitness. Zero-sum apart from the fading bonus."""

    hider = outcome.hider_score
    hunter = 1.0 - hider
    return hunter + shaping * outcome.closeness, hider + shaping * (1.0 - outcome.closeness)


def _take(layouts: A.Layout, index: np.ndarray) -> A.Layout:
    return A.Layout(layouts.walls[index], layouts.xy[index], layouts.heading[index])


def checkup(hunter: FloatArray, hider: FloatArray, layouts: A.Layout) -> dict[str, float]:
    """Pure win and loss on fixed unseen games: the numbers that matter."""

    n = layouts.size

    def tile(vector: FloatArray) -> FloatArray:
        return np.tile(vector, (n, 1))

    versus = play(layouts, NeuralPolicy(tile(hunter)), NeuralPolicy(tile(hider)))
    hunters_vs_runner = play(layouts, NeuralPolicy(tile(hunter)), RunnerPolicy())
    hiders_vs_chaser = play(layouts, ChaserPolicy(), NeuralPolicy(tile(hider)))
    return {
        "hider_score": float(versus.hider_score.mean()),
        "caught": float(versus.caught_fraction.mean()),
        "hunters_vs_runner_caught": float(hunters_vs_runner.caught_fraction.mean()),
        "hiders_vs_chaser_score": float(hiders_vs_chaser.hider_score.mean()),
    }


def evolve(
    config: HuntConfig, progress: Callable[[dict[str, float]], None] | None = None
) -> HuntRun:
    A.HIDER_SPEED = config.hider_speed
    rng = np.random.default_rng(config.seed)
    hunters = brain.init_vector(rng)
    hiders = brain.init_vector(rng)
    run = HuntRun(config, hunters.copy(), hiders.copy())
    pool = A.make_layouts(rng, config.layout_pool)
    watch = A.make_layouts(np.random.default_rng(config.seed + 1), 64)
    adam_hunters = Adam(hunters.size, config.learning_rate)
    adam_hiders = Adam(hiders.size, config.learning_rate)
    archive_hunters = [to_float32(hunters)]
    archive_hiders = [to_float32(hiders)]
    n = 2 * config.pairs
    for generation in range(config.generations + 1):
        if generation in config.snapshot_at or generation == config.generations:
            run.snapshots[generation] = (to_float32(hunters), to_float32(hiders))
        if generation % 10 == 0 or generation == config.generations:
            row = {"generation": float(generation)}
            row.update(checkup(to_float32(hunters), to_float32(hiders), watch))
            run.log.append(row)
            if progress:
                progress(row)
        if generation == config.generations:
            break
        if generation % config.archive_every == 0 and generation > 0:
            archive_hunters.append(to_float32(hunters))
            archive_hiders.append(to_float32(hiders))

        noise_h = rng.normal(size=(config.pairs, hunters.size))
        noise_h = np.concatenate((noise_h, -noise_h))
        noise_d = rng.normal(size=(config.pairs, hiders.size))
        noise_d = np.concatenate((noise_d, -noise_d))
        cand_h = hunters[None, :] + config.sigma * noise_h
        cand_d = hiders[None, :] + config.sigma * noise_d

        # Games 0..n-1 and n..2n-1: nudged hunters against nudged hiders, paired two different ways.
        # Games 2n..3n-1: nudged hunters against an old hider. 3n..4n-1: old hunters against
        # nudged hiders.
        perm_a = rng.permutation(n)
        perm_b = rng.permutation(n)
        old_d = np.stack([archive_hiders[i] for i in rng.integers(0, len(archive_hiders), n)])
        old_h = np.stack([archive_hunters[i] for i in rng.integers(0, len(archive_hunters), n)])
        hunter_vectors = np.concatenate((cand_h, cand_h[perm_b], cand_h, old_h))
        hider_vectors = np.concatenate((cand_d[perm_a], cand_d, old_d, cand_d))
        # The hunter of game i in block 0 is candidate i, its hider is candidate perm_a[i].
        hunter_vectors[:n] = cand_h
        hider_vectors[:n] = cand_d[perm_a]
        hunter_vectors[n : 2 * n] = cand_h[perm_b]
        hider_vectors[n : 2 * n] = cand_d[np.arange(n)]
        # Every brain meets the same few arenas this generation, so differences in score come
        # from the brains and not from who drew an easy map.
        shared = rng.integers(0, config.layout_pool, config.shared_layouts)
        layouts = _take(pool, shared[np.arange(4 * n) % config.shared_layouts])

        shaping = config.shaping * max(0.0, 1.0 - generation / config.shaping_fades_at)
        outcome = play(layouts, NeuralPolicy(hunter_vectors), NeuralPolicy(hider_vectors))
        f_hunter, f_hider = fitness(outcome, shaping)

        score_h = np.zeros(n)
        score_d = np.zeros(n)
        count_h = np.zeros(n)
        count_d = np.zeros(n)
        np.add.at(score_h, np.arange(n), f_hunter[:n])
        np.add.at(count_h, np.arange(n), 1)
        np.add.at(score_h, perm_b, f_hunter[n : 2 * n])
        np.add.at(count_h, perm_b, 1)
        np.add.at(score_h, np.arange(n), f_hunter[2 * n : 3 * n])
        np.add.at(count_h, np.arange(n), 1)
        np.add.at(score_d, perm_a, f_hider[:n])
        np.add.at(count_d, perm_a, 1)
        np.add.at(score_d, np.arange(n), f_hider[n : 2 * n])
        np.add.at(count_d, np.arange(n), 1)
        np.add.at(score_d, np.arange(n), f_hider[3 * n :])
        np.add.at(count_d, np.arange(n), 1)
        score_h /= count_h
        score_d /= count_d

        for theta, noise, scores, adam, name in (
            (hunters, noise_h, score_h, adam_hunters, "hunters"),
            (hiders, noise_d, score_d, adam_hiders, "hiders"),
        ):
            shaped = rank_shape(scores)
            gradient = (shaped[:, None] * noise).sum(axis=0) / (n * config.sigma)
            gradient -= config.weight_decay * theta
            updated = adam.ascend(theta, gradient)
            if name == "hunters":
                hunters = updated
            else:
                hiders = updated
    run.hunters = hunters
    run.hiders = hiders
    return run
