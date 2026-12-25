"""Who plays: trained brains and the two hand-written baselines."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from atlas_model_lab.hunt import arena as A
from atlas_model_lab.hunt import brain
from atlas_model_lab.hunt.sim import World

FloatArray = npt.NDArray[np.float64]


def wrap(angle: FloatArray) -> FloatArray:
    return np.asarray((angle + np.pi) % (2.0 * np.pi) - np.pi)


class NeuralPolicy:
    """One team driven by brains. ``vectors`` is ``(B, PARAMS)``, one weight set per game.

    Both bodies of a team share the weights but keep their own hidden state.
    """

    def __init__(self, vectors: FloatArray) -> None:
        self.weights = brain.unpack(np.asarray(vectors, dtype=np.float64))
        self.hidden: FloatArray | None = None

    def act(self, world: World, team: int) -> tuple[FloatArray, FloatArray]:
        lo = 0 if team == 0 else A.N_HUNTERS
        obs = world.obs[:, lo : lo + 2, :]
        if self.hidden is None:
            self.hidden = np.zeros((obs.shape[0], 2, brain.HIDDEN))
        turn, thrust, self.hidden = brain.step(self.weights, obs, self.hidden)
        return turn, thrust


def _nearest(world: World, mine: slice, theirs: slice, need_alive: bool) -> FloatArray:
    """Vector from each of my bodies to the nearest of theirs, shape ``(B, 2, 2)``."""

    a = world.xy[:, mine, :]
    b = world.xy[:, theirs, :]
    gap = b[:, None, :, :] - a[:, :, None, :]
    dist = np.sqrt((gap**2).sum(axis=3))
    if need_alive:
        dist = np.where(world.alive[:, None, theirs], dist, np.inf)
    pick = dist.argmin(axis=2)
    chosen = np.take_along_axis(gap, pick[:, :, None, None], axis=2)[:, :, 0, :]
    return np.asarray(chosen)


class ChaserPolicy:
    """Hand-written hunters: run straight at the nearest living hider. Sees everything.

    This is the baseline, and it cheats: it reads true positions through walls.
    """

    def act(self, world: World, team: int) -> tuple[FloatArray, FloatArray]:
        gap = _nearest(world, slice(0, A.N_HUNTERS), slice(A.N_HUNTERS, A.N_AGENTS), True)
        want = np.arctan2(gap[..., 1], gap[..., 0])
        turn = np.clip(wrap(want - world.heading[:, : A.N_HUNTERS]) / A.TURN_MAX, -1.0, 1.0)
        anyone = world.alive[:, A.N_HUNTERS :].any(axis=1)[:, None]
        thrust = np.where(anyone, 1.0, 0.0) * np.ones_like(turn)
        return np.asarray(turn), np.asarray(thrust)


class RunnerPolicy:
    """Hand-written hiders: run away from the nearest hunter and bounce off walls.

    This baseline cheats too: it knows where the hunters are at all times.
    """

    def act(self, world: World, team: int) -> tuple[FloatArray, FloatArray]:
        lo = A.N_HUNTERS
        away = -_nearest(world, slice(lo, A.N_AGENTS), slice(0, A.N_HUNTERS), False)
        norm = np.maximum(np.sqrt((away**2).sum(axis=2, keepdims=True)), 1e-9)
        want = away / norm
        pos = world.xy[:, lo:, :]
        edge = np.stack(
            (
                np.maximum(0.15 - pos[..., 0], 0.0) - np.maximum(pos[..., 0] - 0.85, 0.0),
                np.maximum(0.15 - pos[..., 1], 0.0) - np.maximum(pos[..., 1] - 0.85, 0.0),
            ),
            axis=2,
        )
        push = edge / 0.15 * 2.0
        for k in range(world.walls.shape[1]):
            x0 = world.walls[:, k, 0][:, None]
            y0 = world.walls[:, k, 1][:, None]
            x1 = world.walls[:, k, 2][:, None]
            y1 = world.walls[:, k, 3][:, None]
            qx = np.clip(pos[..., 0], x0, x1)
            qy = np.clip(pos[..., 1], y0, y1)
            dx = pos[..., 0] - qx
            dy = pos[..., 1] - qy
            dist = np.maximum(np.sqrt(dx * dx + dy * dy), 1e-9)
            strength = np.maximum(0.12 - dist, 0.0) / 0.12 * 2.0
            push = push + np.stack((dx / dist * strength, dy / dist * strength), axis=2)
        steer = want + push
        goal = np.arctan2(steer[..., 1], steer[..., 0])
        turn = np.clip(wrap(goal - world.heading[:, lo:]) / A.TURN_MAX, -1.0, 1.0)
        thrust = np.where(world.alive[:, lo:], 1.0, 0.0)
        return np.asarray(turn), np.asarray(thrust)


class FrozenPolicy:
    """Hiders that stand still: the weakest possible opponent."""

    def act(self, world: World, team: int) -> tuple[FloatArray, FloatArray]:
        zeros = np.zeros((world.size, 2))
        return zeros, zeros
