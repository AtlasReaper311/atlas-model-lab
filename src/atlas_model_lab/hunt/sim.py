"""The game itself, simulated for a whole batch of games at once.

Each step: every agent senses with rays, its brain (or a scripted rule) picks a turn and a push,
the agents move and slide along walls, and any hunter within tagging distance of a living hider
catches it. Caught hiders stop and are invisible. A game ends when no hider is left or the clock
runs out. Hiders win by lasting the clock.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from atlas_model_lab.hunt import arena as A

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

_TINY = 1e-9
_TEAM = np.array([0, 0, 1, 1])
_ENEMY = _TEAM[:, None] != _TEAM[None, :]
_ALLY = (_TEAM[:, None] == _TEAM[None, :]) & ~np.eye(A.N_AGENTS, dtype=bool)


@dataclass
class World:
    """The state of a batch of games."""

    walls: FloatArray  # (B, K, 4)
    xy: FloatArray  # (B, 4, 2)
    heading: FloatArray  # (B, 4)
    alive: BoolArray  # (B, 4), hunters are always alive
    bump: FloatArray  # (B, 4) 1 if the agent touched a wall last step
    obs: FloatArray  # (B, 4, OBS_SIZE)

    @property
    def size(self) -> int:
        return int(self.xy.shape[0])


class Policy(Protocol):
    """Chooses ``(turn, thrust)`` for one team, each of shape ``(B, 2)``."""

    def act(self, world: World, team: int) -> tuple[FloatArray, FloatArray]:
        """Return the turn and thrust for the two bodies of ``team`` (0 hunters, 1 hiders)."""
        raise NotImplementedError


@dataclass
class Outcome:
    """Results per game. ``survival`` counts steps each hider lasted, out of ``steps``."""

    survival: FloatArray  # (B, 2)
    steps: int
    closeness: FloatArray  # (B,) mean closeness of the nearest hunter to a living hider
    final: World

    @property
    def hider_score(self) -> FloatArray:
        """Fraction of the clock the average hider lasted: 1 is untouched, 0 is caught at once."""

        return np.asarray(self.survival.mean(axis=1) / self.steps)

    @property
    def caught_fraction(self) -> FloatArray:
        return np.asarray((self.survival < self.steps).mean(axis=1))


def _safe(direction: FloatArray) -> FloatArray:
    return np.where(np.abs(direction) < _TINY, _TINY, direction)


def sense(world: World) -> FloatArray:
    """Cast every agent's rays and return the ``(B, 4, OBS_SIZE)`` observation."""

    batch = world.size
    angle = world.heading[:, :, None] + A.RAY_OFFSETS[None, None, :]  # (B, 4, R)
    dx = _safe(np.cos(angle))
    dy = _safe(np.sin(angle))
    ox = world.xy[:, :, 0][:, :, None]
    oy = world.xy[:, :, 1][:, :, None]

    # Distance to the arena edge and to each wall rectangle.
    wall_t = np.minimum(
        np.where(dx > 0, (1.0 - ox) / dx, (0.0 - ox) / dx),
        np.where(dy > 0, (1.0 - oy) / dy, (0.0 - oy) / dy),
    )
    x0 = world.walls[:, None, None, :, 0]
    y0 = world.walls[:, None, None, :, 1]
    x1 = world.walls[:, None, None, :, 2]
    y1 = world.walls[:, None, None, :, 3]
    ex = ox[..., None]
    ey = oy[..., None]
    ddx = dx[..., None]
    ddy = dy[..., None]
    tx_a = (x0 - ex) / ddx
    tx_b = (x1 - ex) / ddx
    ty_a = (y0 - ey) / ddy
    ty_b = (y1 - ey) / ddy
    near = np.maximum(np.minimum(tx_a, tx_b), np.minimum(ty_a, ty_b))
    far = np.minimum(np.maximum(tx_a, tx_b), np.maximum(ty_a, ty_b))
    hit = (near <= far) & (far > 0.0)
    rect_t = np.where(hit, np.maximum(near, 0.0), np.inf).min(axis=3)
    wall_t = np.minimum(wall_t, rect_t)
    wall_t = np.minimum(wall_t, A.VIEW_RANGE)

    # Other agents as circles. Result (B, 4 seer, R, 4 target).
    cx = world.xy[:, None, None, :, 0] - ox[..., None]
    cy = world.xy[:, None, None, :, 1] - oy[..., None]
    along = cx * dx[..., None] + cy * dy[..., None]
    miss2 = cx * cx + cy * cy - along * along
    s2 = A.SENSE_RADIUS**2
    inside = miss2 < s2
    reach = along - np.sqrt(np.where(inside, s2 - miss2, 0.0))
    seen = inside & (along > 0.0) & (reach < wall_t[..., None]) & world.alive[:, None, None, :]
    reach = np.where(seen, reach, np.inf)
    enemy_t = np.where(_ENEMY[None, :, None, :], reach, np.inf).min(axis=3)
    ally_t = np.where(_ALLY[None, :, None, :], reach, np.inf).min(axis=3)

    wall_c = 1.0 - wall_t / A.VIEW_RANGE
    enemy_c = np.where(np.isfinite(enemy_t), 1.0 - enemy_t / A.VIEW_RANGE, 0.0)
    ally_c = np.where(np.isfinite(ally_t), 1.0 - ally_t / A.VIEW_RANGE, 0.0)
    return np.concatenate((wall_c, enemy_c, ally_c, world.bump[:, :, None]), axis=2).reshape(
        batch, A.N_AGENTS, A.OBS_SIZE
    )


def _push_out(world: World) -> BoolArray:
    """Slide agents out of walls and keep them inside the arena. Returns who touched something."""

    touched = np.zeros(world.xy.shape[:2], dtype=bool)
    r = A.BODY_RADIUS
    for _ in range(2):
        for k in range(world.walls.shape[1]):
            x0 = world.walls[:, k, 0][:, None]
            y0 = world.walls[:, k, 1][:, None]
            x1 = world.walls[:, k, 2][:, None]
            y1 = world.walls[:, k, 3][:, None]
            px = world.xy[:, :, 0]
            py = world.xy[:, :, 1]
            qx = np.clip(px, x0, x1)
            qy = np.clip(py, y0, y1)
            dx = px - qx
            dy = py - qy
            dist = np.sqrt(dx * dx + dy * dy)
            deep = (dx == 0.0) & (dy == 0.0)
            touching = dist < r
            gap = np.where(deep, 1.0, dist)
            scale = np.where(touching & ~deep, (r - dist) / gap, 0.0)
            world.xy[:, :, 0] = px + dx * scale
            world.xy[:, :, 1] = py + dy * scale
            # A centre inside a wall: leave by the nearest face.
            left = px - x0
            right = x1 - px
            down = py - y0
            up = y1 - py
            best = np.minimum(np.minimum(left, right), np.minimum(down, up))
            out_x = np.where(left == best, x0 - r, np.where(right == best, x1 + r, px))
            out_y = np.where(
                (left != best) & (right != best),
                np.where(down == best, y0 - r, y1 + r),
                py,
            )
            world.xy[:, :, 0] = np.where(deep, out_x, world.xy[:, :, 0])
            world.xy[:, :, 1] = np.where(deep, out_y, world.xy[:, :, 1])
            touched |= touching
    clipped = np.clip(world.xy, r, 1.0 - r)
    touched |= (clipped != world.xy).any(axis=2)
    world.xy[...] = clipped
    return touched


def start(layout: A.Layout) -> World:
    world = World(
        walls=layout.walls.copy(),
        xy=layout.xy.copy(),
        heading=layout.heading.copy(),
        alive=np.ones((layout.size, A.N_AGENTS), dtype=bool),
        bump=np.zeros((layout.size, A.N_AGENTS)),
        obs=np.zeros((layout.size, A.N_AGENTS, A.OBS_SIZE)),
    )
    world.obs = sense(world)
    return world


def advance(
    world: World,
    hunter_action: tuple[FloatArray, FloatArray],
    hider_action: tuple[FloatArray, FloatArray],
) -> None:
    """Move every living agent one step and resolve tags. Actions are ``(turn, thrust)`` in [-1, 1]
    and [0, 1], each of shape ``(B, 2)``."""

    turn = np.concatenate((hunter_action[0], hider_action[0]), axis=1)
    thrust = np.concatenate((hunter_action[1], hider_action[1]), axis=1)
    speed = np.concatenate(
        (
            np.full((world.size, A.N_HUNTERS), A.HUNTER_SPEED),
            np.full((world.size, A.N_HIDERS), A.HIDER_SPEED),
        ),
        axis=1,
    )
    live = world.alive
    world.heading = world.heading + np.where(live, np.clip(turn, -1.0, 1.0) * A.TURN_MAX, 0.0)
    push = np.where(live, np.clip(thrust, 0.0, 1.0) * speed, 0.0)
    world.xy[:, :, 0] += np.cos(world.heading) * push
    world.xy[:, :, 1] += np.sin(world.heading) * push
    world.bump = _push_out(world).astype(np.float64)
    # Tags: any hunter within reach of a living hider.
    hunters = world.xy[:, : A.N_HUNTERS, :]
    hiders = world.xy[:, A.N_HUNTERS :, :]
    gap = hunters[:, :, None, :] - hiders[:, None, :, :]
    close = (np.sqrt((gap**2).sum(axis=3)) < A.TAG_DISTANCE).any(axis=1)
    world.alive[:, A.N_HUNTERS :] &= ~close
    world.obs = sense(world)


def _closeness(world: World) -> FloatArray:
    hunters = world.xy[:, : A.N_HUNTERS, :]
    hiders = world.xy[:, A.N_HUNTERS :, :]
    gap = np.sqrt(((hunters[:, :, None, :] - hiders[:, None, :, :]) ** 2).sum(axis=3))
    gap = np.where(world.alive[:, None, A.N_HUNTERS :], gap, np.inf)
    nearest = np.minimum(gap.min(axis=(1, 2)), A.VIEW_RANGE)
    return np.asarray(np.where(np.isfinite(nearest), 1.0 - nearest / A.VIEW_RANGE, 0.0))


def play(
    layout: A.Layout,
    hunters: Policy,
    hiders: Policy,
    steps: int = A.STEPS,
    on_step: Callable[[int, World], None] | None = None,
) -> Outcome:
    """Play a batch of games to the end and return how long each hider lasted."""

    world = start(layout)
    survival = np.full((layout.size, A.N_HIDERS), float(steps))
    closeness = np.zeros(layout.size)
    for t in range(steps):
        live_before = world.alive[:, A.N_HUNTERS :].copy()
        closeness += _closeness(world) * live_before.any(axis=1)
        hunter_action = hunters.act(world, 0)
        hider_action = hiders.act(world, 1)
        advance(world, hunter_action, hider_action)
        newly = live_before & ~world.alive[:, A.N_HUNTERS :]
        survival = np.where(newly, float(t + 1), survival)
        if on_step is not None:
            on_step(t, world)
    return Outcome(survival, steps, closeness / steps, world)
