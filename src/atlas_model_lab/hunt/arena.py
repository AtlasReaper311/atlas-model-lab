"""The arena: a unit square with a few walls, plus the constants every other file shares.

Everything is in world units where the arena is 1 by 1. Two hunters (agents 0 and 1) chase two
hiders (agents 2 and 3). The web page repeats these numbers in ``web/hunt/engine.js``, and a test
checks that the two implementations agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

BODY_RADIUS = 0.025  # what collides with walls
SENSE_RADIUS = (
    0.05  # what a ray hits, fatter than the body so thin gaps between rays do not hide anyone
)
TAG_DISTANCE = 0.05  # a hunter this close to a hider catches it
N_RAYS = 17
FOV = np.deg2rad(300.0)
VIEW_RANGE = 0.7
HUNTER_SPEED = 0.0115  # world units per step
HIDER_SPEED = 0.0135
TURN_MAX = 0.30  # radians per step, for both teams
STEPS = 360
N_WALLS = 5
N_HUNTERS = 2
N_HIDERS = 2
N_AGENTS = N_HUNTERS + N_HIDERS
RAY_OFFSETS: FloatArray = np.linspace(-FOV / 2.0, FOV / 2.0, N_RAYS)
OBS_SIZE = 3 * N_RAYS + 1  # wall, enemy and ally per ray, plus a bump flag


@dataclass
class Layout:
    """Starting positions and walls for a batch of games."""

    walls: FloatArray  # (B, N_WALLS, 4) as x0, y0, x1, y1
    xy: FloatArray  # (B, N_AGENTS, 2)
    heading: FloatArray  # (B, N_AGENTS)

    @property
    def size(self) -> int:
        return int(self.walls.shape[0])


def _clear_of_walls(point: FloatArray, walls: FloatArray, margin: float) -> bool:
    px, py = float(point[0]), float(point[1])
    for x0, y0, x1, y1 in walls:
        cx = min(max(px, x0), x1)
        cy = min(max(py, y0), y1)
        if (px - cx) ** 2 + (py - cy) ** 2 < margin**2:
            return False
    return True


def _make_walls(rng: np.random.Generator) -> FloatArray:
    """Five straight walls that never touch each other, so every gap is wide enough to pass."""

    walls: list[tuple[float, float, float, float]] = []
    thickness = 0.04
    while len(walls) < N_WALLS:
        length = rng.uniform(0.16, 0.36)
        cx, cy = rng.uniform(0.12, 0.88, size=2)
        horizontal = bool(rng.random() < 0.5)
        half_x, half_y = (length / 2, thickness / 2) if horizontal else (thickness / 2, length / 2)
        candidate = (cx - half_x, cy - half_y, cx + half_x, cy + half_y)
        if candidate[0] < 0.04 or candidate[1] < 0.04 or candidate[2] > 0.96 or candidate[3] > 0.96:
            continue
        gap = 0.11
        clash = any(
            candidate[0] < w[2] + gap
            and candidate[2] > w[0] - gap
            and candidate[1] < w[3] + gap
            and candidate[3] > w[1] - gap
            for w in walls
        )
        if not clash:
            walls.append(candidate)
    return np.array(walls, dtype=np.float64)


def make_layouts(rng: np.random.Generator, count: int) -> Layout:
    """Random walls and spawns. Hunters start together near an edge, hiders far from them."""

    all_walls = np.zeros((count, N_WALLS, 4))
    xy = np.zeros((count, N_AGENTS, 2))
    heading = np.zeros((count, N_AGENTS))
    for i in range(count):
        while True:
            walls = _make_walls(rng)
            side = int(rng.integers(0, 4))
            along = rng.uniform(0.2, 0.8)
            base = np.array(
                [[0.07, along], [0.93, along], [along, 0.07], [along, 0.93]][side], dtype=np.float64
            )
            hunters = base + rng.uniform(-0.05, 0.05, size=(N_HUNTERS, 2))
            hiders = rng.uniform(0.08, 0.92, size=(N_HIDERS, 2))
            ok = all(_clear_of_walls(p, walls, 0.07) for p in np.vstack((hunters, hiders)))
            ok = ok and all(np.linalg.norm(h - base) > 0.5 for h in hiders)
            ok = ok and float(np.linalg.norm(hiders[0] - hiders[1])) > 0.12
            if ok:
                break
        all_walls[i] = walls
        xy[i] = np.vstack((hunters, hiders))
        heading[i] = rng.uniform(-np.pi, np.pi, size=N_AGENTS)
    return Layout(all_walls, xy, heading)
