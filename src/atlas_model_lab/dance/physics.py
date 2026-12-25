"""A small soft-body creature in two dimensions, simulated for a whole population at once.

The creature ("Wobble") is a low, wide bean on two pairs of legs, with a head and a tail.
It is nine point masses joined by stiff bones. Six soft "muscle" springs sit across the
joints, and the brain sets their target lengths, which sets the joint angles. Gravity, a
floor with friction and a little damping do the rest, so every bit of motion comes from
the network. Wobble stands on a wide base on purpose: a creature that falls over in the
first second teaches the network nothing about music.

The solver is position-based dynamics (Verlet integration plus iterated distance
constraints). All arithmetic is NumPy and is batched over a leading axis, so one call
advances many creatures, each with its own brain and its own track.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

HEAD, FRONT, BACK, TOP, TAIL, F_KNEE, F_FOOT, B_KNEE, B_FOOT = range(9)
POINTS = 9
MUSCLES = 6  # front hip, front knee, back hip, back knee, head nod, tail flick
MUSCLE_NAMES = ("front hip", "front knee", "back hip", "back knee", "head", "tail")

# Bone lengths in metres.
BODY_LEN = 0.50
HUMP_LEN = 0.33
NECK_LEN = 0.26
TAIL_LEN = 0.25
THIGH_LEN = 0.26
SHIN_LEN = 0.26

MASS = np.array([1.1, 2.6, 2.6, 1.6, 0.5, 0.8, 1.4, 0.8, 1.4])
INV_MASS = 1.0 / MASS

GRAVITY = 9.8
FLOOR_FRICTION = 0.6
DAMPING = 0.9985
SUBSTEP = 1.0 / 60.0
POLICY_EVERY = 2  # one brain decision every two physics steps (30 Hz)
ITERATIONS = 12
BONE_STIFFNESS = 0.9
MUSCLE_STIFFNESS = 0.9
MUSCLE_RESPONSE = 0.4  # how fast an activation moves toward the brain's target

BONES: tuple[tuple[int, int, float], ...] = (
    (FRONT, BACK, BODY_LEN),
    (FRONT, TOP, HUMP_LEN),
    (BACK, TOP, HUMP_LEN),
    (FRONT, HEAD, NECK_LEN),
    (BACK, TAIL, TAIL_LEN),
    (FRONT, F_KNEE, THIGH_LEN),
    (F_KNEE, F_FOOT, SHIN_LEN),
    (BACK, B_KNEE, THIGH_LEN),
    (B_KNEE, B_FOOT, SHIN_LEN),
)

# Each muscle is (point a, point b, bone length 1, bone length 2, lowest angle, highest angle).
# The span a-b is set by the angle between the two bones that meet at the joint:
#   span^2 = l1^2 + l2^2 + 2 l1 l2 cos(angle)
# where the angle is how far the second bone turns away from running straight on.
MUSCLE_SPECS: tuple[tuple[int, int, float, float, float, float], ...] = (
    (BACK, F_KNEE, BODY_LEN, THIGH_LEN, 0.9, 2.4),
    (FRONT, F_FOOT, THIGH_LEN, SHIN_LEN, 0.05, 1.7),
    (FRONT, B_KNEE, BODY_LEN, THIGH_LEN, 0.9, 2.4),
    (BACK, B_FOOT, THIGH_LEN, SHIN_LEN, 0.05, 1.7),
    (TOP, HEAD, HUMP_LEN, NECK_LEN, 0.4, 2.3),
    (TOP, TAIL, HUMP_LEN, TAIL_LEN, 0.4, 2.3),
)

_BONE_A = np.array([b[0] for b in BONES])
_BONE_B = np.array([b[1] for b in BONES])
_BONE_L = np.array([b[2] for b in BONES])
_MUSCLE_A = np.array([m[0] for m in MUSCLE_SPECS])
_MUSCLE_B = np.array([m[1] for m in MUSCLE_SPECS])

# Rest activation: standing tall, knees a little bent, head up, tail up.
REST_ACTIVATION = np.array([0.45, 0.3, 0.45, 0.3, 0.5, 0.5])


def muscle_length(activation: FloatArray) -> FloatArray:
    """Map activations in [0, 1] to spans between the muscle end points."""

    values = np.clip(activation, 0.0, 1.0)
    lengths = np.empty_like(values)
    for index, (_, _, l1, l2, low, high) in enumerate(MUSCLE_SPECS):
        angle = low + (high - low) * values[..., index]
        lengths[..., index] = np.sqrt(l1 * l1 + l2 * l2 + 2.0 * l1 * l2 * np.cos(angle))
    return lengths


def rest_pose(batch: int) -> FloatArray:
    """Return a rough standing pose for ``batch`` creatures, shape (batch, 9, 2)."""

    pose = np.zeros((POINTS, 2))
    pose[FRONT] = (0.25, 0.46)
    pose[BACK] = (-0.25, 0.46)
    pose[TOP] = (0.0, 0.68)
    pose[HEAD] = (0.37, 0.70)
    pose[TAIL] = (-0.38, 0.66)
    pose[F_KNEE] = (0.30, 0.22)
    pose[F_FOOT] = (0.25, 0.0)
    pose[B_KNEE] = (-0.20, 0.22)
    pose[B_FOOT] = (-0.25, 0.0)
    return np.repeat(pose[None], batch, axis=0)


class World:
    """Positions and muscle state for a batch of creatures."""

    def __init__(self, batch: int) -> None:
        self.batch = batch
        self.position: FloatArray = rest_pose(batch)
        self.previous: FloatArray = self.position.copy()
        self.activation: FloatArray = np.repeat(REST_ACTIVATION[None], batch, axis=0)
        self.target_length = muscle_length(self.activation)
        self._bone_length = _BONE_L[None, :]
        self.grounded = np.zeros((batch, 2), dtype=bool)
        self._assemble()
        for _ in range(60):  # let the creature settle before the music starts
            self.step()
        self.previous = self.position.copy()

    def _assemble(self) -> None:
        """Bring the starting pose into line with the bones and rest muscles, then lift it clear."""

        pos = self.position
        for _ in range(300):
            for index, (a, b, wa, wb) in enumerate(_BONE_LIST):
                _pull(pos, a, b, wa, wb, self._bone_length[:, index], 0.9)
            for index, (a, b, wa, wb) in enumerate(_MUSCLE_LIST):
                _pull(pos, a, b, wa, wb, self.target_length[:, index], 0.9)
        # Turn the whole body so the back-to-front line points along +x, and lift it clear.
        line = pos[:, FRONT] - pos[:, BACK]
        turn = -np.arctan2(line[:, 1], line[:, 0])
        cos, sin = np.cos(turn)[:, None], np.sin(turn)[:, None]
        centred = pos - pos[:, BACK : BACK + 1]
        pos = np.stack(
            (
                centred[..., 0] * cos - centred[..., 1] * sin,
                centred[..., 0] * sin + centred[..., 1] * cos,
            ),
            axis=-1,
        )
        pos[..., 1] -= pos[..., 1].min(axis=1, keepdims=True) - 0.01
        self.position = pos
        self.previous = pos.copy()

    def set_target(self, target: FloatArray) -> None:
        """Move muscle activations toward the brain's targets (values in [0, 1])."""

        self.activation = self.activation + MUSCLE_RESPONSE * (target - self.activation)
        self.target_length = muscle_length(self.activation)

    def step(self) -> None:
        pos = self.position
        velocity = (pos - self.previous) * DAMPING
        velocity[..., 1] -= GRAVITY * SUBSTEP * SUBSTEP
        self.previous = pos.copy()
        pos = self._relax(pos + velocity)
        self.grounded = pos[:, (F_FOOT, B_FOOT), 1] <= 0.004
        self.position = pos

    def _relax(self, pos: FloatArray) -> FloatArray:
        previous = self.previous
        bone_length = self._bone_length
        target = self.target_length
        for _ in range(ITERATIONS):
            for index, (a, b, wa, wb) in enumerate(_BONE_LIST):
                _pull(pos, a, b, wa, wb, bone_length[:, index], BONE_STIFFNESS)
            for index, (a, b, wa, wb) in enumerate(_MUSCLE_LIST):
                _pull(pos, a, b, wa, wb, target[:, index], MUSCLE_STIFFNESS)
            below = pos[..., 1] < 0.0
            pos[..., 1] = np.where(below, 0.0, pos[..., 1])
            # Friction: a point on the floor loses most of its sideways travel this step.
            slide = pos[..., 0] - previous[..., 0]
            pos[..., 0] = np.where(below, pos[..., 0] - slide * FLOOR_FRICTION, pos[..., 0])
        return pos


def _item(a: int, b: int) -> tuple[int, int, float, float]:
    return a, b, float(INV_MASS[a]), float(INV_MASS[b])


_BONE_LIST = [_item(int(a), int(b)) for a, b in zip(_BONE_A, _BONE_B, strict=True)]
_MUSCLE_LIST = [_item(int(a), int(b)) for a, b in zip(_MUSCLE_A, _MUSCLE_B, strict=True)]


def _pull(
    pos: FloatArray,
    a: int,
    b: int,
    wa: float,
    wb: float,
    length: FloatArray,
    stiffness: float,
) -> None:
    """Move points a and b toward the target span, shared by inverse mass (in place)."""

    delta = pos[:, b] - pos[:, a]
    distance = np.sqrt(delta[:, 0] * delta[:, 0] + delta[:, 1] * delta[:, 1]) + 1e-9
    share = (stiffness / (wa + wb)) * (1.0 - length / distance)
    move = delta * share[:, None]
    pos[:, a] += move * wa
    pos[:, b] -= move * wb
