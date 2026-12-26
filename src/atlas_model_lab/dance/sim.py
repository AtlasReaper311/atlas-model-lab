"""Run brains against tracks in the physics world and record what happened."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from atlas_model_lab.dance import brain, physics
from atlas_model_lab.dance.tracks import EAR_FEATURES, Ears, Track

FloatArray = npt.NDArray[np.float64]

BODY_FEATURES = 13
STRIKE_SPEED = 0.35  # metres per second a foot must be moving down to count as a stomp


@dataclass
class Record:
    """Everything the scorer and the page need from one batch of runs.

    The batch index is ``brain * tracks + track``. Times are in seconds from the start of
    the music.
    """

    dt: float
    strikes: npt.NDArray[np.bool_]  # (physics steps, batch) a foot landed hard
    top_height: FloatArray  # (physics steps, batch)
    body_angle: FloatArray  # (physics steps, batch)
    back_x: FloatArray  # (physics steps, batch)
    activation: FloatArray  # (policy steps, batch, muscles)
    frames: FloatArray | None  # (physics steps, batch, points, 2) when asked for


def body_features(
    world: physics.World, previous_angle: FloatArray
) -> tuple[FloatArray, FloatArray]:
    pos = world.position
    line = pos[:, physics.FRONT] - pos[:, physics.BACK]
    angle = np.arctan2(line[:, 1], line[:, 0])
    top = pos[:, physics.TOP]
    top_before = world.previous[:, physics.TOP]
    velocity = (top - top_before) / physics.SUBSTEP
    spin = (angle - previous_angle) / (physics.SUBSTEP * physics.POLICY_EVERY)
    features = np.column_stack(
        (
            top[:, 1] - 0.5,
            angle,
            velocity[:, 0],
            velocity[:, 1] * 0.5,
            world.grounded[:, 0].astype(np.float64),
            world.grounded[:, 1].astype(np.float64),
            spin * 0.2,
            world.activation - 0.5,
        )
    )
    return features, angle


def rollout(
    vectors: FloatArray,
    tracks: list[Track],
    *,
    ear_tracks: list[Track] | None = None,
    deaf: bool = False,
    keep_frames: bool = False,
) -> Record:
    """Run every brain on every track. ``vectors`` has shape (brains, parameters)."""

    brains, track_count = vectors.shape[0], len(tracks)
    batch = brains * track_count
    per_run = np.repeat(vectors, track_count, axis=0)
    ears = Ears(ear_tracks or tracks, deaf=deaf, steps=int(min(t.duration for t in tracks) * 30))
    duration = min(t.duration for t in tracks)
    policy_steps = int(duration / (physics.SUBSTEP * physics.POLICY_EVERY))
    physics_steps = policy_steps * physics.POLICY_EVERY

    world = physics.World(batch)
    dt = physics.SUBSTEP
    strikes = np.zeros((physics_steps, batch), dtype=bool)
    top_height = np.zeros((physics_steps, batch))
    body_angle = np.zeros((physics_steps, batch))
    back_x = np.zeros((physics_steps, batch))
    activation = np.zeros((policy_steps, batch, physics.MUSCLES))
    frames = np.zeros((physics_steps, batch, physics.POINTS, 2)) if keep_frames else None
    angle = np.zeros(batch)
    start_x = world.position[:, physics.BACK, 0].copy()

    step = 0
    for n in range(policy_steps):
        body, angle = body_features(world, angle)
        heard = ears.at_step(n)[np.arange(batch) % track_count]
        inputs = np.concatenate((heard, body), axis=1)
        assert inputs.shape[1] == EAR_FEATURES + BODY_FEATURES == brain.SIZES[0]
        world.set_target(brain.forward(per_run, inputs))
        activation[n] = world.activation
        for _ in range(physics.POLICY_EVERY):
            before_contact = world.grounded.copy()
            before_height = world.position[:, (physics.F_FOOT, physics.B_FOOT), 1].copy()
            world.step()
            drop = (before_height - world.position[:, (physics.F_FOOT, physics.B_FOOT), 1]) / dt
            hard = world.grounded & ~before_contact & (drop > STRIKE_SPEED)
            strikes[step] = hard.any(axis=1)
            top_height[step] = world.position[:, physics.TOP, 1]
            line = world.position[:, physics.FRONT] - world.position[:, physics.BACK]
            body_angle[step] = np.arctan2(line[:, 1], line[:, 0])
            back_x[step] = world.position[:, physics.BACK, 0] - start_x
            if frames is not None:
                frames[step] = world.position
            step += 1
    return Record(dt, strikes, top_height, body_angle, back_x, activation, frames)
