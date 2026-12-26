"""A small recurrent brain written out in NumPy.

One step is ``h' = tanh(x @ Wx + h @ Wh + b)`` then ``out = tanh(h' @ Wo + bo)``. The first output
is how hard to turn, the second is how hard to push forward. The hidden state ``h`` is the only
memory, which is what lets a hunter keep chasing a hider that just went round a corner.

A team shares one set of weights, and every game in a batch can carry its own set, so the same
code evaluates a whole generation of mutated brains at once.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from atlas_model_lab.hunt.arena import OBS_SIZE

FloatArray = npt.NDArray[np.float64]

HIDDEN = 16
OUTPUTS = 2
SIZES = {
    "wx": (OBS_SIZE, HIDDEN),
    "wh": (HIDDEN, HIDDEN),
    "b": (HIDDEN,),
    "wo": (HIDDEN, OUTPUTS),
    "bo": (OUTPUTS,),
}
PARAMS = sum(int(np.prod(s)) for s in SIZES.values())


def init_vector(rng: np.random.Generator) -> FloatArray:
    """Small random weights, scaled by fan-in."""

    parts = [
        rng.normal(size=SIZES["wx"]) / np.sqrt(OBS_SIZE),
        rng.normal(size=SIZES["wh"]) * 0.5 / np.sqrt(HIDDEN),
        np.zeros(SIZES["b"]),
        rng.normal(size=SIZES["wo"]) / np.sqrt(HIDDEN),
        np.zeros(SIZES["bo"]),
    ]
    return np.concatenate([p.ravel() for p in parts])


def unpack(vectors: FloatArray) -> dict[str, FloatArray]:
    """Split ``(B, PARAMS)`` into per-game weight matrices."""

    batch = vectors.shape[0]
    out: dict[str, FloatArray] = {}
    start = 0
    for name, shape in SIZES.items():
        size = int(np.prod(shape))
        out[name] = vectors[:, start : start + size].reshape((batch, *shape))
        start += size
    return out


def step(
    weights: dict[str, FloatArray], observation: FloatArray, hidden: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """One step for ``(B, bodies, OBS_SIZE)`` inputs. Returns turn, thrust and the new hidden."""

    pre = (
        np.matmul(observation, weights["wx"])
        + np.matmul(hidden, weights["wh"])
        + weights["b"][:, None, :]
    )
    new_hidden = np.tanh(pre)
    out = np.tanh(np.matmul(new_hidden, weights["wo"]) + weights["bo"][:, None, :])
    return out[..., 0], (out[..., 1] + 1.0) / 2.0, new_hidden
