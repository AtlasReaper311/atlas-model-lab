"""The creature's brain: a small multilayer network built from the lab's own layers.

It has the same shape of arithmetic as the digit network, ``Dense -> ReLU -> Dense ->
ReLU -> Dense``, with a squashed output so each muscle gets a number between 0 and 1.
Nobody backpropagates through a physics simulation here. The brain is trained by
evolution (see ``evolve.py``), so the weights live in one flat vector and a whole
population is evaluated with batched matrix products.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from atlas_model_lab.layers import Dense, ReLU

FloatArray = npt.NDArray[np.float64]

SIZES = (25, 32, 24, 6)


def parameter_count(sizes: tuple[int, ...] = SIZES) -> int:
    return sum(a * b + b for a, b in zip(sizes[:-1], sizes[1:], strict=True))


def init_vector(rng: np.random.Generator, sizes: tuple[int, ...] = SIZES) -> FloatArray:
    """He-style random weights. A new brain is wired at random, so it flails."""

    parts: list[FloatArray] = []
    for a, b in zip(sizes[:-1], sizes[1:], strict=True):
        scale = np.sqrt(2.0 / a)
        parts.append(rng.normal(0.0, scale, size=a * b))
        parts.append(np.zeros(b))
    return np.concatenate(parts)


def unpack(
    vectors: FloatArray, sizes: tuple[int, ...] = SIZES
) -> list[tuple[FloatArray, FloatArray]]:
    """Split vectors of shape (n, parameters) into per-layer (weights, biases)."""

    layers: list[tuple[FloatArray, FloatArray]] = []
    offset = 0
    count = vectors.shape[0]
    for a, b in zip(sizes[:-1], sizes[1:], strict=True):
        weights = vectors[:, offset : offset + a * b].reshape(count, a, b)
        offset += a * b
        bias = vectors[:, offset : offset + b]
        offset += b
        layers.append((weights, bias))
    return layers


def forward(vectors: FloatArray, inputs: FloatArray, sizes: tuple[int, ...] = SIZES) -> FloatArray:
    """Run one input row per brain. ``vectors`` is (n, parameters), ``inputs`` is (n, features).

    Returns muscle targets in [0, 1], shape (n, outputs).
    """

    layers = unpack(vectors, sizes)
    values = inputs
    for index, (weights, bias) in enumerate(layers):
        values = np.einsum("nf,nfo->no", values, weights) + bias
        if index < len(layers) - 1:
            values = np.maximum(values, 0.0)
    return 0.5 + 0.5 * np.tanh(values)


def as_layers(vector: FloatArray, sizes: tuple[int, ...] = SIZES) -> list[Dense | ReLU]:
    """Build the same brain from the lab's ``Dense`` and ``ReLU`` classes (used by tests)."""

    layers: list[Dense | ReLU] = []
    for index, (weights, bias) in enumerate(unpack(vector[None, :], sizes)):
        layers.append(
            Dense(
                sizes[index],
                sizes[index + 1],
                weights=weights[0].astype(np.float64),
                bias=bias[0].astype(np.float64),
            )
        )
        if index < len(sizes) - 2:
            layers.append(ReLU())
    return layers
