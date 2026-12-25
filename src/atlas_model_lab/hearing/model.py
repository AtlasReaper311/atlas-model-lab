"""A small network that says which drums are in a picture of sound.

It reuses the Stage 2 ``Dense`` and ``ReLU`` layers. The one new idea is the output.
Digits are one-of-ten, so Stage 4 used softmax. Drums can land together (a kick and a
hat on the same beat), so each drum gets its own yes/no output: a sigmoid, trained with
binary cross-entropy. Three numbers between 0 and 1, "how sure am I that a kick is
here", "a snare", "a hat". All three low means "something started, but not a drum".

The maths of the last step is pleasantly simple: for a sigmoid output with binary
cross-entropy, the gradient reaching the logits is just ``(prediction - truth)``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from atlas_model_lab.hearing.features import PATCH_SIZE, FloatArray
from atlas_model_lab.hearing.synth import DRUMS
from atlas_model_lab.layers import Dense, ReLU

DEFAULT_SIZES = (PATCH_SIZE, 192, 96, len(DRUMS))
Observer = Callable[[int, float], None]


def sigmoid(values: FloatArray) -> FloatArray:
    clipped = np.clip(values, -60.0, 60.0)
    return np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float64)


def binary_cross_entropy(logits: FloatArray, targets: FloatArray) -> float:
    """Mean binary cross-entropy from logits, in the numerically stable form."""

    per_value = np.maximum(logits, 0.0) - logits * targets + np.log1p(np.exp(-np.abs(logits)))
    return float(per_value.mean())


class HearingNet:
    """``1792 -> 192 -> 96 -> 3``: two pictures in, three drum probabilities out."""

    def __init__(self, layer_sizes: Sequence[int] = DEFAULT_SIZES, *, seed: int = 0) -> None:
        self.layer_sizes = tuple(layer_sizes)
        rng = np.random.default_rng(seed)
        self.dense: list[Dense] = []
        for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:], strict=True):
            weights = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
            self.dense.append(Dense(fan_in, fan_out, weights=weights))
        self.activations = [ReLU() for _ in self.dense[:-1]]

    def forward_trace(self, inputs: FloatArray) -> list[FloatArray]:
        """Every layer's values: the input, each hidden layer, then the drum probabilities."""

        trace = [np.asarray(inputs, dtype=np.float64)]
        values = trace[0]
        for index, layer in enumerate(self.dense):
            values = layer.forward(values)
            if index < len(self.activations):
                values = self.activations[index].forward(values)
            else:
                values = sigmoid(values)
            trace.append(values)
        return trace

    def probabilities(self, inputs: FloatArray) -> FloatArray:
        return self.forward_trace(inputs)[-1]

    def logits(self, inputs: FloatArray) -> FloatArray:
        values = np.asarray(inputs, dtype=np.float64)
        for index, layer in enumerate(self.dense):
            values = layer.forward(values)
            if index < len(self.activations):
                values = self.activations[index].forward(values)
        return values

    def train_step(self, inputs: FloatArray, targets: FloatArray, *, learning_rate: float) -> float:
        logits = self.logits(inputs)
        loss = binary_cross_entropy(logits, targets)
        gradient = (sigmoid(logits) - targets) / logits.shape[0]  # averaged over the batch
        for index in range(len(self.dense) - 1, -1, -1):
            gradient, weight_gradient, bias_gradient = self.dense[index].backward(gradient)
            if index > 0:
                gradient = self.activations[index - 1].backward(gradient)
            self.dense[index].weights -= learning_rate * weight_gradient
            self.dense[index].bias -= learning_rate * bias_gradient
        return loss

    def save(self, path: Path) -> None:
        arrays: dict[str, npt.NDArray[np.float32]] = {}
        for index, layer in enumerate(self.dense):
            arrays[f"weights_{index}"] = layer.weights.astype(np.float32)
            arrays[f"bias_{index}"] = layer.bias.astype(np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, layer_sizes=np.array(self.layer_sizes, dtype=np.int64), **arrays)  # type: ignore[arg-type]

    @classmethod
    def load(cls, path: Path) -> HearingNet:
        with np.load(path, allow_pickle=False) as archive:
            net = cls(tuple(int(size) for size in archive["layer_sizes"]))
            for index, layer in enumerate(net.dense):
                layer.weights = np.asarray(archive[f"weights_{index}"], dtype=np.float64)
                layer.bias = np.asarray(archive[f"bias_{index}"], dtype=np.float64)
        return net


@dataclass(frozen=True, slots=True)
class HearingConfig:
    learning_rate: float = 0.1
    batch_size: int = 64
    epochs: int = 30
    seed: int = 2026


def train_hearing_net(
    train_inputs: FloatArray,
    train_targets: FloatArray,
    config: HearingConfig = HearingConfig(),  # noqa: B008
    *,
    validation: tuple[FloatArray, FloatArray] | None = None,
    log: Callable[[str], None] | None = None,
) -> HearingNet:
    """Seeded mini-batch gradient descent. No early stopping, nothing hidden."""

    net = HearingNet(seed=config.seed)
    rng = np.random.default_rng(config.seed + 1)
    count = train_inputs.shape[0]
    started = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        order = rng.permutation(count)
        total = 0.0
        for start in range(0, count, config.batch_size):
            batch = order[start : start + config.batch_size]
            total += (
                net.train_step(
                    train_inputs[batch], train_targets[batch], learning_rate=config.learning_rate
                )
                * batch.size
            )
        if log is not None and (epoch == 1 or epoch % 5 == 0 or epoch == config.epochs):
            line = f"epoch {epoch:3d}  train loss {total / count:.4f}"
            if validation is not None:
                loss = binary_cross_entropy(net.logits(validation[0]), validation[1])
                line += f"  validation loss {loss:.4f}"
            log(f"{line}  ({time.perf_counter() - started:.0f}s)")
    return net
