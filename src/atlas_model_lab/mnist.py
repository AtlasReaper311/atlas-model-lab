"""Stage 4: a NumPy multilayer perceptron for handwritten digits (MNIST).

The network is built from the Stage 2 primitives (``Dense``, ``ReLU`` and the
softmax cross-entropy loss) with manual backward passes. Nothing here uses a
machine-learning framework.

Data policy:

* The dataset is downloaded on demand, never committed, and checked against a
  pinned SHA-256 before it is read.
* The 60,000 training images are split once, by a seeded permutation, into
  training and validation sets. The 10,000 test images are only touched once, by
  the final evaluation, after every choice has been made.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from atlas_model_lab.layers import Dense, FloatArray, ReLU, softmax
from atlas_model_lab.losses import softmax_cross_entropy, softmax_cross_entropy_backward

IntArray = npt.NDArray[np.int64]
ByteArray = npt.NDArray[np.uint8]

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
MNIST_LICENCE = "MNIST, Yann LeCun and Corinna Cortes, CC BY-SA 3.0"
PREPROCESSING_VERSION = "pixels/255 float64, row-major 784 features, v1"

IMAGE_SIDE = 28
FEATURES = IMAGE_SIDE * IMAGE_SIDE
CLASSES = 10
DEFAULT_LAYER_SIZES = (FEATURES, 128, 64, CLASSES)


def fetch_mnist(cache_dir: Path, *, url: str = MNIST_URL, sha256: str = MNIST_SHA256) -> Path:
    """Return the path of a verified MNIST archive, downloading it if absent."""

    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / "mnist.npz"
    if target.exists() and _sha256(target) == sha256:
        return target

    if not url.startswith("https://"):
        raise ValueError("MNIST must be fetched over https")
    descriptor, temporary_name = tempfile.mkstemp(dir=cache_dir, suffix=".part")
    temporary = Path(temporary_name)
    try:
        with (
            os.fdopen(descriptor, "wb") as handle,
            urllib.request.urlopen(url, timeout=120) as response,  # noqa: S310
        ):
            while chunk := response.read(1 << 20):
                handle.write(chunk)
        digest = _sha256(temporary)
        if digest != sha256:
            raise ValueError(f"MNIST checksum mismatch: expected {sha256}, got {digest}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def load_mnist_arrays(
    path: Path, *, sha256: str = MNIST_SHA256
) -> tuple[ByteArray, IntArray, ByteArray, IntArray]:
    """Load raw uint8 images and integer labels after verifying the archive checksum."""

    digest = _sha256(path)
    if digest != sha256:
        raise ValueError(f"MNIST checksum mismatch: expected {sha256}, got {digest}")
    with np.load(path, allow_pickle=False) as archive:
        train_images = np.asarray(archive["x_train"], dtype=np.uint8)
        train_labels = np.asarray(archive["y_train"], dtype=np.int64)
        test_images = np.asarray(archive["x_test"], dtype=np.uint8)
        test_labels = np.asarray(archive["y_test"], dtype=np.int64)
    return train_images, train_labels, test_images, test_labels


def preprocess(images: ByteArray) -> FloatArray:
    """Scale ``(n, 28, 28)`` uint8 images to ``(n, 784)`` float64 values in [0, 1]."""

    array = np.asarray(images)
    if array.ndim == 2 and array.shape[1] == FEATURES:
        flat = array
    elif array.ndim == 3 and array.shape[1:] == (IMAGE_SIDE, IMAGE_SIDE):
        flat = array.reshape(array.shape[0], FEATURES)
    else:
        raise ValueError(f"images must have shape (n, 28, 28) or (n, 784), got {array.shape}")
    return flat.astype(np.float64) / 255.0


@dataclass(frozen=True, slots=True)
class DigitSplit:
    """Train, validation and test partitions of preprocessed digits."""

    train_inputs: FloatArray
    train_labels: IntArray
    validation_inputs: FloatArray
    validation_labels: IntArray
    test_inputs: FloatArray
    test_labels: IntArray
    train_raw: ByteArray
    validation_raw: ByteArray
    test_raw: ByteArray


def split_digits(
    train_images: ByteArray,
    train_labels: IntArray,
    test_images: ByteArray,
    test_labels: IntArray,
    *,
    seed: int,
    validation_size: int = 5000,
) -> DigitSplit:
    """Split the training set by a seeded permutation; leave the test set untouched."""

    count = train_images.shape[0]
    if not 0 < validation_size < count:
        raise ValueError("validation_size must be between 1 and the training set size")
    order = np.random.default_rng(seed).permutation(count)
    validation_index = np.sort(order[:validation_size])
    train_index = np.sort(order[validation_size:])
    return DigitSplit(
        train_inputs=preprocess(train_images[train_index]),
        train_labels=train_labels[train_index],
        validation_inputs=preprocess(train_images[validation_index]),
        validation_labels=train_labels[validation_index],
        test_inputs=preprocess(test_images),
        test_labels=test_labels,
        train_raw=train_images[train_index].reshape(-1, FEATURES),
        validation_raw=train_images[validation_index].reshape(-1, FEATURES),
        test_raw=test_images.reshape(-1, FEATURES),
    )


class DigitMLP:
    """A fully connected ReLU network ending in ten class logits."""

    def __init__(self, layer_sizes: Sequence[int] = DEFAULT_LAYER_SIZES, *, seed: int = 0) -> None:
        sizes = tuple(layer_sizes)
        if len(sizes) < 2 or any(
            isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in sizes
        ):
            raise ValueError("layer_sizes must hold at least two positive integers")
        self.layer_sizes = sizes
        rng = np.random.default_rng(seed)
        self.dense: list[Dense] = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True):
            # He initialisation: variance 2 / fan_in suits ReLU layers.
            weights = rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
            self.dense.append(Dense(fan_in, fan_out, weights=weights))
        self.activations = [ReLU() for _ in self.dense[:-1]]

    def forward_trace(self, inputs: FloatArray) -> list[FloatArray]:
        """Return every layer's values: the input, each post-ReLU layer, then the logits."""

        trace = [np.asarray(inputs, dtype=np.float64)]
        values = trace[0]
        for index, layer in enumerate(self.dense):
            values = layer.forward(values)
            if index < len(self.activations):
                values = self.activations[index].forward(values)
            trace.append(values)
        return trace

    def logits(self, inputs: FloatArray) -> FloatArray:
        return self.forward_trace(inputs)[-1]

    def probabilities(self, inputs: FloatArray) -> FloatArray:
        return softmax(self.logits(inputs))

    def predict(self, inputs: FloatArray) -> IntArray:
        return np.argmax(self.logits(inputs), axis=1).astype(np.int64, copy=False)

    def evaluate(self, inputs: FloatArray, targets: npt.ArrayLike) -> tuple[float, float]:
        """Return mean cross-entropy and accuracy, in batches to bound memory."""

        labels = np.asarray(targets, dtype=np.int64)
        total_loss = 0.0
        correct = 0
        for start in range(0, inputs.shape[0], 2048):
            chunk = inputs[start : start + 2048]
            chunk_labels = labels[start : start + 2048]
            logits = self.logits(chunk)
            total_loss += softmax_cross_entropy(logits, chunk_labels) * chunk.shape[0]
            correct += int(np.sum(np.argmax(logits, axis=1) == chunk_labels))
        return total_loss / inputs.shape[0], correct / inputs.shape[0]

    def train_step(
        self, inputs: FloatArray, targets: npt.ArrayLike, *, learning_rate: float
    ) -> tuple[float, float]:
        """Run one mini-batch gradient-descent update.

        Returns the batch loss and batch accuracy measured before the update.
        """

        if not np.isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("learning_rate must be a finite positive number")
        labels = np.asarray(targets, dtype=np.int64)
        logits = self.logits(inputs)
        loss = softmax_cross_entropy(logits, labels)
        accuracy = float(np.mean(np.argmax(logits, axis=1) == labels))

        gradient = softmax_cross_entropy_backward(logits, labels)
        for index in range(len(self.dense) - 1, -1, -1):
            gradient, weight_gradient, bias_gradient = self.dense[index].backward(gradient)
            if index > 0:
                gradient = self.activations[index - 1].backward(gradient)
            self.dense[index].weights -= learning_rate * weight_gradient
            self.dense[index].bias -= learning_rate * bias_gradient
        return loss, accuracy

    def parameter_count(self) -> int:
        return sum(layer.weights.size + layer.bias.size for layer in self.dense)

    def save(self, path: Path) -> None:
        """Write the parameters as a float32 ``.npz`` archive."""

        arrays: dict[str, Any] = {}
        for index, layer in enumerate(self.dense):
            arrays[f"weights_{index}"] = layer.weights.astype(np.float32)
            arrays[f"bias_{index}"] = layer.bias.astype(np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, layer_sizes=np.array(self.layer_sizes, dtype=np.int64), **arrays)

    @classmethod
    def load(cls, path: Path) -> DigitMLP:
        """Load an archive written by :meth:`save`."""

        with np.load(path, allow_pickle=False) as archive:
            sizes = tuple(int(size) for size in archive["layer_sizes"])
            model = cls(sizes)
            for index, layer in enumerate(model.dense):
                layer.weights = np.asarray(archive[f"weights_{index}"], dtype=np.float64)
                layer.bias = np.asarray(archive[f"bias_{index}"], dtype=np.float64)
        return model


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Everything that determines a training run."""

    layer_sizes: tuple[int, ...] = DEFAULT_LAYER_SIZES
    learning_rate: float = 0.1
    batch_size: int = 64
    epochs: int = 20
    seed: int = 2026


@dataclass(frozen=True, slots=True)
class DigitTrainingHistory:
    """Measurements from one run: per-step batch values and per-epoch full-set values."""

    step_losses: tuple[float, ...]
    step_accuracies: tuple[float, ...]
    epoch_train_loss: tuple[float, ...]
    epoch_train_accuracy: tuple[float, ...]
    epoch_validation_loss: tuple[float, ...]
    epoch_validation_accuracy: tuple[float, ...]
    elapsed_seconds: float


StepObserver = Callable[[int, int, DigitMLP, float, float], None]


def train_digit_mlp(
    split: DigitSplit,
    config: TrainConfig = TrainConfig(),  # noqa: B008
    *,
    observer: StepObserver | None = None,
    on_init: Callable[[DigitMLP], None] | None = None,
) -> tuple[DigitMLP, DigitTrainingHistory]:
    """Train with seeded mini-batch gradient descent and no early stopping.

    ``observer(step, epoch, model, batch_loss, batch_accuracy)`` is called after
    every update, with ``step`` counting from 1. ``on_init(model)`` is called once
    with the untrained model, which is step 0.
    """

    if config.batch_size <= 0 or config.epochs <= 0:
        raise ValueError("batch_size and epochs must be positive")
    model = DigitMLP(config.layer_sizes, seed=config.seed)
    rng = np.random.default_rng(config.seed + 1)
    count = split.train_inputs.shape[0]
    if on_init is not None:
        on_init(model)

    step_losses: list[float] = []
    step_accuracies: list[float] = []
    epoch_metrics: list[tuple[float, float, float, float]] = []
    started = time.perf_counter()
    step = 0
    for epoch in range(1, config.epochs + 1):
        order = rng.permutation(count)
        for start in range(0, count, config.batch_size):
            batch = order[start : start + config.batch_size]
            loss, accuracy = model.train_step(
                split.train_inputs[batch],
                split.train_labels[batch],
                learning_rate=config.learning_rate,
            )
            step += 1
            step_losses.append(loss)
            step_accuracies.append(accuracy)
            if observer is not None:
                observer(step, epoch, model, loss, accuracy)
        train_loss, train_accuracy = model.evaluate(split.train_inputs, split.train_labels)
        validation_loss, validation_accuracy = model.evaluate(
            split.validation_inputs, split.validation_labels
        )
        epoch_metrics.append((train_loss, train_accuracy, validation_loss, validation_accuracy))
    elapsed = time.perf_counter() - started

    history = DigitTrainingHistory(
        step_losses=tuple(step_losses),
        step_accuracies=tuple(step_accuracies),
        epoch_train_loss=tuple(m[0] for m in epoch_metrics),
        epoch_train_accuracy=tuple(m[1] for m in epoch_metrics),
        epoch_validation_loss=tuple(m[2] for m in epoch_metrics),
        epoch_validation_accuracy=tuple(m[3] for m in epoch_metrics),
        elapsed_seconds=elapsed,
    )
    return model, history


def confusion_matrix(predictions: IntArray, labels: IntArray) -> IntArray:
    """Return a 10 x 10 matrix whose rows are true digits and columns are predictions."""

    matrix = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()
