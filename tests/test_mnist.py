from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from atlas_model_lab import (
    DigitMLP,
    TrainConfig,
    confusion_matrix,
    finite_difference_gradient,
    load_mnist_arrays,
    preprocess,
    softmax_cross_entropy,
    split_digits,
    train_digit_mlp,
)
from atlas_model_lab.mnist import FEATURES, MNIST_SHA256, fetch_mnist

ROOT = Path(__file__).resolve().parent.parent
CACHED_MNIST = ROOT / ".cache" / "mnist" / "mnist.npz"


def synthetic_digits(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Ten separable 28 x 28 patterns (one bright row band each) with noise."""

    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 10, size=count).astype(np.int64)
    images = rng.integers(0, 40, size=(count, 28, 28)).astype(np.uint8)
    for index, label in enumerate(labels):
        images[index, 2 * label + 2 : 2 * label + 4, :] = 230
    return images, labels


def test_preprocess_scales_and_flattens() -> None:
    images = np.full((3, 28, 28), 255, dtype=np.uint8)
    images[0, 0, 0] = 0

    values = preprocess(images)

    assert values.shape == (3, FEATURES)
    assert values.dtype == np.float64
    assert values[0, 0] == 0.0
    assert values.max() == 1.0
    with pytest.raises(ValueError, match="shape"):
        preprocess(np.zeros((3, 10, 10), dtype=np.uint8))


def test_split_is_seeded_disjoint_and_leaves_the_test_set_alone() -> None:
    images, labels = synthetic_digits(300, seed=1)
    test_images, test_labels = synthetic_digits(40, seed=2)

    first = split_digits(images, labels, test_images, test_labels, seed=7, validation_size=60)
    second = split_digits(images, labels, test_images, test_labels, seed=7, validation_size=60)
    other = split_digits(images, labels, test_images, test_labels, seed=8, validation_size=60)

    assert first.train_inputs.shape == (240, FEATURES)
    assert first.validation_inputs.shape == (60, FEATURES)
    np.testing.assert_array_equal(first.validation_raw, second.validation_raw)
    assert not np.array_equal(first.validation_raw, other.validation_raw)
    np.testing.assert_array_equal(first.test_inputs, preprocess(test_images))
    np.testing.assert_array_equal(first.test_labels, test_labels)
    train_rows = {row.tobytes() for row in first.train_raw}
    assert not any(row.tobytes() in train_rows for row in first.validation_raw)
    with pytest.raises(ValueError, match="validation_size"):
        split_digits(images, labels, test_images, test_labels, seed=1, validation_size=300)


@pytest.mark.parametrize("layer_index", [0, 1, 2])
@pytest.mark.parametrize("kind", ["weights", "bias"])
def test_backward_pass_matches_finite_differences(layer_index: int, kind: str) -> None:
    rng = np.random.default_rng(3)
    inputs = rng.normal(size=(5, 6))
    labels = np.array([0, 1, 2, 1, 0], dtype=np.int64)
    model = DigitMLP((6, 5, 4, 3), seed=11)
    parameter = getattr(model.dense[layer_index], kind)

    numerical = finite_difference_gradient(
        parameter, lambda: softmax_cross_entropy(model.logits(inputs), labels)
    )
    before = parameter.copy()
    model.train_step(inputs, labels, learning_rate=1.0)
    analytical = before - getattr(model.dense[layer_index], kind)  # one step at rate 1.0

    np.testing.assert_allclose(analytical, numerical, atol=1e-6)


def test_initialisation_is_deterministic_and_seed_dependent() -> None:
    first = DigitMLP(seed=5)
    second = DigitMLP(seed=5)
    other = DigitMLP(seed=6)

    np.testing.assert_array_equal(first.dense[0].weights, second.dense[0].weights)
    assert not np.array_equal(first.dense[0].weights, other.dense[0].weights)
    assert first.parameter_count() == 109386


def test_forward_trace_exposes_every_layer() -> None:
    model = DigitMLP(seed=1)
    trace = model.forward_trace(np.zeros((2, FEATURES)))

    assert [values.shape for values in trace] == [(2, 784), (2, 128), (2, 64), (2, 10)]
    assert np.all(trace[1] >= 0.0)
    assert np.all(trace[2] >= 0.0)


def test_training_on_separable_patterns_learns_and_is_repeatable() -> None:
    images, labels = synthetic_digits(600, seed=4)
    test_images, test_labels = synthetic_digits(100, seed=5)
    split = split_digits(images, labels, test_images, test_labels, seed=9, validation_size=100)
    config = TrainConfig(layer_sizes=(784, 16, 10), learning_rate=0.1, batch_size=50, epochs=4)

    seen: list[int] = []
    model, history = train_digit_mlp(
        split, config, observer=lambda step, *_: seen.append(step), on_init=lambda _m: None
    )
    again, _ = train_digit_mlp(split, config)

    assert history.epoch_validation_loss[-1] < history.epoch_validation_loss[0]
    assert history.epoch_validation_accuracy[-1] > 0.9
    assert len(history.step_losses) == 4 * (500 // 50) == len(seen)
    assert seen[0] == 1
    np.testing.assert_array_equal(model.dense[0].weights, again.dense[0].weights)


def test_saved_model_round_trips_to_the_same_predictions(tmp_path: Path) -> None:
    model = DigitMLP((784, 8, 10), seed=2)
    inputs = np.random.default_rng(1).random((20, FEATURES))
    path = tmp_path / "model.npz"

    model.save(path)
    loaded = DigitMLP.load(path)

    assert loaded.layer_sizes == model.layer_sizes
    np.testing.assert_array_equal(loaded.predict(inputs), model.predict(inputs))


def test_confusion_matrix_counts_by_true_row_and_predicted_column() -> None:
    labels = np.array([0, 0, 1, 2], dtype=np.int64)
    predictions = np.array([0, 1, 1, 2], dtype=np.int64)

    matrix = confusion_matrix(predictions, labels)

    assert matrix.shape == (10, 10)
    assert matrix[0, 0] == 1
    assert matrix[0, 1] == 1
    assert matrix.sum() == 4


def test_dataset_checksum_is_enforced(tmp_path: Path) -> None:
    fake = tmp_path / "mnist.npz"
    fake.write_bytes(b"not the dataset")

    with pytest.raises(ValueError, match="checksum mismatch"):
        load_mnist_arrays(fake)
    assert hashlib.sha256(b"not the dataset").hexdigest() != MNIST_SHA256
    with pytest.raises(ValueError, match="https"):
        fetch_mnist(tmp_path / "cache", url="http://example.invalid/mnist.npz")


@pytest.mark.skipif(not CACHED_MNIST.exists(), reason="MNIST not downloaded")
def test_committed_model_reproduces_its_reported_test_accuracy() -> None:
    import json

    report = json.loads((ROOT / "models" / "mnist-mlp-evaluation.json").read_text("utf-8"))
    _, _, test_images, test_labels = load_mnist_arrays(CACHED_MNIST)
    model = DigitMLP.load(ROOT / "models" / "mnist-mlp.npz")

    accuracy = float(np.mean(model.predict(preprocess(test_images)) == test_labels))

    assert accuracy == pytest.approx(report["final"]["test_accuracy"], abs=1e-5)
    assert accuracy > 0.97
