"""Train the Stage 4 digit classifier, evaluate it once, and optionally record the run.

Usage:
    python scripts/train_mnist.py [--cache .cache/mnist] [--out models] [--record DIR]

``--out`` receives the model archive and the evaluation report. ``--record`` also writes
the full training run (every step, weight snapshots, tracked digits and the mistakes) as
plain JSON for visualisation. The held-out test set is read once, after training.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np

from atlas_model_lab import (
    DigitMLP,
    DigitSplit,
    TrainConfig,
    confusion_matrix,
    fetch_mnist,
    load_mnist_arrays,
    split_digits,
    train_digit_mlp,
)
from atlas_model_lab.mnist import MNIST_LICENCE, MNIST_SHA256, MNIST_URL, PREPROCESSING_VERSION

SNAPSHOT_STEPS = (
    *(0, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 320, 500, 800),
    *(1300, 2000, 3500, 6000, 10000, 14000, 17200),
)
FILTERS_RECORDED = 24
TRACKED_PER_CLASS = 2
MISTAKES_RECORDED = 24


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/mnist"))
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--record", type=Path, default=None)
    args = parser.parse_args()

    archive = fetch_mnist(args.cache)
    train_images, train_labels, test_images, test_labels = load_mnist_arrays(archive)
    config = TrainConfig()
    split = split_digits(train_images, train_labels, test_images, test_labels, seed=config.seed)

    recorder = RunRecorder(split, config) if args.record else None
    model, history = train_digit_mlp(
        split,
        config,
        observer=recorder.on_step if recorder else None,
        on_init=recorder.on_init if recorder else None,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    model_path = args.out / "mnist-mlp.npz"
    model.save(model_path)
    loaded = DigitMLP.load(model_path)  # report what the saved artifact does, not the live object

    validation_loss, validation_accuracy = loaded.evaluate(
        split.validation_inputs, split.validation_labels
    )
    test_probabilities = loaded.probabilities(split.test_inputs)
    test_predictions = np.argmax(test_probabilities, axis=1).astype(np.int64)
    test_accuracy = float(np.mean(test_predictions == split.test_labels))
    test_loss, _ = loaded.evaluate(split.test_inputs, split.test_labels)
    matrix = confusion_matrix(test_predictions, split.test_labels)

    report: dict[str, Any] = {
        "stage": 4,
        "dataset": {
            "name": "MNIST",
            "source": MNIST_URL,
            "sha256": MNIST_SHA256,
            "licence": MNIST_LICENCE,
            "train_images": int(split.train_inputs.shape[0]),
            "validation_images": int(split.validation_inputs.shape[0]),
            "test_images": int(split.test_inputs.shape[0]),
            "split": "seeded permutation of the 60,000 training images; test set untouched",
            "preprocessing": PREPROCESSING_VERSION,
        },
        "model": {
            "layer_sizes": list(config.layer_sizes),
            "activation": "relu",
            "initialisation": f"He normal, seed {config.seed}",
            "parameters": loaded.parameter_count(),
            "artifact": model_path.name,
            "artifact_dtype": "float32",
        },
        "training": {
            "optimiser": "mini-batch gradient descent, no momentum",
            "learning_rate": config.learning_rate,
            "batch_size": config.batch_size,
            "epochs": config.epochs,
            "steps": len(history.step_losses),
            "seed": config.seed,
            "elapsed_seconds": round(history.elapsed_seconds, 1),
            "early_stopping": False,
        },
        "per_epoch": [
            {
                "epoch": index + 1,
                "train_loss": round(history.epoch_train_loss[index], 5),
                "train_accuracy": round(history.epoch_train_accuracy[index], 5),
                "validation_loss": round(history.epoch_validation_loss[index], 5),
                "validation_accuracy": round(history.epoch_validation_accuracy[index], 5),
            }
            for index in range(config.epochs)
        ],
        "final": {
            "validation_loss": round(validation_loss, 5),
            "validation_accuracy": round(validation_accuracy, 5),
            "test_loss": round(test_loss, 5),
            "test_accuracy": round(test_accuracy, 5),
            "test_errors": int(np.sum(test_predictions != split.test_labels)),
            "note": "Validation guided every choice. The test set was evaluated once, after "
            "training.",
        },
        "confusion_matrix": matrix.tolist(),
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    }
    (args.out / "mnist-mlp-evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    print(f"validation accuracy {validation_accuracy:.4f}  test accuracy {test_accuracy:.4f}")
    print(f"test errors {report['final']['test_errors']} of {split.test_labels.shape[0]}")
    print(f"trained in {history.elapsed_seconds:.1f}s")

    if recorder and args.record:
        recorder.write(args.record, report, test_probabilities, test_predictions)
        print(f"training run recorded in {args.record}")


class RunRecorder:
    """Collects the film data while training runs, using only validation digits."""

    def __init__(self, split: DigitSplit, config: TrainConfig) -> None:
        self.split = split
        self.config = config
        self.snapshots: list[dict[str, Any]] = []
        self.step_loss: list[float] = []
        self.step_accuracy: list[float] = []
        # Two validation digits per class, fixed by the split seed.
        chosen: list[int] = []
        for digit in range(10):
            chosen.extend(np.flatnonzero(split.validation_labels == digit)[:TRACKED_PER_CLASS])
        self.tracked = np.array(chosen, dtype=np.int64)
        first_layer = config.layer_sizes[1]
        self.filter_index = np.linspace(0, first_layer - 1, FILTERS_RECORDED).astype(np.int64)
        self._pending = set(SNAPSHOT_STEPS)

    def on_init(self, model: DigitMLP) -> None:
        self._snapshot(model, step=0, epoch=0, loss=None, accuracy=None)

    def on_step(self, step: int, epoch: int, model: DigitMLP, loss: float, accuracy: float) -> None:
        self.step_loss.append(round(loss, 5))
        self.step_accuracy.append(round(accuracy, 5))
        if step in self._pending:
            self._snapshot(model, step=step, epoch=epoch, loss=loss, accuracy=accuracy)

    def _snapshot(
        self, model: DigitMLP, *, step: int, epoch: int, loss: float | None, accuracy: float | None
    ) -> None:
        self._pending.discard(step)
        probabilities = model.probabilities(self.split.validation_inputs[self.tracked])
        validation_loss, validation_accuracy = model.evaluate(
            self.split.validation_inputs, self.split.validation_labels
        )
        self.snapshots.append(
            {
                "step": step,
                "epoch": epoch,
                "batch_loss": None if loss is None else round(loss, 5),
                "batch_accuracy": None if accuracy is None else round(accuracy, 5),
                "validation_loss": round(validation_loss, 5),
                "validation_accuracy": round(validation_accuracy, 5),
                "weight_stats": [
                    {
                        "layer": index,
                        "mean_abs": round(float(np.mean(np.abs(layer.weights))), 5),
                        "std": round(float(np.std(layer.weights)), 5),
                        "max_abs": round(float(np.max(np.abs(layer.weights))), 5),
                    }
                    for index, layer in enumerate(model.dense)
                ],
                "first_layer_filters": np.round(
                    model.dense[0].weights[:, self.filter_index].T, 3
                ).tolist(),
                "tracked_probabilities": np.round(probabilities, 4).tolist(),
                "tracked_predictions": np.argmax(probabilities, axis=1).tolist(),
            }
        )

    def write(
        self,
        directory: Path,
        report: dict[str, Any],
        test_probabilities: np.ndarray[Any, Any],
        test_predictions: np.ndarray[Any, Any],
    ) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.snapshots.sort(key=lambda item: int(item["step"]))
        batches_per_epoch = -(-self.split.train_inputs.shape[0] // self.config.batch_size)

        _dump(
            directory / "training-run.json",
            {
                "about": "Per-step loss and accuracy of one real training run (batch values "
                "measured before each update) plus full-set values per epoch.",
                "config": report["training"],
                "model": report["model"],
                "dataset": report["dataset"],
                "steps_per_epoch": batches_per_epoch,
                "step_loss": self.step_loss,
                "step_accuracy": self.step_accuracy,
                "per_epoch": report["per_epoch"],
            },
        )
        _dump(
            directory / "weight-snapshots.json",
            {
                "about": "Snapshots during training. first_layer_filters holds "
                f"{FILTERS_RECORDED} of the {self.config.layer_sizes[1]} first-layer neurons "
                "(indices in filter_index), each as 784 weights in 28 x 28 row-major order. "
                "tracked_probabilities rows follow sample-digits.json.",
                "filter_index": self.filter_index.tolist(),
                "snapshots": self.snapshots,
            },
        )
        _dump(
            directory / "sample-digits.json",
            {
                "about": "Validation digits tracked through training. Pixels are 0 to 255, "
                "784 values in 28 x 28 row-major order.",
                "digits": [
                    {
                        "id": index,
                        "label": int(self.split.validation_labels[position]),
                        "pixels": self.split.validation_raw[position].tolist(),
                    }
                    for index, position in enumerate(self.tracked)
                ],
            },
        )

        wrong = np.flatnonzero(test_predictions != self.split.test_labels)
        confidence = test_probabilities[wrong, test_predictions[wrong]]
        worst = wrong[np.argsort(-confidence)][:MISTAKES_RECORDED]
        _dump(
            directory / "mistakes.json",
            {
                "about": "The test digits the final network got wrong with the most confidence, "
                f"{MISTAKES_RECORDED} of {len(wrong)} errors. Pixels are 0 to 255.",
                "total_errors": int(len(wrong)),
                "mistakes": [
                    {
                        "test_index": int(position),
                        "label": int(self.split.test_labels[position]),
                        "predicted": int(test_predictions[position]),
                        "probabilities": np.round(test_probabilities[position], 4).tolist(),
                        "pixels": self.split.test_raw[position].tolist(),
                    }
                    for position in worst
                ],
            },
        )
        _dump(
            directory / "final-evaluation.json",
            {
                "final": report["final"],
                "confusion_matrix": report["confusion_matrix"],
                "per_epoch": report["per_epoch"],
            },
        )


def _dump(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
