"""Classify handwritten digits with the saved Stage 4 network.

Downloads MNIST on first use (checksum-verified, about 11 MB, not committed), loads
``models/mnist-mlp.npz`` and classifies test digits the network never trained on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from atlas_model_lab import DigitMLP, fetch_mnist, load_mnist_arrays, preprocess

ROOT = Path(__file__).resolve().parent.parent
SHADES = " .:-=+*#%@"


def ascii_digit(pixels: np.ndarray) -> str:
    rows = pixels.reshape(28, 28)
    return "\n".join("".join(SHADES[int(value) * 9 // 255] for value in row) for row in rows)


def main() -> None:
    archive = fetch_mnist(ROOT / ".cache" / "mnist")
    _, _, test_images, test_labels = load_mnist_arrays(archive)
    model = DigitMLP.load(ROOT / "models" / "mnist-mlp.npz")

    inputs = preprocess(test_images)
    probabilities = model.probabilities(inputs)
    predictions = np.argmax(probabilities, axis=1)

    print("ATLAS MODEL LAB // 04 HANDWRITTEN DIGITS")
    print()
    print(f"network:  {' -> '.join(str(size) for size in model.layer_sizes)}")
    accuracy = np.mean(predictions == test_labels)
    print(f"accuracy: {accuracy:.2%} on {len(test_labels)} unseen digits")
    print()
    for index in range(3):
        guess = int(predictions[index])
        print(ascii_digit(test_images[index]))
        print(
            f"label {test_labels[index]}  guess {guess}  "
            f"confidence {probabilities[index, guess]:.1%}\n"
        )


if __name__ == "__main__":
    main()
