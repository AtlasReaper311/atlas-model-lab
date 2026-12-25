"""Build the self-contained digit demo page.

Usage:
    python web/build.py [--check]

Writes web/dist/index.html with the trained weights embedded (one HTML file, no network use).
With --check it also writes web/dist/weights.f32 and web/dist/check.json, a few hundred real
test digits with the Python network's logits, so web/test/engine.test.cjs can prove the
JavaScript engine computes the same numbers.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from atlas_model_lab import DigitMLP, fetch_mnist, load_mnist_arrays, preprocess

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
DIST = WEB / "dist"


def weight_block(model: DigitMLP) -> bytes:
    parts: list[np.ndarray] = []
    for layer in model.dense:
        parts.append(layer.weights.astype("<f4").ravel())
        parts.append(layer.bias.astype("<f4").ravel())
    return np.concatenate(parts).tobytes()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    model = DigitMLP.load(ROOT / "models" / "mnist-mlp.npz")
    report = json.loads((ROOT / "models" / "mnist-mlp-evaluation.json").read_text("utf-8"))
    block = weight_block(model)

    meta = {
        "layers": list(model.layer_sizes),
        "parameters": model.parameter_count(),
        "test_accuracy": report["final"]["test_accuracy"],
        "test_images": report["dataset"]["test_images"],
        "epochs": report["training"]["epochs"],
    }
    template = (WEB / "index.template.html").read_text("utf-8")
    page = (
        template.replace("/*__ENGINE__*/", (WEB / "engine.js").read_text("utf-8"))
        .replace("__META__", json.dumps(meta))
        .replace("__WEIGHTS__", base64.b64encode(block).decode("ascii"))
    )
    DIST.mkdir(exist_ok=True)
    (DIST / "index.html").write_text(page, encoding="utf-8")
    print(f"wrote {DIST / 'index.html'} ({len(page) / 1024:.0f} KB)")

    if args.check:
        (DIST / "weights.f32").write_bytes(block)
        archive = fetch_mnist(ROOT / ".cache" / "mnist")
        _, _, test_images, test_labels = load_mnist_arrays(archive)
        pick = np.arange(0, 10000, 25)  # 400 digits spread over the test set
        inputs = preprocess(test_images[pick])
        logits = model.logits(inputs)
        payload = {
            "labels": test_labels[pick].tolist(),
            "pixels": (inputs * 255).round().astype(int).tolist(),
            "logits": logits.tolist(),
        }
        (DIST / "check.json").write_text(json.dumps(payload), encoding="utf-8")
        print(f"wrote check data for {len(pick)} digits")


if __name__ == "__main__":
    main()
