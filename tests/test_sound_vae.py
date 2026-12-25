from __future__ import annotations

from pathlib import Path

import numpy as np

from atlas_model_lab.gradient_check import finite_difference_gradient
from atlas_model_lab.sounds.vae import Adam, DrumVAE, VAEConfig


def small_model() -> DrumVAE:
    config = VAEConfig(
        features=14,
        latent=3,
        encoder_hidden=(9,),
        decoder_hidden=(8,),
        beta=1.5,
        tone_features=5,
        tone_weight=2.0,
        air_weight=0.5,
    )
    return DrumVAE(config, seed=3)


def test_gradients_match_finite_differences() -> None:
    model = small_model()
    rng = np.random.default_rng(1)
    features = rng.normal(size=(6, 14))
    classes = rng.integers(0, 3, size=6)
    noise = rng.normal(size=(6, 3))
    model.feature_mean = rng.normal(size=14) * 0.1
    mask = rng.uniform(0.0, 1.0, size=features.shape)

    def loss() -> float:
        return model.loss_and_gradients(features, classes, noise, mask)[0]

    _, _, _, gradients = model.loss_and_gradients(features, classes, noise, mask)
    for layer, (weight_gradient, bias_gradient) in zip(model.layers(), gradients, strict=True):
        numeric_weights = finite_difference_gradient(layer.weights, loss, epsilon=1e-6)
        numeric_bias = finite_difference_gradient(layer.bias, loss, epsilon=1e-6)
        np.testing.assert_allclose(weight_gradient, numeric_weights, rtol=1e-3, atol=2e-5)
        np.testing.assert_allclose(bias_gradient, numeric_bias, rtol=1e-3, atol=2e-5)


def test_training_lowers_the_loss() -> None:
    model = small_model()
    rng = np.random.default_rng(2)
    features = np.tile(rng.normal(size=(1, 14)), (32, 1)) + rng.normal(size=(32, 14)) * 0.05
    classes = np.zeros(32, dtype=np.int64)
    optimiser = Adam(learning_rate=5e-3)
    first = model.train_step(features, classes, rng.normal(size=(32, 3)), optimiser)[0]
    for _ in range(300):
        last = model.train_step(features, classes, rng.normal(size=(32, 3)), optimiser)[0]
    assert last < first * 0.5


def test_save_and_load_give_the_same_sounds(tmp_path: Path) -> None:
    model = small_model()
    model.feature_mean = np.arange(14, dtype=np.float64) * 0.01
    path = tmp_path / "model.npz"
    model.save(path, extra_values=np.ones(2, dtype=np.float32))
    loaded = DrumVAE.load(path)
    code = np.random.default_rng(4).normal(size=(2, 3))
    family = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(model.decode(code, family), loaded.decode(code, family), atol=1e-5)
    assert loaded.config.latent == 3 and loaded.config.decoder_hidden == (8,)
