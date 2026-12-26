"""A conditional variational autoencoder for drum hits, with every gradient written by hand.

An autoencoder squeezes a sound down to a few numbers (the *code*) and rebuilds it. A
*variational* one is trained so that nearby codes make similar sounds and every code makes
a plausible sound. That is the trick this project needs: once trained, any point in the
space is a new drum, and sliding between two points slides between two sounds.

The decoder is also told which family to make (kick, snare or hat), so one code can mean
"longer" or "brighter" in each family.

Loss for one sound: ``squared error + beta * KL``. The KL term pulls codes toward a unit
Gaussian (that is what makes random codes usable); ``beta`` trades faithfulness for
smoothness. The reparameterisation trick ``z = mu + sigma * eps`` keeps the sampling step
differentiable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from atlas_model_lab.layers import Dense, ReLU

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class VAEConfig:
    features: int
    classes: int = 3
    latent: int = 10
    encoder_hidden: tuple[int, ...] = (256, 128)
    decoder_hidden: tuple[int, ...] = (128, 256)
    beta: float = 2.0
    tone_features: int = 64
    tone_weight: float = 10.0
    air_weight: float = 1.0


@dataclass(slots=True)
class Adam:
    """Adam with bias correction. One moment pair per parameter array."""

    learning_rate: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    step_count: int = 0
    first: dict[int, FloatArray] = field(default_factory=dict)
    second: dict[int, FloatArray] = field(default_factory=dict)

    def begin(self) -> None:
        self.step_count += 1

    def update(self, parameter: FloatArray, gradient: FloatArray) -> None:
        key = id(parameter)
        first = self.first.setdefault(key, np.zeros_like(parameter))
        second = self.second.setdefault(key, np.zeros_like(parameter))
        first *= self.beta1
        first += (1.0 - self.beta1) * gradient
        second *= self.beta2
        second += (1.0 - self.beta2) * gradient**2
        corrected_first = first / (1.0 - self.beta1**self.step_count)
        corrected_second = second / (1.0 - self.beta2**self.step_count)
        parameter -= (
            self.learning_rate * corrected_first / (np.sqrt(corrected_second) + self.epsilon)
        )


class DrumVAE:
    """Encoder (features and family to code) and decoder (code and family to features)."""

    def __init__(self, config: VAEConfig, *, seed: int = 0) -> None:
        self.config = config
        rng = np.random.default_rng(seed)
        enc_sizes = (config.features + config.classes, *config.encoder_hidden)
        dec_sizes = (config.latent + config.classes, *config.decoder_hidden)
        self.encoder = [
            _dense(rng, a, b) for a, b in zip(enc_sizes[:-1], enc_sizes[1:], strict=True)
        ]
        self.encoder.append(_dense(rng, enc_sizes[-1], 2 * config.latent, scale=0.1))
        self.decoder = [
            _dense(rng, a, b) for a, b in zip(dec_sizes[:-1], dec_sizes[1:], strict=True)
        ]
        self.decoder.append(_dense(rng, dec_sizes[-1], config.features, scale=0.1))
        self._enc_act = [ReLU() for _ in self.encoder[:-1]]
        self._dec_act = [ReLU() for _ in self.decoder[:-1]]
        self.feature_mean: FloatArray = np.zeros(config.features)

    # -- forward ---------------------------------------------------------------------------

    def encode(self, features: FloatArray, classes: IntArray) -> tuple[FloatArray, FloatArray]:
        """Return the mean and log-variance of the code for each sound."""

        values = np.concatenate([features - self.feature_mean, self._one_hot(classes)], axis=1)
        for index, layer in enumerate(self.encoder):
            values = layer.forward(values)
            if index < len(self._enc_act):
                values = self._enc_act[index].forward(values)
        latent = self.config.latent
        return values[:, :latent], np.clip(values[:, latent:], -8.0, 4.0)

    def decode(self, code: FloatArray, family: FloatArray) -> FloatArray:
        """Return features for each code. ``family`` holds family weights (n, 3), e.g. one-hot."""

        values = np.concatenate([code, family], axis=1)
        for index, layer in enumerate(self.decoder):
            values = layer.forward(values)
            if index < len(self._dec_act):
                values = self._dec_act[index].forward(values)
        return np.asarray(values + self.feature_mean, dtype=np.float64)

    def _one_hot(self, classes: IntArray) -> FloatArray:
        out = np.zeros((classes.size, self.config.classes))
        out[np.arange(classes.size), classes] = 1.0
        return out

    # -- training --------------------------------------------------------------------------

    def loss_and_gradients(
        self,
        features: FloatArray,
        classes: IntArray,
        noise: FloatArray,
        mask: FloatArray | None = None,
    ) -> tuple[float, float, float, list[tuple[FloatArray, FloatArray]]]:
        """Run forward and backward. Returns total loss, recon, KL, and per-layer gradients.

        ``noise`` is the standard-normal draw for the reparameterisation (passed in so a test
        can hold it fixed). ``mask`` (same shape as ``features``) scales how much each number
        counts, for example to ignore the pitch of a sound that has no tone. Gradients are ordered
        encoder layers then decoder layers, each a ``(weight_gradient, bias_gradient)`` pair.
        """

        cfg = self.config
        batch = features.shape[0]
        mean, log_var = self.encode(features, classes)
        sigma = np.exp(0.5 * log_var)
        code = mean + sigma * noise
        reconstruction = self.decode(code, self._one_hot(classes))

        weights = np.concatenate(
            [
                np.full(cfg.tone_features, cfg.tone_weight),
                np.full(cfg.features - cfg.tone_features, cfg.air_weight),
            ]
        )
        if mask is not None:
            weights = weights * mask
        difference = reconstruction - features
        recon = float(np.sum(weights * difference**2) / batch)
        kl = float(np.sum(0.5 * (mean**2 + np.exp(log_var) - 1.0 - log_var)) / batch)
        total = recon + cfg.beta * kl

        # decoder backward
        grad = 2.0 * weights * difference / batch
        decoder_grads: list[tuple[FloatArray, FloatArray]] = [(np.zeros(0), np.zeros(0))] * len(
            self.decoder
        )
        for index in range(len(self.decoder) - 1, -1, -1):
            grad, weight_grad, bias_grad = self.decoder[index].backward(grad)
            decoder_grads[index] = (weight_grad, bias_grad)
            if index > 0:
                grad = self._dec_act[index - 1].backward(grad)
        code_grad = grad[:, : cfg.latent]

        # reparameterisation and KL
        mean_grad = code_grad + cfg.beta * mean / batch
        log_var_grad = (
            code_grad * noise * 0.5 * sigma + cfg.beta * 0.5 * (np.exp(log_var) - 1.0) / batch
        )
        grad = np.concatenate([mean_grad, log_var_grad], axis=1)
        encoder_grads: list[tuple[FloatArray, FloatArray]] = [(np.zeros(0), np.zeros(0))] * len(
            self.encoder
        )
        for index in range(len(self.encoder) - 1, -1, -1):
            grad, weight_grad, bias_grad = self.encoder[index].backward(grad)
            encoder_grads[index] = (weight_grad, bias_grad)
            if index > 0:
                grad = self._enc_act[index - 1].backward(grad)
        return total, recon, kl, encoder_grads + decoder_grads

    def layers(self) -> list[Dense]:
        return [*self.encoder, *self.decoder]

    def train_step(
        self,
        features: FloatArray,
        classes: IntArray,
        noise: FloatArray,
        optimiser: Adam,
        mask: FloatArray | None = None,
    ) -> tuple[float, float, float]:
        total, recon, kl, gradients = self.loss_and_gradients(features, classes, noise, mask)
        optimiser.begin()
        for layer, (weight_grad, bias_grad) in zip(self.layers(), gradients, strict=True):
            optimiser.update(layer.weights, weight_grad)
            optimiser.update(layer.bias, bias_grad)
        return total, recon, kl

    def parameter_count(self) -> int:
        return sum(layer.weights.size + layer.bias.size for layer in self.layers())

    # -- saving ----------------------------------------------------------------------------

    def save(self, path: Path, **extra: Any) -> None:
        arrays: dict[str, Any] = {"feature_mean": self.feature_mean.astype(np.float32)}
        for index, layer in enumerate(self.layers()):
            arrays[f"weights_{index}"] = layer.weights.astype(np.float32)
            arrays[f"bias_{index}"] = layer.bias.astype(np.float32)
        arrays.update(extra)
        arrays["config"] = np.array(
            [
                self.config.features,
                self.config.classes,
                self.config.latent,
                self.config.tone_features,
                len(self.config.encoder_hidden),
                len(self.config.decoder_hidden),
                *self.config.encoder_hidden,
                *self.config.decoder_hidden,
            ],
            dtype=np.int64,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> DrumVAE:
        with np.load(path, allow_pickle=False) as archive:
            raw = [int(value) for value in archive["config"]]
            n_enc, n_dec = raw[4], raw[5]
            config = VAEConfig(
                features=raw[0],
                classes=raw[1],
                latent=raw[2],
                tone_features=raw[3],
                encoder_hidden=tuple(raw[6 : 6 + n_enc]),
                decoder_hidden=tuple(raw[6 + n_enc : 6 + n_enc + n_dec]),
            )
            model = cls(config)
            model.feature_mean = np.asarray(archive["feature_mean"], dtype=np.float64)
            for index, layer in enumerate(model.layers()):
                layer.weights = np.asarray(archive[f"weights_{index}"], dtype=np.float64)
                layer.bias = np.asarray(archive[f"bias_{index}"], dtype=np.float64)
        return model


def _dense(rng: np.random.Generator, fan_in: int, fan_out: int, scale: float = 1.0) -> Dense:
    weights = rng.normal(0.0, scale * np.sqrt(2.0 / fan_in), size=(fan_in, fan_out))
    return Dense(fan_in, fan_out, weights=weights)
