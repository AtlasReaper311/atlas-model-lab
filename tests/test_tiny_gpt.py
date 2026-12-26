from __future__ import annotations

import math

import numpy as np
import pytest

from atlas_model_lab.gradient_check import check_gradient
from atlas_model_lab.tiny_gpt import (
    AdamW,
    CharVocab,
    GPTConfig,
    NGramBaseline,
    TinyGPT,
    batches,
    clip_gradients,
    learning_rate,
    softmax,
)

CONFIG = GPTConfig(vocab_size=7, context=6, d_model=8, n_heads=2, n_layers=2, d_ff=16)


def _model() -> TinyGPT:
    model = TinyGPT(CONFIG, seed=3, dtype=np.float64)
    rng = np.random.default_rng(11)
    # Perturb every tensor, including gains and biases, so no gradient is trivially zero.
    for value in model.params.values():
        value += rng.normal(0.0, 0.3, size=value.shape)
    return model


def _data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    tokens = rng.integers(0, CONFIG.vocab_size, size=(3, CONFIG.context + 1))
    return tokens[:, :-1], tokens[:, 1:]


def test_every_gradient_matches_finite_differences() -> None:
    model = _model()
    inputs, targets = _data()
    _, grads = model.loss_and_grads(inputs, targets)
    for name, parameter in model.params.items():
        result = check_gradient(
            grads[name],
            parameter,
            lambda: model.loss(inputs, targets),
            epsilon=1e-6,
            tolerance=1e-6,
        )
        assert result.passed, f"{name}: error {result.maximum_error:.2e} at {result.worst_index}"


def test_attention_is_causal() -> None:
    model = _model()
    inputs, _ = _data()
    before = model.forward(inputs)
    changed = inputs.copy()
    changed[:, -1] = (changed[:, -1] + 1) % CONFIG.vocab_size
    after = model.forward(changed)
    np.testing.assert_allclose(before[:, :-1], after[:, :-1])
    assert not np.allclose(before[:, -1], after[:, -1])


def test_attention_rows_sum_to_one_and_ignore_the_future() -> None:
    model = _model()
    inputs, _ = _data()
    model.forward(inputs, keep_attention=True)
    att = model.last_attention[0]
    np.testing.assert_allclose(att.sum(axis=-1), 1.0)
    assert np.all(np.triu(att[0, 0], k=1) == 0.0)


def test_fresh_model_starts_near_uniform_loss() -> None:
    model = TinyGPT(CONFIG, seed=1)
    inputs, targets = _data()
    assert model.loss(inputs, targets) == pytest.approx(math.log(CONFIG.vocab_size), abs=0.1)


def test_training_reduces_loss_on_a_tiny_repeating_text() -> None:
    model = TinyGPT(CONFIG, seed=2)
    vocab = CharVocab("abcdef ")
    tokens = vocab.encode("abc def abc def abc def abc def " * 4)
    stream = batches(tokens, batch_size=8, context=CONFIG.context, rng=np.random.default_rng(0))
    optimiser = AdamW(model.params)
    first = 0.0
    for _ in range(120):
        inputs, targets = next(stream)
        loss, grads = model.loss_and_grads(inputs, targets)
        first = first or loss
        clip_gradients(grads, 1.0)
        optimiser.step(model.params, grads, 3e-3)
    assert loss < 0.5 * first


def test_adamw_first_step_moves_each_weight_by_the_learning_rate() -> None:
    params = {"w": np.ones((2, 2), dtype=np.float64)}
    grads = {"w": np.full((2, 2), 4.0)}
    AdamW(params, weight_decay=0.0).step(params, grads, 0.1)
    np.testing.assert_allclose(params["w"], 0.9, atol=1e-6)


def test_clip_gradients_limits_global_norm() -> None:
    grads = {"a": np.full(4, 3.0), "b": np.full(4, 4.0)}
    norm = clip_gradients(grads, 1.0)
    assert norm == pytest.approx(10.0)
    assert math.sqrt(sum(float((g**2).sum()) for g in grads.values())) == pytest.approx(1.0)


def test_learning_rate_warms_up_then_decays() -> None:
    assert learning_rate(0, total=100, peak=1.0, warmup=10) == pytest.approx(0.1)
    assert learning_rate(9, total=100, peak=1.0, warmup=10) == pytest.approx(1.0)
    assert learning_rate(100, total=100, peak=1.0, warmup=10) == pytest.approx(0.1)


def test_vocab_round_trip_and_unknown_character() -> None:
    vocab = CharVocab("hello")
    assert vocab.decode(vocab.encode("hello")) == "hello"
    with pytest.raises(ValueError):
        vocab.encode("z")


def test_bigram_baseline_matches_hand_count() -> None:
    tokens = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    model = NGramBaseline(tokens, 2, order=2, alpha=0.0)
    assert model.loss(tokens) == pytest.approx(0.0)


def test_generate_is_reproducible_and_respects_length() -> None:
    model = TinyGPT(CONFIG, seed=4)
    prompt = np.array([1, 2, 3], dtype=np.int64)
    a = model.generate(prompt, 10, rng=np.random.default_rng(9))
    b = model.generate(prompt, 10, rng=np.random.default_rng(9))
    assert len(a) == 13
    np.testing.assert_array_equal(a, b)


def test_softmax_stable_for_large_values() -> None:
    out = softmax(np.array([1000.0, 1001.0]))
    assert np.isfinite(out).all()
    assert out.sum() == pytest.approx(1.0)


def test_finite_differences_leave_other_elements_unshifted() -> None:
    """Regression: each element must be restored before the next one is perturbed."""

    from atlas_model_lab.gradient_check import finite_difference_gradient

    parameter = np.array([1.0, 2.0, 3.0])
    seen: list[float] = []

    def probe() -> float:
        seen.append(float(parameter[0]))
        return float((parameter**2).sum())

    finite_difference_gradient(parameter, probe, epsilon=1e-3)
    # Element 0 is perturbed twice, then must be back at 1.0 for all later evaluations.
    assert seen[2:] == [1.0] * 4
