from __future__ import annotations

import numpy as np
import pytest

from atlas_model_lab.sounds import drums


@pytest.mark.parametrize("family", drums.CLASSES)
def test_every_voice_makes_a_clean_hit(family: str) -> None:
    rng = np.random.default_rng(1)
    for _ in range(8):
        hit = drums.VOICES[family](rng)
        assert hit.shape == (drums.LENGTH,)
        assert np.all(np.isfinite(hit))
        assert np.max(np.abs(hit)) == pytest.approx(1.0, abs=1e-6)
        assert abs(float(hit[0])) < 0.2  # nothing starts with a pop
        assert np.max(np.abs(hit[-8:])) < 1e-3  # and the end has faded away


def test_voices_are_repeatable_and_varied() -> None:
    first = drums.kick(np.random.default_rng(5))
    again = drums.kick(np.random.default_rng(5))
    other = drums.kick(np.random.default_rng(6))
    np.testing.assert_array_equal(first, again)
    assert not np.allclose(first, other)


def test_corpus_has_each_family_in_order() -> None:
    sounds, labels = drums.make_corpus(np.random.default_rng(2), 3)
    assert sounds.shape == (9, drums.LENGTH)
    assert labels.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
