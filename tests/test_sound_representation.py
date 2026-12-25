from __future__ import annotations

import numpy as np
import pytest

from atlas_model_lab.sounds import drums, representation as rep


def test_feature_sizes() -> None:
    hit = drums.snare(np.random.default_rng(3))
    features = rep.analyse(hit)
    assert features.shape == (rep.N_FEATURES,)
    assert rep.analyse(np.stack([hit, hit])).shape == (2, rep.N_FEATURES)


def test_the_weight_comes_back_through_split_and_interpolation() -> None:
    hit = drums.kick(np.random.default_rng(4))
    low, _ = rep.split(hit)
    rebuilt = rep.upsample_low(low)
    kept = np.fft.irfft(np.fft.rfft(hit) * rep.low_response(), drums.LENGTH)
    error = np.sqrt(np.mean((rebuilt - kept) ** 2)) / np.sqrt(np.mean(kept**2))
    assert error < 0.06


def test_made_noise_has_the_loudness_the_map_asks_for() -> None:
    steady = np.full((rep.N_STEPS, rep.N_BANDS), -30.0)
    noise = np.random.default_rng(8).standard_normal(drums.LENGTH)
    heard = rep.air_map_db(rep.shape_noise(steady, noise))
    middle = heard[10:40, 6:24]  # away from the edges of the pitch range
    assert np.mean(middle) == pytest.approx(-30.0, abs=1.0)
    assert np.std(middle) < 3.0


def test_silent_map_makes_silence() -> None:
    silent = np.full((rep.N_STEPS, rep.N_BANDS), rep.FLOOR_DB)
    out = rep.shape_noise(silent, np.random.default_rng(1).standard_normal(drums.LENGTH))
    assert np.max(np.abs(out)) == 0.0


def test_render_is_repeatable_and_set_to_minus_one_dbfs() -> None:
    features = rep.analyse(drums.hat(np.random.default_rng(9)))
    one = rep.render(features, np.random.default_rng(1))
    two = rep.render(features, np.random.default_rng(1))
    np.testing.assert_array_equal(one, two)
    assert np.max(np.abs(one)) == pytest.approx(rep.OUTPUT_PEAK)
    assert abs(float(np.mean(one))) < 0.01


def test_measure_finds_pitch_length_and_brightness() -> None:
    t = np.arange(drums.LENGTH) / drums.SAMPLE_RATE
    low = np.sin(2 * np.pi * 55.0 * t) * np.exp(-t / 0.1)
    hiss = np.random.default_rng(0).standard_normal(drums.LENGTH) * np.exp(-t / 0.02)
    kick_like, hat_like = rep.measure(low), rep.measure(hiss)
    assert kick_like.pitch_hz == pytest.approx(55.0, abs=3.0)
    assert 0.12 < kick_like.length_s < 0.2
    assert hat_like.centroid_hz > 5 * kick_like.centroid_hz
    assert hat_like.length_s < kick_like.length_s


def test_step_times_start_dense_and_cover_the_hit() -> None:
    times = rep.step_times()
    assert times[0] == 0.0
    assert times[-1] == pytest.approx(drums.LENGTH / drums.SAMPLE_RATE)
    gaps = np.diff(times)
    assert np.all(gaps > 0) and gaps[0] < gaps[-1] / 5
