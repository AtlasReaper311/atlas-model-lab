from __future__ import annotations

import numpy as np
import pytest

from atlas_model_lab.sounds import drums
from atlas_model_lab.sounds import representation as rep


def test_feature_sizes() -> None:
    hit = drums.snare(np.random.default_rng(3))
    features = rep.analyse(hit)
    assert features.shape == (rep.N_FEATURES,)
    assert rep.analyse(np.stack([hit, hit])).shape == (2, rep.N_FEATURES)


def test_tone_curves_follow_a_falling_sine() -> None:
    t = np.arange(drums.LENGTH) / drums.SAMPLE_RATE
    pitch = 50.0 * (1.0 + 2.0 * np.exp(-t / 0.03))
    wave = np.sin(2 * np.pi * np.cumsum(pitch) / drums.SAMPLE_RATE) * np.exp(-t / 0.15)
    log_pitch, db, _ = rep.tone_curves(rep.split(wave)[0])
    knots = rep.tone_times()
    expected = 50.0 * (1.0 + 2.0 * np.exp(-knots / 0.03))
    loud = db > -30.0
    assert loud.sum() > 15
    cents = 1200.0 * np.abs(log_pitch - np.log(expected)) / np.log(2.0)
    assert np.median(cents[loud]) < 60.0
    assert db[0] > -10.0 and db[-1] < db[0] - 25.0


def test_tone_render_makes_a_clean_sine_that_follows_the_curves() -> None:
    log_pitch = np.full(rep.TONE_STEPS, np.log(100.0))
    db = np.full(rep.TONE_STEPS, -6.0)
    wave = rep.render_tone(log_pitch, db, np.full(rep.TONE_STEPS, np.log(0.1)))
    assert np.max(np.abs(wave)) == pytest.approx(10 ** (-6 / 20), rel=0.01)
    crossings = np.sum(np.diff(np.signbit(wave).astype(int)) != 0)
    assert crossings == pytest.approx(2 * 100 * drums.LENGTH / drums.SAMPLE_RATE, abs=3)
    silent = rep.render_tone(
        log_pitch,
        np.full(rep.TONE_STEPS, rep.TONE_FLOOR_DB),
        np.zeros(rep.TONE_STEPS),
    )
    assert np.max(np.abs(silent)) == 0.0


def test_a_sound_with_no_tone_does_not_have_its_pitch_counted() -> None:
    hat = rep.analyse(drums.hat(np.random.default_rng(3)))
    weights = rep.loss_weights(hat)
    n = rep.TONE_STEPS
    assert np.all(weights[:n] == 0.0)
    assert np.all(weights[n : 2 * n] == 1.0)
    assert np.all(weights[2 * n : 3 * n] == 0.0)
    assert np.all(weights[3 * n :] == 1.0)


def test_nothing_rings_round_to_the_end() -> None:
    _, air = rep.split(drums.kick(np.random.default_rng(4)))
    assert np.max(rep.air_map_db(air)[-3:]) < -60.0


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


def test_drive_curve_tells_a_squashed_sine_from_a_pure_one() -> None:
    t = np.arange(drums.LENGTH) / drums.SAMPLE_RATE
    phase = 2 * np.pi * 70.0 * t
    envelope = np.exp(-t / 0.2)
    pure = np.sin(phase) * envelope
    squashed = np.tanh(6.0 * np.sin(phase) * envelope) / np.tanh(6.0)
    drive_pure = rep.tone_curves(rep.split(pure)[0])[2][:8].mean()
    drive_squashed = rep.tone_curves(rep.split(squashed)[0])[2][:8].mean()
    assert drive_squashed > drive_pure + 0.8


def test_ring_is_high_for_metal_and_low_for_hiss() -> None:
    rng = np.random.default_rng(5)
    t = np.arange(drums.LENGTH) / drums.SAMPLE_RATE
    hiss = rng.standard_normal(drums.LENGTH) * np.exp(-t / 0.05)
    clang = rep.metal(1.0) * np.exp(-t / 0.05)
    assert float(rep.ring_amount(hiss)) < 0.15
    assert float(rep.ring_amount(clang)) > 0.5
