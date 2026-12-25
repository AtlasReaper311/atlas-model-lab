from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from atlas_model_lab.hearing import (
    DRUMS,
    PATCH_SIZE,
    SAMPLE_RATE,
    HearingNet,
    Hit,
    hits_to_json,
    log_mel,
    mel_filterbank,
    patch_at,
    pick_onsets,
    read_wav,
    resample,
    synth,
)
from atlas_model_lab.hearing.data import make_batch, onset_patch
from atlas_model_lab.hearing.evaluate import score_hits
from atlas_model_lab.hearing.model import binary_cross_entropy, sigmoid


def test_filterbank_bands_are_triangles_in_order() -> None:
    bank = mel_filterbank()
    assert bank.shape == (32, 257)
    assert np.all(bank >= 0.0) and np.all(bank.max(axis=1) <= 1.0)
    centres = bank.argmax(axis=1)
    assert np.all(np.diff(centres) > 0)


def test_a_pure_tone_lights_the_matching_band() -> None:
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    grid = log_mel(0.5 * np.sin(2 * np.pi * 1000.0 * t))
    band = int(grid[20].argmax())
    assert abs(float(np.argmax(mel_filterbank()[band])) * SAMPLE_RATE / 512 - 1000.0) < 300.0


def test_patch_is_scaled_to_zero_one_and_quiet_is_dark() -> None:
    grid = log_mel(synth.kick(np.random.default_rng(1)))
    patch = patch_at(grid, 2)
    assert patch.shape == (PATCH_SIZE,)
    assert patch.min() >= 0.0 and patch.max() == 1.0
    assert patch_at(log_mel(np.zeros(4096) + 1e-6), 3).max() < 0.01


def test_onsets_found_for_each_drum_near_the_right_time() -> None:
    rng = np.random.default_rng(3)
    for name in DRUMS:
        samples = synth.scene(rng, hits=(name,))
        frames = pick_onsets(log_mel(samples))
        assert any(abs(frame * 128 / SAMPLE_RATE - 0.14) < 0.02 for frame in frames)


def test_batches_are_seeded_and_labelled() -> None:
    first = make_batch(5, 12)
    second = make_batch(5, 12)
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])
    assert first[0].shape == (12, PATCH_SIZE) and first[1].shape == (12, 3)
    assert set(np.unique(first[1])) <= {0.0, 1.0}


def test_sigmoid_cross_entropy_gradient_matches_finite_differences() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 3))
    targets = (rng.random((5, 3)) > 0.5).astype(float)
    analytic = (sigmoid(logits) - targets) / logits.size
    numeric = np.zeros_like(logits)
    for index in np.ndindex(logits.shape):
        up, down = logits.copy(), logits.copy()
        up[index] += 1e-6
        down[index] -= 1e-6
        numeric[index] = (
            binary_cross_entropy(up, targets) - binary_cross_entropy(down, targets)
        ) / 2e-6
    assert np.allclose(analytic, numeric, atol=1e-8)


def test_network_learns_to_tell_kick_from_hat_and_survives_a_save(tmp_path: Path) -> None:
    inputs, targets = make_batch(11, 600)
    net = HearingNet(layer_sizes=(PATCH_SIZE, 32, 3), seed=1)
    before = binary_cross_entropy(net.logits(inputs), targets)
    for _ in range(25):
        for start in range(0, 600, 50):
            net.train_step(
                inputs[start : start + 50], targets[start : start + 50], learning_rate=0.1
            )
    assert binary_cross_entropy(net.logits(inputs), targets) < 0.7 * before
    net.save(tmp_path / "net.npz")
    loaded = HearingNet.load(tmp_path / "net.npz")
    assert np.allclose(loaded.probabilities(inputs[:5]), net.probabilities(inputs[:5]), atol=1e-5)


def test_wav_round_trip_and_resample(tmp_path: Path) -> None:
    tone = (0.4 * np.sin(2 * np.pi * 440.0 * np.arange(44100) / 44100) * 32767).astype("<i2")
    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(44100)
        handle.writeframes(tone.tobytes())
    samples, rate = read_wav(path)
    assert rate == 44100 and samples.size == 44100
    assert abs(resample(samples, rate).size - 22050) <= 1


def test_scoring_matches_within_tolerance_only() -> None:
    heard = [Hit(1.0, "kick", 0.9), Hit(2.0, "kick", 0.9), Hit(3.0, "hat", 0.8)]
    truth = [(1.01, "kick"), (2.2, "kick"), (3.0, "snare")]
    scores = {score.drum: score for score in score_hits(heard, truth, tolerance=0.04)}
    assert scores["kick"].matched == 1 and scores["kick"].heard == 2
    assert scores["snare"].matched == 0 and scores["hat"].true_hits == 0


def test_hit_list_has_both_shapes_the_dancer_and_motion_read() -> None:
    hits = [Hit(2.0, "hat", 0.7), Hit(1.0, "kick", 0.9), Hit(1.5, "kick", 0.8)]
    payload = hits_to_json(hits, duration=3.0, source="x")
    by_drum = payload["hits"]
    assert isinstance(by_drum, dict)
    assert by_drum == {"kick": [1.0, 1.5], "snare": [], "hat": [2.0]}
    assert payload["bpm"] == 120.0  # two kicks 0.5 s apart
    events = payload["events"]
    assert isinstance(events, list) and [event["t"] for event in events] == [1.0, 1.5, 2.0]


def test_an_onset_picture_exists_for_a_clean_hit() -> None:
    samples = synth.scene(np.random.default_rng(9), hits=("snare",))
    assert onset_patch(samples) is not None


def test_change_picture_shows_a_new_hit_and_ignores_a_held_note() -> None:
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    held = 0.3 * np.sin(2 * np.pi * 200.0 * t)
    hat = np.zeros_like(held)
    hat[SAMPLE_RATE // 2 :] = synth.hat(np.random.default_rng(2))[: SAMPLE_RATE // 2] * 0.3
    grid = log_mel(held + hat)
    onset_frame = SAMPLE_RATE // 2 // 128
    patch = patch_at(grid, onset_frame)
    half = PATCH_SIZE // 2
    change = patch[half:].reshape(32, 28)
    assert change[20:].max() > 0.4  # the high bands jumped when the hat began
    assert change[:6].max() < 0.2  # the held 200 Hz tone did not
    assert patch[:half].max() == 1.0


def test_songs_give_labelled_pictures_for_every_onset() -> None:
    from atlas_model_lab.hearing.data import make_song_batch
    from atlas_model_lab.hearing.songs import make_pool

    pool = make_pool(1, size=4)
    first = make_song_batch(3, 2, pool=pool)
    second = make_song_batch(3, 2, pool=pool)
    assert np.array_equal(first[0], second[0]) and np.array_equal(first[1], second[1])
    inputs, targets = first
    assert inputs.shape[1] == PATCH_SIZE and targets.shape == (inputs.shape[0], 3)
    assert targets.sum() > 0 and (targets.sum(axis=1) == 0).any()  # drums and non-drum onsets
