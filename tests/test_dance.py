from __future__ import annotations

import numpy as np

from atlas_model_lab.dance import brain, physics
from atlas_model_lab.dance.evolve import EvolutionConfig, evolve, rank_shape
from atlas_model_lab.dance.score import match, peaks, score_record
from atlas_model_lab.dance.sim import rollout
from atlas_model_lab.dance.tracks import (
    EAR_FEATURES,
    Ears,
    Track,
    corrupt,
    make_track,
    standin_track,
    track_from_json,
)


def test_creature_stands_and_keeps_its_bones() -> None:
    world = physics.World(3)
    for _ in range(120):
        world.step()
    assert np.all(world.position[:, physics.TOP, 1] > 0.45)
    assert np.all(world.position[:, :, 1] > -1e-9)
    for a, b, length in physics.BONES:
        span = np.linalg.norm(world.position[:, b] - world.position[:, a], axis=-1)
        assert np.all(np.abs(span - length) < 0.05)


def test_physics_is_deterministic() -> None:
    def run() -> np.ndarray:
        world = physics.World(2)
        for step in range(60):
            if step % 2 == 0:
                world.set_target(np.full((2, physics.MUSCLES), 0.8))
            world.step()
        return world.position

    assert np.array_equal(run(), run())


def test_muscle_targets_change_the_pose() -> None:
    low = physics.muscle_length(np.zeros((1, physics.MUSCLES)))
    high = physics.muscle_length(np.ones((1, physics.MUSCLES)))
    assert not np.allclose(low, high)


def test_track_layout() -> None:
    track = make_track("four-floor", 120.0, duration=8.0, lead_in=2.0)
    assert np.allclose(np.diff(track.times("kick")), 0.5)
    assert track.times("kick")[0] == 2.0
    assert np.allclose(track.times("snare")[:2], [2.5, 3.5])
    assert track.times("hat").max() < 8.0


def test_standin_track_matches_the_film_song() -> None:
    track = standin_track(duration=10.0)
    assert track.bpm == 120.0
    assert np.allclose(np.diff(track.times("kick")), 0.5)
    assert np.allclose(track.times("hat") - 0.25, track.times("kick")[: track.times("hat").size])


def test_track_json_round_trip() -> None:
    track = make_track("breakbeat", 100.0, duration=6.0)
    again = track_from_json(track.to_json())
    assert again.bpm == 100.0
    assert np.allclose(again.times("kick"), track.times("kick"), atol=1e-4)


def test_ears_cannot_hear_the_future() -> None:
    early = make_track("four-floor", 120.0, duration=10.0)
    shifted = Track(
        "later",
        120.0,
        10.0,
        {**early.hits, "kick": np.append(early.times("kick"), 9.9)},
    )
    a = Ears([early]).features(5.01)
    b = Ears([shifted]).features(5.01)
    assert np.array_equal(a, b)
    assert a.shape == (1, EAR_FEATURES)


def test_deaf_ears_are_silent() -> None:
    track = make_track("four-floor", 120.0, duration=10.0)
    assert not Ears([track], deaf=True).features(5.0).any()
    assert Ears([track]).features(5.0).any()


def test_brain_matches_the_lab_layers() -> None:
    rng = np.random.default_rng(3)
    vectors = np.stack([brain.init_vector(rng) for _ in range(3)])
    inputs = rng.normal(size=(3, brain.SIZES[0]))
    batched = brain.forward(vectors, inputs)
    assert batched.shape == (3, brain.SIZES[-1])
    assert np.all((batched >= 0.0) & (batched <= 1.0))
    for index in range(3):
        values = inputs[index : index + 1]
        for layer in brain.as_layers(vectors[index]):
            values = layer.forward(values)
        expected = 0.5 + 0.5 * np.tanh(values)
        assert np.allclose(batched[index], expected[0])


def test_match_rewards_events_on_the_hits_only() -> None:
    hits = np.arange(1.0, 6.0, 0.5)
    recall, precision, _ = match(hits.copy(), hits)
    assert recall == 1.0 and precision == 1.0
    spam = np.arange(1.0, 6.0, 0.05)
    spam_recall, spam_precision, _ = match(spam, hits)
    assert spam_recall > 0.95
    assert spam_precision < 0.5  # stomping constantly does not pay
    none_recall, none_precision, _ = match(np.zeros(0), hits)
    assert none_recall == 0.0 and none_precision == 0.0


def test_peaks_need_a_real_rise() -> None:
    wave = np.zeros((40, 2))
    wave[10:14, 0] = [0.2, 0.5, 0.9, 0.5]
    wave[20:24, 1] = [0.0, 0.05, 0.1, 0.05]
    found = peaks(wave)
    assert found[12, 0]
    assert not found[:, 1].any()


def test_rollout_and_score_are_well_formed() -> None:
    tracks = [make_track("four-floor", 120.0, duration=5.0)]
    vectors = np.stack([brain.init_vector(np.random.default_rng(s)) for s in (1, 2)])
    record = rollout(vectors, tracks)
    scores = score_record(record, tracks, 2)
    assert len(scores) == 2
    for s in scores:
        assert 0.0 <= s.alive <= 1.0
        assert -0.2 < s.fitness < 1.0


def test_rank_shape_is_centred() -> None:
    shaped = rank_shape(np.array([5.0, -1.0, 3.0, 9.0]))
    assert shaped.min() == -0.5 and shaped.max() == 0.5
    assert abs(shaped.sum()) < 1e-9


def test_evolution_runs_and_keeps_snapshots() -> None:
    config = EvolutionConfig(
        generations=2, pairs=3, tracks_per_generation=1, seed=5, snapshot_at=(0, 2)
    )
    result = evolve(config)
    assert set(result.snapshots) == {0, 2}
    assert result.snapshots[0].shape == (brain.parameter_count(),)
    assert not np.array_equal(result.snapshots[0], result.snapshots[2])


def test_corrupt_misses_and_invents_but_stays_sorted() -> None:
    track = make_track("breakbeat", 120.0, duration=30.0)
    heard = corrupt(track, np.random.default_rng(1), level=1.0)
    for kind in ("kick", "snare", "hat"):
        times = heard.times(kind)
        assert np.all(np.diff(times) >= 0)
        assert times.size > 0
    assert heard.times("hat").size < track.times("hat").size * 1.1
    clean = corrupt(track, np.random.default_rng(1), level=0.0)
    assert np.allclose(clean.times("kick"), track.times("kick"))


def test_rollout_can_give_the_ears_a_different_track() -> None:
    truth = make_track("four-floor", 120.0, duration=4.0)
    silent = Track(
        "silent", 120.0, 4.0, {"kick": np.zeros(0), "snare": np.zeros(0), "hat": np.zeros(0)}
    )
    vector = brain.init_vector(np.random.default_rng(2))[None, :]
    a = rollout(vector, [truth])
    b = rollout(vector, [truth], ear_tracks=[silent])
    assert not np.array_equal(a.activation, b.activation)
