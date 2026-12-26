from __future__ import annotations

import numpy as np
import pytest

from atlas_model_lab.hunt import arena as A
from atlas_model_lab.hunt import brain
from atlas_model_lab.hunt.evolve import HuntConfig, evolve, fitness, rank_shape
from atlas_model_lab.hunt.policies import ChaserPolicy, FrozenPolicy, NeuralPolicy, RunnerPolicy
from atlas_model_lab.hunt.sim import World, advance, play, sense, start


def _layout(count: int = 8, seed: int = 4) -> A.Layout:
    return A.make_layouts(np.random.default_rng(seed), count)


def test_layouts_are_valid_and_reproducible() -> None:
    first = _layout()
    second = _layout()
    np.testing.assert_array_equal(first.walls, second.walls)
    np.testing.assert_array_equal(first.xy, second.xy)
    for i in range(first.size):
        walls = first.walls[i]
        for k, (x0, y0, x1, y1) in enumerate(walls):
            assert 0.04 <= x0 < x1 <= 0.96
            assert 0.04 <= y0 < y1 <= 0.96
            for other in walls[k + 1 :]:
                apart = (
                    x1 + 0.11 <= other[0]
                    or other[2] + 0.11 <= x0
                    or y1 + 0.11 <= other[1]
                    or other[3] + 0.11 <= y0
                )
                assert apart, "walls must leave a gap an agent can pass through"
        for x, y in first.xy[i]:
            for x0, y0, x1, y1 in walls:
                cx, cy = min(max(x, x0), x1), min(max(y, y0), y1)
                assert np.hypot(x - cx, y - cy) >= 0.07 - 1e-9


def test_brain_vector_size_matches_the_layout() -> None:
    vector = brain.init_vector(np.random.default_rng(0))
    assert vector.shape == (brain.PARAMS,)
    parts = brain.unpack(vector[None, :])
    assert parts["wx"].shape == (1, A.OBS_SIZE, brain.HIDDEN)
    assert parts["wo"].shape == (1, brain.HIDDEN, 2)
    assert sum(int(np.prod(v.shape[1:])) for v in parts.values()) == brain.PARAMS


def test_brain_step_ranges_and_memory() -> None:
    rng = np.random.default_rng(1)
    weights = brain.unpack(np.stack([brain.init_vector(rng), brain.init_vector(rng)]))
    obs = rng.uniform(0, 1, size=(2, 2, A.OBS_SIZE))
    hidden = np.zeros((2, 2, brain.HIDDEN))
    turn, thrust, hidden = brain.step(weights, obs, hidden)
    assert turn.shape == thrust.shape == (2, 2)
    assert np.all(np.abs(turn) <= 1.0)
    assert np.all((thrust >= 0.0) & (thrust <= 1.0))
    again, _, _ = brain.step(weights, obs, hidden)
    assert not np.allclose(turn, again), "the same input must give a different output with memory"


def test_sensing_sees_a_wall_and_an_enemy_but_not_through_the_wall() -> None:
    layout = A.Layout(
        walls=np.tile(np.array([[0.45, 0.2, 0.55, 0.8]] + [[0.9, 0.9, 0.95, 0.95]] * 4), (1, 1, 1)),
        xy=np.array([[[0.2, 0.5], [0.2, 0.75], [0.8, 0.75], [0.3, 0.5]]]),
        heading=np.zeros((1, 4)),
    )
    world = start(layout)
    centre = A.N_RAYS // 2
    in_the_open = world.obs[0, 0]
    behind_a_wall = world.obs[0, 1]
    assert in_the_open[A.N_RAYS + centre] > 0.0, "an enemy in the open straight ahead is seen"
    assert behind_a_wall[centre] > 0.0, "the wall straight ahead is seen"
    assert behind_a_wall[A.N_RAYS + centre] == 0.0, "an enemy behind the wall is not"
    assert in_the_open[2 * A.N_RAYS + centre] == 0.0, "no team-mate is straight ahead"
    assert world.obs[0, 1][2 * A.N_RAYS : 3 * A.N_RAYS].max() > 0.0, "hunters see each other"


def test_a_hunter_that_reaches_a_hider_catches_it_and_the_hider_stops() -> None:
    layout = A.Layout(
        walls=np.tile(np.array([[0.9, 0.9, 0.95, 0.95]] * 5), (1, 1, 1)),
        xy=np.array([[[0.5, 0.5], [0.1, 0.1], [0.53, 0.5], [0.1, 0.5]]]),
        heading=np.zeros((1, 4)),
    )
    world = start(layout)
    still = (np.zeros((1, 2)), np.zeros((1, 2)))
    hunt = (np.zeros((1, 2)), np.array([[1.0, 0.0]]))
    advance(world, hunt, still)
    assert not world.alive[0, 2]
    assert world.alive[0, 3]
    frozen_at = world.xy[0, 2].copy()
    advance(world, hunt, (np.zeros((1, 2)), np.ones((1, 2))))
    np.testing.assert_array_equal(world.xy[0, 2], frozen_at)


def test_agents_never_end_inside_a_wall_or_outside_the_arena() -> None:
    layout = _layout(32, seed=9)
    seen: list[float] = []

    def watch(_: int, world: World) -> None:
        xy = world.xy
        assert xy.min() >= A.BODY_RADIUS - 1e-12
        assert xy.max() <= 1.0 - A.BODY_RADIUS + 1e-12
        for k in range(A.N_WALLS):
            x0, y0, x1, y1 = (world.walls[:, k, i][:, None] for i in range(4))
            cx = np.clip(xy[..., 0], x0, x1)
            cy = np.clip(xy[..., 1], y0, y1)
            gap = np.sqrt((xy[..., 0] - cx) ** 2 + (xy[..., 1] - cy) ** 2)
            seen.append(float(gap.min()))
            assert gap.min() >= A.BODY_RADIUS - 1e-9

    play(layout, ChaserPolicy(), RunnerPolicy(), steps=200, on_step=watch)
    assert seen


def test_play_is_deterministic() -> None:
    layout = _layout(6)
    rng = np.random.default_rng(3)
    hunters = np.stack([brain.init_vector(rng) for _ in range(6)])
    hiders = np.stack([brain.init_vector(rng) for _ in range(6)])
    a = play(layout, NeuralPolicy(hunters), NeuralPolicy(hiders), steps=120)
    b = play(layout, NeuralPolicy(hunters), NeuralPolicy(hiders), steps=120)
    np.testing.assert_array_equal(a.survival, b.survival)
    np.testing.assert_array_equal(a.final.xy, b.final.xy)


def test_the_hand_written_hunter_catches_most_hiders_that_stand_still() -> None:
    layout = _layout(60, seed=21)
    outcome = play(layout, ChaserPolicy(), FrozenPolicy())
    assert outcome.caught_fraction.mean() > 0.6


def test_sense_shape_and_range() -> None:
    world = start(_layout(4))
    obs = sense(world)
    assert obs.shape == (4, A.N_AGENTS, A.OBS_SIZE)
    assert obs.min() >= 0.0
    assert obs.max() <= 1.1  # a body inside another's sensing circle can read a little over 1


def test_fitness_is_zero_sum_without_the_bonus() -> None:
    layout = _layout(10)
    outcome = play(layout, ChaserPolicy(), RunnerPolicy(), steps=120)
    hunter, hider = fitness(outcome, 0.0)
    np.testing.assert_allclose(hunter + hider, 1.0)


def test_rank_shape_is_evenly_spaced() -> None:
    shaped = rank_shape(np.array([5.0, -1.0, 3.0, 0.0]))
    np.testing.assert_allclose(np.sort(shaped), [-0.5, -1 / 6, 1 / 6, 0.5])


def test_evolution_runs_and_is_reproducible() -> None:
    config = HuntConfig(
        generations=2, pairs=3, layout_pool=40, snapshot_at=(0, 1), shaping_fades_at=2, seed=7
    )
    first = evolve(config)
    second = evolve(config)
    np.testing.assert_array_equal(first.hunters, second.hunters)
    np.testing.assert_array_equal(first.hiders, second.hiders)
    assert set(first.snapshots) == {0, 1, 2}
    assert not np.allclose(first.hunters, first.snapshots[0][0])
    assert first.log[-1]["generation"] == 2.0


def test_brain_rejects_nothing_but_constants_are_consistent() -> None:
    assert A.OBS_SIZE == 3 * A.N_RAYS + 1
    assert brain.PARAMS == A.OBS_SIZE * 16 + 16 * 16 + 16 + 16 * 2 + 2
    with pytest.raises(KeyError):
        brain.unpack(np.zeros((1, brain.PARAMS)))["missing"]
