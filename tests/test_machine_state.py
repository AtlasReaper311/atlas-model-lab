from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from atlas_model_lab.machine_state import evaluate as ev
from atlas_model_lab.machine_state.alerts import AlertLimiter, build_line
from atlas_model_lab.machine_state.check import make_verdict
from atlas_model_lab.machine_state.detectors import FixedLimits, NeuralNormality
from atlas_model_lab.machine_state.features import window_features
from atlas_model_lab.machine_state.recorder import append_sample, inside_git_work_tree, record
from atlas_model_lab.machine_state.samples import (
    Sample,
    from_sampler_payload,
    infer_state,
    label_states,
)

START = 1_800_000_000.0


def synthetic_idle(count: int, seed: int = 0, start: float = START) -> list[Sample]:
    """Invented idle readings. Not real telemetry; only shaped like it."""

    rng = np.random.default_rng(seed)
    return [
        Sample(
            ts=start + 30.0 * i,
            cpu_pct=float(2.0 + abs(rng.normal(0, 0.6))),
            ram_pct=float(32.7 + rng.normal(0, 0.15)),
            gpu_util_pct=float(abs(rng.normal(0, 1.0))),
            gpu_temp_c=float(round(38.0 + rng.normal(0, 0.7))),
            vram_mb=float(11200 + rng.normal(0, 30)),
        )
        for i in range(count)
    ]


def test_sampler_payload_keeps_numbers_and_drops_names() -> None:
    payload = {
        "sampled_at": "2026-12-25T18:00:03.096369Z",
        "gpu": {"utilisation_pct": 1, "temperature_c": 39, "vram_used_mb": 11460},
        "cpu": {"overall_pct": 3.0},
        "ram": {"pct": 32.9},
        "ollama": {"loaded": [{"name": "secret-model:1b", "vram_mb": 700}]},
    }
    sample = from_sampler_payload(payload, {"gpu_power_w": 24.6})
    assert sample is not None
    assert sample.ollama_vram_mb == 700.0
    assert "secret-model" not in json.dumps(sample.to_record())


def test_missing_gpu_gives_no_sample_not_zeros() -> None:
    assert from_sampler_payload({"sampled_at": "2026-12-25T18:00:03Z", "gpu": None}) is None


def test_state_rules() -> None:
    idle = synthetic_idle(3)
    assert infer_state(idle) == "idle"
    busy = [Sample(0, 5, 30, 60, 60, 11000, ollama_vram_mb=9000)] * 3
    assert infer_state(busy) == "ramone_busy"
    game = [Sample(0, 30, 40, 95, 70, 11000)] * 3
    assert infer_state(game) == "gaming"
    assert label_states(idle) == ["idle"] * 3


def test_windows_skip_gaps_and_transitions() -> None:
    first = synthetic_idle(20)
    second = synthetic_idle(20, start=START + 30.0 * 20 + 3600)
    windows = window_features(first + second)
    assert windows.features.shape == (30, 10)  # two runs of 15; none across the hour gap
    spike = first[:10] + [Sample(START + 300.0, 4, 33, 90, 60, 11200)] + first[10:]
    assert all(s == "idle" for s in window_features(spike).states)


def test_neural_needs_history_and_never_says_normal_without_it() -> None:
    short = window_features(synthetic_idle(60))  # 30 minutes
    model = NeuralNormality(epochs=50)
    model.fit(short, ["idle"])
    assert not model.has_state("idle")
    verdict = make_verdict(model, synthetic_idle(60), START + 30.0 * 59)
    assert verdict["status"] == "unknown"


def test_neural_beats_fixed_limits_on_a_hidden_fault() -> None:
    train = synthetic_idle(400, seed=1)
    model = NeuralNormality(epochs=600, seed=0, ensemble=3)
    model.fit(window_features(train), ["idle"])
    assert model.has_state("idle")
    test = synthetic_idle(100, seed=2, start=START + 30.0 * 500)
    sick = ev.inject(test, "gpu_runs_hot", 30, 40)
    clean = window_features(test)
    bad = window_features(sick)
    assert ev.sustained_alerts(model.score(clean), clean.end_ts) == []
    assert ev.sustained_alerts(model.score(bad), bad.end_ts, rearm_s=0.0) != []
    assert not (FixedLimits().score(bad) >= 1.0).any()


def test_verdict_odd_carries_evidence_and_a_plain_line() -> None:
    model = NeuralNormality(epochs=600, seed=0, ensemble=3)
    model.fit(window_features(synthetic_idle(400, seed=1)), ["idle"])
    test = ev.inject(synthetic_idle(100, seed=2, start=START + 30.0 * 500), "gpu_runs_hot", 30, 70)
    verdict = make_verdict(model, test, test[-1].ts + 10.0)
    assert verdict["status"] == "odd"
    assert verdict["evidence"][0]["metric"] == "gpu_temp_c"
    line = build_line(verdict)
    assert line is not None and line.startswith("PC check: GPU temperature")
    assert len(line) < 160
    stale = make_verdict(model, test, test[-1].ts + 3600.0)
    assert stale["status"] == "unknown"


def test_model_round_trip(tmp_path: Path) -> None:
    model = NeuralNormality(epochs=100, ensemble=2)
    windows = window_features(synthetic_idle(400))
    model.fit(windows, ["idle"])
    model.save(tmp_path / "m.npz")
    loaded = NeuralNormality.load(tmp_path / "m.npz")
    np.testing.assert_allclose(model.score(windows), loaded.score(windows), rtol=1e-4, atol=1e-4)


def test_limiter_stops_nagging(tmp_path: Path) -> None:
    odd = {"status": "odd", "evidence": [{"metric": "gpu_temp_c", "value": 50, "typical": 38}]}
    limiter = AlertLimiter(tmp_path / "s.json")
    noon = datetime(2026, 12, 25, 12, 0)
    assert limiter.decide(odd, 1000.0, noon) == (True, "send")
    assert limiter.decide(odd, 1100.0, noon)[0] is False  # too soon / same cause
    assert limiter.decide(odd, 1000.0 + 7 * 3600, noon)[1] == "same cause, not normal since"
    night = datetime(2026, 12, 25, 2, 0)
    other = {"status": "odd", "evidence": [{"metric": "cpu_pct", "value": 40, "typical": 2}]}
    assert limiter.decide(other, 9e6, night) == (False, "quiet hours")
    assert limiter.decide({"status": "unknown"}, 9e6, noon) == (False, "no verdict")


def test_limiter_daily_cap(tmp_path: Path) -> None:
    limiter = AlertLimiter(tmp_path / "s.json", min_gap_s=0.0, cooldown_s=0.0)
    noon = datetime(2026, 12, 25, 12, 0)
    sent = 0
    for i, metric in enumerate(["gpu_temp_c", "cpu_pct", "ram_pct", "vram_mb"]):
        verdict = {"status": "odd", "evidence": [{"metric": metric, "value": 1, "typical": 1}]}
        sent += limiter.decide(verdict, 1000.0 + i, noon)[0]
    assert sent == 2


def test_recorder_refuses_git_trees_and_bad_times(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    assert inside_git_work_tree(tmp_path / "x")
    with pytest.raises(ValueError):
        record(tmp_path / "x", minutes=1, fetch=lambda: None, sleep=lambda _s: None)
    with pytest.raises(ValueError):
        record(tmp_path / "y", minutes=0, fetch=lambda: None)


def test_recorder_writes_jsonl_and_loader_reads_it(tmp_path: Path) -> None:
    samples = synthetic_idle(5)
    for sample in samples:
        append_sample(tmp_path, sample)
    loaded = ev.load_jsonl(sorted(tmp_path.glob("samples-*.jsonl")))
    assert [s.ts for s in loaded] == [s.ts for s in samples]


def test_excluded_readings_are_never_learned(tmp_path: Path) -> None:
    samples = synthetic_idle(40)
    from dataclasses import replace

    marked = [replace(s, excluded=True) if 10 <= i < 20 else s for i, s in enumerate(samples)]
    assert window_features(marked).features.shape[0] < window_features(samples).features.shape[0]
    append_sample(tmp_path, marked[12])
    assert ev.load_jsonl(sorted(tmp_path.glob("samples-*.jsonl")))[0].excluded is True


def test_recorder_stops_on_stop_file(tmp_path: Path) -> None:
    stop = tmp_path / "STOP"
    stop.write_text("")
    out = tmp_path / "rec"
    (tmp_path / ".git").mkdir(exist_ok=True)
    import shutil

    shutil.rmtree(tmp_path / ".git")
    assert record(out, minutes=1, fetch=lambda: None, stop_file=stop) == 0
