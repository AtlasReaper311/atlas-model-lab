from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from atlas_model_lab.sounds import drums, wavio


@pytest.mark.parametrize("bits", [16, 24])
def test_wav_round_trip(bits: int) -> None:
    t = np.arange(4410) / 44100.0
    samples = 0.8 * np.sin(2 * np.pi * 440.0 * t)
    blob = wavio.encode_wav(samples, bits=bits)
    assert blob[:4] == b"RIFF" and len(blob) == 44 + 4410 * bits // 8
    back, rate = wavio.decode_wav(blob)
    assert rate == 44100
    np.testing.assert_allclose(back, samples, atol=1.5 / 2 ** (bits - 1))


def test_resample_keeps_a_sine() -> None:
    t = np.arange(48000) / 48000.0
    sine = np.sin(2 * np.pi * 1000.0 * t)
    out = wavio.resample(sine, 48000, 44100)
    t2 = np.arange(out.size) / 44100.0
    np.testing.assert_allclose(out, np.sin(2 * np.pi * 1000.0 * t2), atol=1e-6)


def test_fit_hit_trims_silence_and_sets_length() -> None:
    raw = np.concatenate([np.zeros(5000), np.sin(np.arange(3000) * 0.1) * 0.3])
    fitted = wavio.fit_hit(raw)
    assert fitted.shape == (drums.LENGTH,)
    assert np.max(np.abs(fitted)) == pytest.approx(1.0)
    assert np.argmax(np.abs(fitted) > 0.02) < 10


def test_load_kit_reads_the_three_folders(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    for family in ("kick", "hat"):
        (tmp_path / family).mkdir()
        hit = drums.VOICES[family](rng)
        (tmp_path / family / "a.wav").write_bytes(wavio.encode_wav(hit, bits=16))
    hits, labels = wavio.load_kit(tmp_path)
    assert hits.shape == (2, drums.LENGTH)
    assert labels.tolist() == [0, 2]
    with pytest.raises(ValueError):
        wavio.load_kit(tmp_path / "kick")
