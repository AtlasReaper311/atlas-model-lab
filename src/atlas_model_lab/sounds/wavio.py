"""Read and write WAV files with the standard library, and load a folder of your own drums."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import numpy.typing as npt

from atlas_model_lab.sounds.drums import CLASSES, LENGTH, SAMPLE_RATE

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


def encode_wav(samples: FloatArray, *, rate: int = SAMPLE_RATE, bits: int = 24) -> bytes:
    """Mono PCM WAV bytes (16 or 24 bit). Samples are clipped to the range -1 to 1."""

    if bits not in (16, 24):
        raise ValueError("bits must be 16 or 24")
    data = np.clip(np.asarray(samples, dtype=np.float64), -1.0, 1.0)
    if bits == 16:
        payload = np.round(data * 32767.0).astype("<i2").tobytes()
    else:
        ints = np.round(data * 8_388_607.0).astype("<i4")
        payload = ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(bits // 8)
        handle.setframerate(rate)
        handle.writeframes(payload)
    return buffer.getvalue()


def decode_wav(blob: bytes) -> tuple[FloatArray, int]:
    """Return (mono samples between -1 and 1, sample rate). 8, 16, 24 and 32 bit PCM."""

    with wave.open(io.BytesIO(blob), "rb") as handle:
        channels, width, rate = handle.getnchannels(), handle.getsampwidth(), handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    if width == 1:
        values = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif width == 2:
        values = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:
        triples = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((triples.shape[0], 4), dtype=np.uint8)
        padded[:, 1:] = triples
        ints = padded.view("<i4").reshape(-1) >> 8
        values = ints.astype(np.float64) / 8_388_608.0
    elif width == 4:
        values = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2_147_483_648.0
    else:
        raise ValueError(f"unsupported sample width: {width} bytes")
    if channels > 1:
        values = values.reshape(-1, channels).mean(axis=1)
    return np.asarray(values, dtype=np.float64), rate


def resample(values: FloatArray, from_rate: int, to_rate: int = SAMPLE_RATE) -> FloatArray:
    """Resample by cutting or padding the spectrum, which is exact for band-limited audio."""

    if from_rate == to_rate:
        return values
    target = int(round(values.size * to_rate / from_rate))
    spectrum = np.fft.rfft(values)
    size = target // 2 + 1
    kept = np.zeros(size, dtype=complex)
    kept[: min(size, spectrum.size)] = spectrum[: min(size, spectrum.size)]
    return np.asarray(np.fft.irfft(kept, target) * target / values.size, dtype=np.float64)


def fit_hit(values: FloatArray) -> FloatArray:
    """Trim silence before the hit, cut or pad to the machine's length, set the peak to 1."""

    loud = np.flatnonzero(np.abs(values) > 0.02 * (np.max(np.abs(values)) + 1e-12))
    start = max(int(loud[0]) - 4, 0) if loud.size else 0
    out = np.zeros(LENGTH)
    piece = values[start : start + LENGTH]
    out[: piece.size] = piece
    fade = int(0.04 * SAMPLE_RATE)
    out[-fade:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fade))
    return np.asarray(out / (np.max(np.abs(out)) + 1e-12), dtype=np.float64)


def load_kit(folder: Path) -> tuple[FloatArray, IntArray]:
    """Read ``folder/kick``, ``folder/snare`` and ``folder/hat`` WAV files.

    Returns the hits (n, LENGTH) and their class numbers. A missing family is allowed, an
    entirely empty folder is not.
    """

    hits: list[FloatArray] = []
    labels: list[int] = []
    for number, family in enumerate(CLASSES):
        for path in sorted((folder / family).glob("*.wav")):
            values, rate = decode_wav(path.read_bytes())
            if values.size < 64:
                continue
            hits.append(fit_hit(resample(values, rate)))
            labels.append(number)
    if not hits:
        raise ValueError(f"no WAV files found under {folder}/kick, snare or hat")
    return np.stack(hits), np.asarray(labels, dtype=np.int64)

