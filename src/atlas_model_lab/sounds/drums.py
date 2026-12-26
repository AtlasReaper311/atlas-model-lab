"""Make drum sounds out of maths, so the sound machine has something to learn from.

Every sound here is built from sine waves, filtered noise, decay curves and a little
distortion. There are no recordings and nobody else's samples. Each call draws new random
settings (pitch, decay, brightness, grit, room), so the network meets tens of thousands of
different kicks, snares and hats instead of three.

The generators are written to sound like drums a producer would keep, not like test
tones: a kick falls in pitch and can click and drive; a snare is a tuned shell plus wires,
sometimes a clap or a rim; a hat is metal partials plus hiss with a closed, tight or open
decay. Real recordings (see ``wavio.load_kit``) can replace or join them.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
Rng = np.random.Generator

SAMPLE_RATE = 44_100
DECIMATION = 32  # the low band (the weight of a kick or a snare's shell) is kept at 1378 Hz
LOW_SAMPLES = 688
LENGTH = LOW_SAMPLES * DECIMATION  # 22,016 samples, 0.4992 s
CLASSES = ("kick", "snare", "hat")


def _time() -> FloatArray:
    return np.arange(LENGTH) / SAMPLE_RATE


def _hertz() -> FloatArray:
    return np.fft.rfftfreq(LENGTH, 1.0 / SAMPLE_RATE)


def _log_uniform(rng: Rng, low: float, high: float) -> float:
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def _peak(values: FloatArray) -> FloatArray:
    return np.asarray(values / (np.max(np.abs(values)) + 1e-12), dtype=np.float64)


def _filter(values: FloatArray, response: FloatArray) -> FloatArray:
    out = np.fft.irfft(np.fft.rfft(values) * response, LENGTH)
    return np.asarray(out, dtype=np.float64)


def _highpass_response(cutoff: float, order: int = 2) -> FloatArray:
    ratio = np.maximum(_hertz(), 1e-3) / cutoff
    return np.asarray(ratio**order / np.sqrt(1.0 + ratio ** (2 * order)), dtype=np.float64)


def _lowpass_response(cutoff: float, order: int = 2) -> FloatArray:
    return np.asarray(
        1.0 / np.sqrt(1.0 + (_hertz() / cutoff) ** (2 * order)),
        dtype=np.float64,
    )


def _bandpass(values: FloatArray, low: float, high: float, order: int = 2) -> FloatArray:
    return _filter(values, _highpass_response(low, order) * _lowpass_response(high, order))


def _noise(rng: Rng) -> FloatArray:
    return np.asarray(rng.standard_normal(LENGTH), dtype=np.float64)


def _envelope(t: FloatArray, tau: float, shape: float = 1.0, attack: float = 0.0004) -> FloatArray:
    """A decay ``exp(-(t/tau)**shape)`` with a very short rise so nothing starts with a pop."""

    rise = np.minimum(t / attack, 1.0) if attack > 0.0 else np.ones_like(t)
    return np.asarray(np.exp(-((t / tau) ** shape)) * rise, dtype=np.float64)


def _drive(values: FloatArray, amount: float) -> FloatArray:
    return np.asarray(np.tanh(amount * values) / np.tanh(amount), dtype=np.float64)


def _room(rng: Rng, dry: FloatArray, wet: float, decay: float) -> FloatArray:
    """Blend in a small space: the sound convolved with a decaying burst of noise."""

    if wet <= 0.0:
        return dry
    t = _time()[: LENGTH // 2]
    impulse = rng.standard_normal(t.size) * np.exp(-t / decay)
    impulse = np.asarray(_bandpass_short(impulse, 250.0, 9000.0), dtype=np.float64)
    impulse /= np.sqrt(np.sum(impulse**2)) + 1e-12
    size = LENGTH + impulse.size
    room = np.fft.irfft(np.fft.rfft(dry, size) * np.fft.rfft(impulse, size), size)[:LENGTH]
    return np.asarray((1.0 - wet) * dry + wet * room, dtype=np.float64)


def _bandpass_short(values: FloatArray, low: float, high: float) -> FloatArray:
    spectrum = np.fft.rfft(values)
    hertz = np.fft.rfftfreq(values.size, 1.0 / SAMPLE_RATE)
    ratio_low = np.maximum(hertz, 1e-3) / low
    spectrum *= ratio_low**2 / np.sqrt(1.0 + ratio_low**4) / np.sqrt(1.0 + (hertz / high) ** 4)
    return np.asarray(np.fft.irfft(spectrum, values.size), dtype=np.float64)


def _finish(values: FloatArray) -> FloatArray:
    """Remove rumble below the range of a speaker, fade the end gently, set the peak to 1."""

    out = _filter(values, _highpass_response(22.0, 2))
    fade = np.ones(LENGTH)
    tail = int(0.04 * SAMPLE_RATE)
    fade[-tail:] = 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, tail))
    return _peak(out * fade)


def kick(rng: Rng) -> FloatArray:
    """A sine that falls in pitch, with a decay, a knock, a click and some drive."""

    t = _time()
    family = rng.choice(["punch", "sub", "thud"], p=[0.45, 0.3, 0.25])
    if family == "sub":
        end = _log_uniform(rng, 36.0, 55.0)
        drop = rng.uniform(1.3, 3.0)
        pitch_tau = _log_uniform(rng, 0.02, 0.07)
        tau = _log_uniform(rng, 0.18, 0.4)
    elif family == "thud":
        end = _log_uniform(rng, 48.0, 85.0)
        drop = rng.uniform(1.5, 3.5)
        pitch_tau = _log_uniform(rng, 0.01, 0.035)
        tau = _log_uniform(rng, 0.05, 0.14)
    else:
        end = _log_uniform(rng, 42.0, 70.0)
        drop = rng.uniform(2.5, 7.0)
        pitch_tau = _log_uniform(rng, 0.006, 0.03)
        tau = _log_uniform(rng, 0.08, 0.22)
    pitch = end * (1.0 + drop * np.exp(-t / pitch_tau))
    phase = 2.0 * np.pi * np.cumsum(pitch) / SAMPLE_RATE + rng.uniform(0.0, 0.5 * np.pi)
    body = np.sin(phase) * _envelope(t, tau, rng.uniform(0.85, 1.3))
    knock = rng.uniform(0.0, 0.4) * np.sin(2.0 * phase) * _envelope(t, tau * 0.35)
    click_level = rng.uniform(0.0, 0.7) ** 2
    click = _bandpass(_noise(rng), rng.uniform(900.0, 2500.0), rng.uniform(4000.0, 12000.0))
    click = _peak(click) * _envelope(t, rng.uniform(0.0015, 0.006)) * click_level
    beater = np.sin(2.0 * np.pi * rng.uniform(1200.0, 3200.0) * t) * _envelope(t, 0.0025)
    beater *= rng.uniform(0.0, 0.25) * click_level
    mix = body + knock + click + beater
    mix = _drive(mix, _log_uniform(rng, 1.0, 6.0))
    return _finish(mix)


def _clap(rng: Rng) -> FloatArray:
    """Three to five bursts of band noise then a longer one: hands, not a drum skin."""

    t = _time()
    out = np.zeros(LENGTH)
    centre = _log_uniform(rng, 900.0, 2400.0)
    base = _bandpass(_noise(rng), centre * 0.55, centre * rng.uniform(2.5, 5.0))
    bursts = int(rng.integers(3, 6))
    gap = rng.uniform(0.007, 0.016)
    for index in range(bursts):
        shift = int(index * gap * SAMPLE_RATE * rng.uniform(0.8, 1.2))
        last = index == bursts - 1
        tau = rng.uniform(0.04, 0.16) if last else rng.uniform(0.004, 0.012)
        burst = np.roll(base, int(rng.integers(0, LENGTH))) * _envelope(t, tau)
        out[shift:] += burst[: LENGTH - shift] * (1.0 if last else rng.uniform(0.5, 1.0))
    return out


def snare(rng: Rng) -> FloatArray:
    """The backbeat voice: a tuned shell and noise wires, or a clap, or a rim."""

    t = _time()
    family = rng.choice(["snare", "clap", "rim"], p=[0.6, 0.28, 0.12])
    if family == "clap":
        mix = _clap(rng)
        mix = _drive(_peak(mix), rng.uniform(1.0, 3.0))
        mix = _room(rng, mix, rng.uniform(0.05, 0.45), rng.uniform(0.04, 0.22))
        return _finish(mix)
    if family == "rim":
        tone_hz = _log_uniform(rng, 380.0, 900.0)
        tone = np.sin(2.0 * np.pi * tone_hz * t) + 0.6 * np.sin(2.0 * np.pi * tone_hz * 1.83 * t)
        tone *= _envelope(t, rng.uniform(0.006, 0.02))
        snap = _bandpass(_noise(rng), 1800.0, rng.uniform(6000.0, 12000.0))
        snap = _peak(snap) * _envelope(t, rng.uniform(0.004, 0.012)) * rng.uniform(0.3, 1.0)
        mix = _drive(tone + snap, rng.uniform(1.0, 3.0))
        mix = _room(rng, mix, rng.uniform(0.0, 0.3), rng.uniform(0.03, 0.15))
        return _finish(mix)
    base = _log_uniform(rng, 135.0, 270.0)
    sweep = 1.0 + rng.uniform(0.1, 0.7) * np.exp(-t / rng.uniform(0.008, 0.03))
    phase = 2.0 * np.pi * np.cumsum(base * sweep) / SAMPLE_RATE
    shell = np.sin(phase) + rng.uniform(0.2, 0.7) * np.sin(phase * rng.uniform(1.5, 2.4))
    shell *= _envelope(t, _log_uniform(rng, 0.03, 0.13), rng.uniform(0.9, 1.3))
    wires = _bandpass(_noise(rng), _log_uniform(rng, 250.0, 1500.0), rng.uniform(5500.0, 16000.0))
    wires = _peak(wires)
    quick = _envelope(t, _log_uniform(rng, 0.03, 0.09))
    slow = _envelope(t, _log_uniform(rng, 0.1, 0.3))
    wires *= (1.0 - rng.uniform(0.0, 0.5)) * quick + rng.uniform(0.0, 0.5) * slow
    crack = _peak(_bandpass(_noise(rng), 2500.0, 12000.0)) * _envelope(t, 0.002)
    mix = (
        rng.uniform(0.25, 1.0) * shell
        + rng.uniform(0.4, 1.2) * wires
        + rng.uniform(0.0, 0.7) * crack
    )
    mix = _drive(_peak(mix), _log_uniform(rng, 1.0, 4.0))
    mix = _room(rng, mix, rng.uniform(0.0, 0.35), rng.uniform(0.04, 0.25))
    return _finish(mix)


def hat(rng: Rng) -> FloatArray:
    """Metal partials plus hiss, with a tight, closed or open decay."""

    t = _time()
    kind = rng.choice(["tight", "closed", "open"], p=[0.2, 0.45, 0.35])
    tau = {
        "tight": _log_uniform(rng, 0.005, 0.016),
        "closed": _log_uniform(rng, 0.014, 0.05),
        "open": _log_uniform(rng, 0.1, 0.4),
    }[str(kind)]
    stretch = rng.uniform(0.8, 1.45)
    metal = np.zeros(LENGTH)
    for ratio in (205.3, 304.4, 369.6, 522.7, 540.0, 800.0):
        metal += np.sign(np.sin(2.0 * np.pi * ratio * stretch * t + rng.uniform(0.0, 6.28)))
    metal = _peak(_bandpass(metal, _log_uniform(rng, 3500.0, 9000.0), 19000.0, 3))
    hiss = _peak(
        _bandpass(_noise(rng), _log_uniform(rng, 3000.0, 9500.0), rng.uniform(11000, 20000))
    )
    mix = rng.uniform(0.0, 1.0) * metal + rng.uniform(0.2, 1.0) * hiss
    body = _envelope(t, tau, rng.uniform(0.8, 1.2), attack=rng.uniform(0.0002, 0.0015))
    if kind == "open":
        body = 0.55 * body + 0.45 * _envelope(t, tau * rng.uniform(0.15, 0.4))
    mix = mix * body
    mix = _room(rng, mix, rng.uniform(0.0, 0.25), rng.uniform(0.03, 0.12))
    return _finish(mix)


VOICES = {"kick": kick, "snare": snare, "hat": hat}


def make_corpus(rng: Rng, per_class: int) -> tuple[FloatArray, npt.NDArray[np.int64]]:
    """Return ``per_class`` sounds for each class (rows) and their class numbers."""

    sounds = np.empty((per_class * len(CLASSES), LENGTH))
    labels = np.empty(per_class * len(CLASSES), dtype=np.int64)
    row = 0
    for number, name in enumerate(CLASSES):
        for _ in range(per_class):
            sounds[row] = VOICES[name](rng)
            labels[row] = number
            row += 1
    return sounds, labels
