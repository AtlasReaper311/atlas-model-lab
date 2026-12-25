"""Make drum sounds out of maths, so the network has something to learn from.

Every sound here is built from sine waves, noise and decay curves. There are no
recordings and no one else's samples. Each call draws new random settings (pitch,
decay, brightness, loudness), so the network sees thousands of different kicks,
snares and hats instead of one.

Three voices matter (``DRUMS``). Everything else (plucks, bass, bells, pads, rushes
of noise) is a "not a drum" voice. Those teach the network to stay quiet when music
starts a note that is not a drum hit.
"""

from __future__ import annotations

import numpy as np

from atlas_model_lab.hearing.features import SAMPLE_RATE, FloatArray

DRUMS = ("kick", "snare", "hat")
Rng = np.random.Generator


def _time(seconds: float) -> FloatArray:
    return np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE


def _band_noise(rng: Rng, length: int, low: float, high: float) -> FloatArray:
    """White noise kept between two frequencies, by zeroing the rest of its spectrum."""

    spectrum = np.fft.rfft(rng.standard_normal(length))
    hertz = np.fft.rfftfreq(length, 1.0 / SAMPLE_RATE)
    spectrum[(hertz < low) | (hertz > high)] = 0.0
    out = np.fft.irfft(spectrum, length)
    return np.asarray(out / (np.abs(out).max() + 1e-12), dtype=np.float64)


def _soft_highpass_noise(rng: Rng, length: int, cutoff: float) -> FloatArray:
    """Noise tilted upward from ``cutoff`` at a gentle 6 dB per octave, like a one-pole filter."""

    spectrum = np.fft.rfft(rng.standard_normal(length))
    hertz = np.fft.rfftfreq(length, 1.0 / SAMPLE_RATE)
    spectrum *= (hertz / cutoff) / np.sqrt(1.0 + (hertz / cutoff) ** 2)
    out = np.fft.irfft(spectrum, length)
    return np.asarray(out / (np.abs(out).max() + 1e-12), dtype=np.float64)


def kick(rng: Rng) -> FloatArray:
    """A sine that falls in pitch, with a fast decay and sometimes a click and some drive."""

    t = _time(0.55)
    end = rng.uniform(38.0, 72.0)
    pitch = end + end * rng.uniform(1.5, 4.5) * np.exp(-t / rng.uniform(0.012, 0.05))
    body = np.sin(2 * np.pi * np.cumsum(pitch) / SAMPLE_RATE)
    body *= np.exp(-t / rng.uniform(0.07, 0.28))
    click = _band_noise(rng, t.size, 800.0, 6000.0) * np.exp(-t / 0.004) * rng.uniform(0.0, 0.5)
    drive = rng.uniform(1.0, 3.5)
    return np.asarray(np.tanh(drive * (body + click)) / np.tanh(drive), dtype=np.float64)


def clap(rng: Rng) -> FloatArray:
    """Two to four quick bursts of noise, then a longer one: hands, not a drum skin."""

    t = _time(0.4)
    out = np.zeros_like(t)
    cutoff = rng.uniform(700.0, 2500.0)
    bursts = int(rng.integers(2, 5))
    gap = rng.uniform(0.006, 0.016)
    for index in range(bursts):
        shift = int(index * gap * SAMPLE_RATE)
        tail = rng.uniform(0.02, 0.1) if index == bursts - 1 else rng.uniform(0.005, 0.014)
        burst = _soft_highpass_noise(rng, t.size, cutoff) * np.exp(-t / tail)
        out[shift:] += burst[: t.size - shift]
    return np.asarray(out / (np.abs(out).max() + 1e-12), dtype=np.float64)


def snare(rng: Rng) -> FloatArray:
    """The backbeat voice. Mostly a short tone plus noise wires; sometimes a clap."""

    if rng.random() < 0.3:
        return clap(rng)
    t = _time(0.4)
    base = rng.uniform(150.0, 270.0)
    tone = np.sin(2 * np.pi * base * t) + 0.5 * np.sin(2 * np.pi * base * rng.uniform(1.5, 2.4) * t)
    tone *= np.exp(-t / rng.uniform(0.03, 0.1))
    wires = _band_noise(rng, t.size, rng.uniform(300.0, 2500.0), rng.uniform(5000.0, 10000.0))
    wires *= np.exp(-t / rng.uniform(0.05, 0.2))
    out = rng.uniform(0.2, 1.0) * tone + rng.uniform(0.5, 1.2) * wires
    return np.asarray(out / (np.abs(out).max() + 1e-12), dtype=np.float64)


def hat(rng: Rng) -> FloatArray:
    """Bright noise with a very short decay (closed) or a longer one (open)."""

    t = _time(0.6)
    opened = rng.random() < 0.3
    if rng.random() < 0.5:
        out = _soft_highpass_noise(rng, t.size, rng.uniform(2500.0, 9000.0))
    else:
        metal = np.zeros_like(t)
        base = rng.uniform(250.0, 520.0)
        for ratio in (1.0, 1.34, 1.7, 2.13, 2.71, 3.43):
            metal += np.sign(np.sin(2 * np.pi * base * ratio * t + rng.uniform(0, 6.28)))
        shimmer = _band_noise(rng, t.size, rng.uniform(3500.0, 7000.0), 10500.0)
        mix = rng.uniform(0.2, 1.0)
        out = mix * shimmer * np.abs(metal) / 3.0 + (1.0 - mix) * _band_noise(
            rng, t.size, rng.uniform(3500.0, 8000.0), 10500.0
        )
    decay = rng.uniform(0.06, 0.4) if opened else rng.uniform(0.008, 0.07)
    out = out * np.exp(-t / decay)
    return np.asarray(out / (np.abs(out).max() + 1e-12), dtype=np.float64)


def pluck(rng: Rng) -> FloatArray:
    t = _time(0.7)
    f0 = 440.0 * 2.0 ** ((rng.uniform(38, 90) - 69.0) / 12.0)
    out = np.zeros_like(t)
    for harmonic in range(1, 8):
        if f0 * harmonic < SAMPLE_RATE / 2.2:
            out += np.sin(2 * np.pi * f0 * harmonic * t) / harmonic ** rng.uniform(0.8, 2.0)
    out *= np.exp(-t / rng.uniform(0.08, 0.5))
    return np.asarray(out / (np.abs(out).max() + 1e-12), dtype=np.float64)


def buzz(rng: Rng) -> FloatArray:
    """A bright synth note: stacked harmonics with a filter that closes as it fades.

    Real music is full of these, and their broad, noisy-looking spectrum is the easiest thing
    to mistake for a snare or a hat. The shape varies: sawtooth, square or pulse, one or two
    detuned oscillators, and a filter that rolls off gently (6 dB an octave, like a one-pole
    filter) or steeply.
    """

    t = _time(0.8)
    f0 = 440.0 * 2.0 ** ((rng.uniform(33, 88) - 69.0) / 12.0)
    open_hz = rng.uniform(1500.0, 10000.0)
    cutoff = 300.0 + open_hz * np.exp(-t * rng.uniform(4.0, 40.0))
    shape = int(rng.integers(3))  # 0 saw, 1 square, 2 pulse
    gentle = rng.random() < 0.6
    detune = rng.uniform(0.0, 0.01)
    out = np.zeros_like(t)
    for harmonic in range(1, int(10000.0 / f0) + 1):
        if shape == 1 and harmonic % 2 == 0:
            continue
        weight = 1.0 / harmonic
        if shape == 2:
            weight *= abs(np.sin(np.pi * harmonic * 0.2)) + 0.05
        ratio = f0 * harmonic / cutoff
        rolloff = 1.0 / np.sqrt(1.0 + ratio**2) if gentle else np.exp(-ratio)
        for shift in (1.0, 1.0 + detune) if detune > 0.001 else (1.0,):
            phase = rng.uniform(0.0, 6.28)
            out += weight * rolloff * np.sin(2 * np.pi * f0 * shift * harmonic * t + phase)
    out *= np.minimum(t / 0.002, 1.0) * np.exp(-t * rng.uniform(2.0, 12.0))
    if rng.random() < 0.3:  # an echo of the note, as delay pedals and sends give
        delay = int(rng.uniform(0.15, 0.4) * SAMPLE_RATE)
        out[delay:] += rng.uniform(0.2, 0.5) * out[:-delay]
    return np.asarray(out / (np.abs(out).max() + 1e-12), dtype=np.float64)


def bass(rng: Rng) -> FloatArray:
    t = _time(0.7)
    f0 = 440.0 * 2.0 ** ((rng.uniform(24, 48) - 69.0) / 12.0)
    out = np.sin(2 * np.pi * f0 * t) + rng.uniform(0.0, 0.5) * np.sin(4 * np.pi * f0 * t)
    attack = np.minimum(t / rng.uniform(0.004, 0.03), 1.0)
    out *= attack * np.exp(-t / rng.uniform(0.15, 0.7))
    return np.asarray(out / (np.abs(out).max() + 1e-12), dtype=np.float64)


def bell(rng: Rng) -> FloatArray:
    t = _time(0.9)
    f0 = 440.0 * 2.0 ** ((rng.uniform(60, 96) - 69.0) / 12.0)
    modulation = rng.uniform(1.0, 3.5) * np.sin(2 * np.pi * f0 * rng.uniform(1.0, 3.5) * t)
    out = np.sin(2 * np.pi * f0 * t + modulation * np.exp(-t / 0.3))
    out *= np.exp(-t / rng.uniform(0.2, 0.8))
    return np.asarray(out / (np.abs(out).max() + 1e-12), dtype=np.float64)


def pad(rng: Rng) -> FloatArray:
    """A slow chord that swells in: it changes the sound but has no sharp start."""

    t = _time(1.2)
    root = rng.uniform(40, 62)
    out = np.zeros_like(t)
    for interval in rng.choice([0, 3, 4, 7, 10, 12], size=3, replace=False):
        f0 = 440.0 * 2.0 ** ((root + interval - 69.0) / 12.0)
        for detune in (-0.004, 0.004):
            out += np.sin(2 * np.pi * f0 * (1 + detune) * t) + 0.3 * np.sin(
                4 * np.pi * f0 * (1 + detune) * t
            )
    out *= np.minimum(t / rng.uniform(0.15, 0.7), 1.0)
    return np.asarray(out / (np.abs(out).max() + 1e-12), dtype=np.float64)


def rush(rng: Rng) -> FloatArray:
    """A sweep of noise that is not a drum: a riser, breath or soft click."""

    t = _time(0.6)
    low = rng.uniform(100.0, 3000.0)
    out = _band_noise(rng, t.size, low, low * rng.uniform(1.5, 4.0))
    out *= np.minimum(t / rng.uniform(0.01, 0.3), 1.0) * np.exp(-t / rng.uniform(0.1, 0.5))
    return np.asarray(out, dtype=np.float64)


OTHER_ONSETS = (pluck, bass, bell, rush, buzz, buzz)  # non-drum sounds that start sharply
VOICES = {"kick": kick, "snare": snare, "hat": hat}


def reverb(rng: Rng, dry: FloatArray, wet: float) -> FloatArray:
    """Blend in a room: the sound convolved with a decaying burst of noise."""

    if wet <= 0.0:
        return dry
    t = _time(0.5)
    impulse = rng.standard_normal(t.size) * np.exp(-t / rng.uniform(0.04, 0.3))
    impulse /= np.sqrt(np.sum(impulse**2))
    size = dry.size + impulse.size
    room = np.fft.irfft(np.fft.rfft(dry, size) * np.fft.rfft(impulse, size), size)[: dry.size]
    return np.asarray((1.0 - wet) * dry + wet * room, dtype=np.float64)


def _place(canvas: FloatArray, sound: FloatArray, start: int, gain: float) -> None:
    lo, hi = max(start, 0), min(start + sound.size, canvas.size)
    if hi > lo:
        canvas[lo:hi] += gain * sound[lo - start : hi - start]


def scene(
    rng: Rng,
    *,
    hits: tuple[str, ...],
    onset_seconds: float = 0.14,
    length_seconds: float = 0.7,
) -> FloatArray:
    """Mix one moment of music: the named drums at ``onset_seconds`` over a random backdrop.

    With no drums named, a non-drum note starts at the onset instead, so the network
    also meets onsets that are not drums. The backdrop can hold earlier drum hits,
    later drum hits, a held chord, a bass note and a little hiss.
    """

    length = int(length_seconds * SAMPLE_RATE)
    canvas = np.zeros(length)
    onset = int(onset_seconds * SAMPLE_RATE)

    if rng.random() < 0.6:
        _place(canvas, pad(rng), -int(rng.uniform(0, 0.5) * SAMPLE_RATE), rng.uniform(0.02, 0.5))
    if rng.random() < 0.3:
        _place(canvas, bass(rng), -int(rng.uniform(0, 0.4) * SAMPLE_RATE), rng.uniform(0.05, 0.6))
    for _ in range(int(rng.choice([0, 1, 2], p=[0.4, 0.4, 0.2]))):
        previous = reverb(rng, VOICES[str(rng.choice(DRUMS))](rng), rng.uniform(0, 0.4))
        before = onset - int(rng.uniform(0.06, 0.4) * SAMPLE_RATE)
        _place(canvas, previous, before, rng.uniform(0.1, 0.9))
    if rng.random() < 0.3:
        later = onset + int(rng.uniform(0.1, 0.4) * SAMPLE_RATE)
        _place(canvas, VOICES[str(rng.choice(DRUMS))](rng), later, rng.uniform(0.1, 0.9))
    if rng.random() < 0.3:
        _place(
            canvas,
            rush(rng),
            onset - int(rng.uniform(0.0, 0.3) * SAMPLE_RATE),
            rng.uniform(0.02, 0.3),
        )

    wet = rng.uniform(0.0, 0.5) if rng.random() < 0.7 else 0.0
    if hits:
        for name in hits:
            jitter = int(rng.uniform(-0.003, 0.003) * SAMPLE_RATE)
            _place(
                canvas, reverb(rng, VOICES[name](rng), wet), onset + jitter, rng.uniform(0.15, 1.0)
            )
    # Real music starts notes on the beat too. A note that begins with the drum, or alone, is
    # the main thing the network must learn to ignore. Two at once is common.
    tonal = int(rng.choice([0, 1, 2], p=[0.2, 0.55, 0.25])) if hits else int(rng.integers(1, 3))
    for _ in range(tonal):
        voice = OTHER_ONSETS[int(rng.integers(len(OTHER_ONSETS)))]
        jitter = int(rng.uniform(-0.004, 0.004) * SAMPLE_RATE)
        _place(canvas, reverb(rng, voice(rng), wet), onset + jitter, rng.uniform(0.08, 0.9))

    canvas += rng.standard_normal(length) * rng.uniform(0.0, 0.004)
    peak = np.abs(canvas).max()
    return np.asarray(canvas / peak * rng.uniform(0.25, 0.95) if peak > 0 else canvas)
