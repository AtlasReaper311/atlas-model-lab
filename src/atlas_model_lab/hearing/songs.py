"""Whole mini-songs for training, so the network meets music the way it will be used.

A song is a drum pattern (kicks, snares or claps, hats from loud to barely there) over a
bass line, a held pad, synth plucks and the odd riser or bell, each on its own bus with its
own room, with the music ducking under the kick. Every drum hit is written down as it is
placed, so each onset the detector finds in the song can be labelled from the truth.

Voices come from a pool made once per process, so a song costs milliseconds to mix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from atlas_model_lab.hearing import synth
from atlas_model_lab.hearing.features import SAMPLE_RATE, FloatArray

Rng = np.random.Generator
POOL_SIZE = 120


@dataclass(slots=True)
class Pool:
    voices: dict[str, list[FloatArray]]

    def pick(self, rng: Rng, name: str) -> FloatArray:
        choices = self.voices[name]
        return choices[int(rng.integers(len(choices)))]


def make_pool(seed: int, size: int = POOL_SIZE) -> Pool:
    """Render ``size`` random variants of every voice."""

    rng = np.random.default_rng(seed)
    makers = {
        "kick": synth.kick,
        "snare": synth.snare,
        "hat": synth.hat,
        "pluck": synth.pluck,
        "buzz": synth.buzz,
        "bass": synth.bass,
        "bell": synth.bell,
        "pad": synth.pad,
        "rush": synth.rush,
    }
    return Pool({name: [maker(rng) for _ in range(size)] for name, maker in makers.items()})


def _add(bus: FloatArray, sound: FloatArray, start: int, gain: float) -> None:
    lo, hi = max(start, 0), min(start + sound.size, bus.size)
    if hi > lo:
        bus[lo:hi] += gain * sound[lo - start : hi - start]


def _kick_patterns(rng: Rng) -> tuple[int, ...]:
    fixed = [(0, 4, 8, 12), (0, 6, 8, 14), (0, 3, 8, 10, 14), (0, 8), (0, 4, 8, 11), (0, 10)]
    if rng.random() < 0.7:
        return fixed[int(rng.integers(len(fixed)))]
    extra = rng.choice(np.arange(1, 16), size=int(rng.integers(1, 5)), replace=False)
    return (0, *sorted(int(x) for x in extra))


def make_song(
    rng: Rng, pool: Pool, seconds: float = 14.0
) -> tuple[FloatArray, list[tuple[float, str]]]:
    """Mix one song and return ``(audio, [(time, drum), ...])``."""

    length = int(seconds * SAMPLE_RATE)
    drums = np.zeros(length)
    music = np.zeros(length)
    events: list[tuple[float, str]] = []
    bpm = rng.uniform(72.0, 165.0)
    step = 60.0 / bpm / 4.0
    swing = rng.uniform(0.0, 0.25) * step if rng.random() < 0.3 else 0.0

    kicks = _kick_patterns(rng)
    snare_steps = [(4, 12), (8,), (4, 12), ()][int(rng.integers(4))]
    hat_mode = int(rng.integers(4))  # 8ths, 16ths, offbeats, random sparse
    kick_gain, snare_gain = rng.uniform(0.5, 1.0), rng.uniform(0.25, 0.9)
    hat_gain = float(np.exp(rng.uniform(np.log(0.04), np.log(0.6))))
    open_hats = rng.random() < 0.5
    rng.integers(0, 12)  # unused draw, kept so seeded songs stay the same
    arp_every = int(rng.choice([1, 2, 2, 4]))
    music_level = rng.uniform(0.4, 1.4)
    pad_level = rng.uniform(0.05, 0.9)
    arp_level = rng.uniform(0.1, 0.9)
    bass_level = rng.uniform(0.0, 0.8)
    kick_times: list[float] = []

    for index in range(int((seconds - 0.8) / step)):
        pos = index % 16
        t = 0.3 + index * step + (swing if index % 2 else 0.0)
        start = int(t * SAMPLE_RATE)
        jitter = float(rng.uniform(-0.002, 0.002))

        def drum(name: str, gain: float, when: float = t, jitter: float = jitter) -> None:
            _add(drums, pool.pick(rng, name), int((when + jitter) * SAMPLE_RATE), gain)
            events.append((when + jitter, name))

        if pos in kicks:
            drum("kick", kick_gain * rng.uniform(0.7, 1.0))
            kick_times.append(t)
        elif pos == 15 and rng.random() < 0.15:
            drum("kick", kick_gain * 0.4)
            kick_times.append(t)
        if pos in snare_steps:
            drum("snare", snare_gain * rng.uniform(0.7, 1.0))
        play_hat = (
            (hat_mode == 0 and pos % 2 == 0)
            or hat_mode == 1
            or (hat_mode == 2 and pos % 4 == 2)
            or (hat_mode == 3 and rng.random() < 0.45)
        )
        if play_hat and not (open_hats and pos % 8 == 6 and rng.random() < 0.5):
            drum("hat", hat_gain * rng.uniform(0.5, 1.2))
        if pos % 2 == 0 and bass_level > 0.05:
            _add(music, pool.pick(rng, "bass"), start, bass_level * rng.uniform(0.6, 1.0))
        if index % arp_every == 0 and rng.random() < 0.9:
            voice = "buzz" if rng.random() < 0.6 else "pluck"
            _add(music, pool.pick(rng, voice), start, arp_level * rng.uniform(0.5, 1.0))
        if pos == 0 and index // 16 % 4 == 0 and rng.random() < 0.4:
            _add(music, pool.pick(rng, "bell"), start, 0.5 * rng.uniform(0.3, 1.0))
        if pos == 0 and index // 16 % 4 == 3 and rng.random() < 0.5:
            _add(
                music, pool.pick(rng, "rush"), start - int(rng.uniform(0.5, 2.0) * SAMPLE_RATE), 0.6
            )
        if pos == 0 and index // 16 % 2 == 0 and pad_level > 0.05:
            _add(music, pool.pick(rng, "pad"), start, pad_level * rng.uniform(0.5, 1.0))

    pump = np.ones(length)
    depth = rng.uniform(0.0, 0.8)
    envelope = np.exp(-np.arange(int(0.3 * SAMPLE_RATE)) / (0.1 * SAMPLE_RATE))
    for time in kick_times:
        lo = int(time * SAMPLE_RATE)
        hi = min(length, lo + envelope.size)
        pump[lo:hi] = np.minimum(pump[lo:hi], 1.0 - depth * envelope[: hi - lo])
    music *= pump * music_level

    mix = synth.reverb(rng, drums, rng.uniform(0.0, 0.4)) + synth.reverb(
        rng, music, rng.uniform(0.0, 0.5)
    )
    mix += rng.standard_normal(length) * rng.uniform(0.0, 0.003)
    peak = float(np.abs(mix).max())
    if peak > 0.0:
        mix = np.tanh(1.3 * mix / peak) * rng.uniform(0.3, 0.95)
    return np.asarray(mix, dtype=np.float64), events
