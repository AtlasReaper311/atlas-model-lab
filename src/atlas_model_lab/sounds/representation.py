"""Turn a drum hit into numbers a small network can learn, and numbers back into a drum hit.

A drum hit is 22,016 air-pressure numbers (half a second at 44.1 kHz). That is far too much
for a small network, and most of it is noise that is different every time. So the hit is
split in two, because the two halves behave differently:

* **The tone** (everything below about 330 Hz: a kick's thump, a snare's shell). Predicting
  a 60 Hz waveform sample by sample fails, because being a fraction of a hertz out turns
  into a completely different wave after twenty cycles, and the network can only ever
  blur it. So the tone is described the way a synth would: a pitch curve and a loudness
  curve, 32 points each, over the first half second. A sine wave is drawn from them.
* **The air** (everything above that: clicks, wires, hats). It is noise, and no network can
  or should predict noise sample by sample. What matters is how loud each band of pitch is
  and how that changes over time, so that is what is learned: a 28 band by 44 step map of
  loudness in decibels. Noise is shaped to that map when the sound is made again.

``analyse`` makes the numbers, ``render`` makes the sound. ``render`` is deterministic for a
given random generator, and the browser page runs the same arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from atlas_model_lab.sounds.drums import DECIMATION, LENGTH, SAMPLE_RATE

FloatArray = npt.NDArray[np.float64]

N_FFT = 512
HOP = 128
N_BANDS = 28
N_STEPS = 44
BAND_LOW_HZ = 300.0
BAND_HIGH_HZ = 19_000.0
TIME_WARP = 3.0  # more steps early in the hit, where a click or a hat's start lives
FLOOR_DB = -80.0
DB_CENTRE = -40.0
DB_SPREAD = 30.0
TONE_STEPS = 32
TONE_WARP = 3.0
TONE_PITCH_CENTRE = np.log(90.0)
TONE_PITCH_SPREAD = 0.6
TONE_DB_CENTRE = -35.0
TONE_DB_SPREAD = 25.0
TONE_FLOOR_DB = -70.0
TONE_GATE_DB = -66.0  # below this the tone is switched off (4 dB fade up to it)
TONE_DRIVE_CENTRE = np.log(2.0)
TONE_DRIVE_SPREAD = 1.0
TONE_START_PHASE = np.pi / 3
RING_CENTRE = 0.3
RING_SPREAD = 0.3
RING_GAIN = 3.0  # the network averages ring toward the middle, so it is turned up on the way out
METAL_RATIOS = (205.3, 304.4, 369.6, 522.7, 540.0, 800.0)
TONE_ATTACK = 0.0005
PITCH_MIN_HZ = 20.0
PITCH_MAX_HZ = 450.0
SPLIT_START_HZ = 260.0  # below this the weight is all "low"; above SPLIT_END_HZ all "air"
SPLIT_END_HZ = 400.0
OUTPUT_PEAK = 0.89  # -1 dBFS

N_CURVES = 3 * TONE_STEPS  # pitch, loudness, drive
N_TONE = N_CURVES + 1  # and one number for how metallic the air is
N_HIGH = N_BANDS * N_STEPS
N_FEATURES = N_TONE + N_HIGH


def _frame_count() -> int:
    return LENGTH // HOP + 1


def _window() -> FloatArray:
    return np.asarray(np.hanning(N_FFT + 1)[:-1], dtype=np.float64)


def low_response(length: int = LENGTH) -> FloatArray:
    """Gain (1 below 260 Hz, 0 above 400 Hz, a raised cosine between) for the weight."""

    hertz = np.fft.rfftfreq(length, 1.0 / SAMPLE_RATE)
    ramp = np.clip((hertz - SPLIT_START_HZ) / (SPLIT_END_HZ - SPLIT_START_HZ), 0.0, 1.0)
    return np.asarray(0.5 + 0.5 * np.cos(np.pi * ramp), dtype=np.float64)


def band_centres() -> FloatArray:
    return np.asarray(np.geomspace(BAND_LOW_HZ, BAND_HIGH_HZ, N_BANDS), dtype=np.float64)


def step_times() -> FloatArray:
    """Seconds at which the 44 steps sit: close together at the start, wider later."""

    unit = np.arange(N_STEPS) / (N_STEPS - 1)
    grown = (np.exp(TIME_WARP * unit) - 1.0) / (np.exp(TIME_WARP) - 1.0)
    return np.asarray(grown * (LENGTH / SAMPLE_RATE), dtype=np.float64)


def _triangles(positions: FloatArray, centres: FloatArray, half_widths: FloatArray) -> FloatArray:
    weights = np.maximum(
        0.0, 1.0 - np.abs(positions[None, :] - centres[:, None]) / half_widths[:, None]
    )
    return np.asarray(weights / (weights.sum(axis=1, keepdims=True) + 1e-12), dtype=np.float64)


def band_pooling() -> FloatArray:
    """Matrix (bands, bins) that averages the power of nearby FFT bins into each band."""

    hertz = np.fft.rfftfreq(N_FFT, 1.0 / SAMPLE_RATE)
    centres = band_centres()
    return _triangles(hertz, centres, np.maximum(centres * 0.16, 95.0))


def step_pooling() -> FloatArray:
    """Matrix (steps, frames) that averages the power of nearby frames into each step."""

    frames = np.arange(_frame_count()) * HOP / SAMPLE_RATE
    centres = step_times()
    gaps = np.gradient(centres)
    return _triangles(frames, centres, np.maximum(gaps * 1.2, HOP / SAMPLE_RATE * 1.1))


def band_spreading() -> FloatArray:
    """Matrix (bins, bands) that spreads band loudness back over FFT bins, smoothly in pitch."""

    hertz = np.maximum(np.fft.rfftfreq(N_FFT, 1.0 / SAMPLE_RATE), 1.0)
    centres = band_centres()
    spread = np.zeros((hertz.size, N_BANDS))
    position = np.clip(
        np.interp(np.log(hertz), np.log(centres), np.arange(N_BANDS)), 0.0, N_BANDS - 1.0
    )
    lower = np.minimum(np.floor(position).astype(int), N_BANDS - 2)
    fraction = position - lower
    spread[np.arange(hertz.size), lower] = 1.0 - fraction
    spread[np.arange(hertz.size), lower + 1] = fraction
    return spread


def air_response() -> FloatArray:
    """Per-bin gain that keeps made noise out of the range the weight already covers."""

    hertz = np.fft.rfftfreq(N_FFT, 1.0 / SAMPLE_RATE)
    ramp = np.clip((hertz - SPLIT_START_HZ) / (SPLIT_END_HZ - SPLIT_START_HZ), 0.0, 1.0)
    return np.asarray(0.5 - 0.5 * np.cos(np.pi * ramp), dtype=np.float64)


def _frames(values: FloatArray) -> FloatArray:
    """Overlapping windows of a signal (or a batch of signals), centred on every HOP."""

    padded = np.pad(values, [(0, 0)] * (values.ndim - 1) + [(N_FFT // 2, N_FFT // 2)])
    starts = np.arange(_frame_count()) * HOP
    index = starts[:, None] + np.arange(N_FFT)[None, :]
    return np.asarray(padded[..., index] * _window(), dtype=np.float64)


def split(sounds: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return (tone band at 1,378 Hz, air at full rate) for one sound or a batch.

    The filter runs on a zero-padded copy so the thump at the start of a hit cannot ring
    round to the end (a plain FFT filter wraps around and puts a burst at the tail).
    """

    size = 2 * LENGTH
    response = low_response(size)
    padded = np.fft.irfft(np.fft.rfft(sounds, size, axis=-1) * response, size, axis=-1)
    low_full = padded[..., :LENGTH]
    return np.asarray(low_full[..., ::DECIMATION], dtype=np.float64), np.asarray(
        sounds - low_full, dtype=np.float64
    )


def air_map_db(air: FloatArray) -> FloatArray:
    """Loudness of the air in decibels: (..., 44 steps, 28 bands).

    Unit white noise reads 0 dB in every band, so levels mean the same thing here and in
    ``render_air``.
    """

    frames = _frames(air)
    power = np.abs(np.fft.rfft(frames, axis=-1)) ** 2 / np.sum(_window() ** 2)
    banded = power @ band_pooling().T  # (..., frames, bands)
    stepped = np.einsum("sf,...fb->...sb", step_pooling(), banded)
    return np.asarray(np.clip(10.0 * np.log10(stepped + 1e-10), FLOOR_DB, None), dtype=np.float64)


def scale_map(db: FloatArray) -> FloatArray:
    return np.asarray((db - DB_CENTRE) / DB_SPREAD, dtype=np.float64)


def unscale_map(values: FloatArray) -> FloatArray:
    return np.asarray(values * DB_SPREAD + DB_CENTRE, dtype=np.float64)


def tone_times() -> FloatArray:
    """Seconds at which the 32 tone points sit: close together at the start of the hit."""

    unit = np.arange(TONE_STEPS) / (TONE_STEPS - 1)
    grown = (np.exp(TONE_WARP * unit) - 1.0) / (np.exp(TONE_WARP) - 1.0)
    return np.asarray(grown * (LENGTH / SAMPLE_RATE), dtype=np.float64)


def _smooth(values: FloatArray, width: int = 9) -> FloatArray:
    taps = np.hanning(width + 2)[1:-1]
    taps /= taps.sum()
    padded = np.pad(values, [(0, 0)] * (values.ndim - 1) + [(width // 2, width // 2)], mode="edge")
    out = np.zeros_like(values)
    for index, weight in enumerate(taps):
        out += weight * padded[..., index : index + values.shape[-1]]
    return out


def _drive_table() -> tuple[FloatArray, FloatArray]:
    """For a sine squashed by ``tanh(d sin) / tanh(d)``: its RMS (peak is 1) for each ``d``."""

    drive = np.geomspace(0.1, 14.0, 80)
    theta = np.linspace(0.0, 2.0 * np.pi, 512, endpoint=False)
    shaped = np.tanh(drive[:, None] * np.sin(theta)[None, :]) / np.tanh(drive)[:, None]
    return np.sqrt(np.mean(shaped**2, axis=1)), drive


def tone_curves(low: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Pitch (ln Hz), loudness (dB) and drive (ln d) of the strongest tone at the 32 points.

    The analytic signal (a signal plus its 90 degree twin, made with an FFT) turns a wave
    into a rotating arrow: the arrow's length is the loudness and how fast it turns is the
    pitch. Pitch is averaged with loudness as the weight, so quiet stretches cannot drag it
    around, and where there is no tone the last good pitch is held.
    """

    rate = SAMPLE_RATE / DECIMATION
    size = 2048
    spectrum = np.fft.fft(low, size, axis=-1)
    gain = np.zeros(size)
    gain[0], gain[size // 2] = 1.0, 1.0
    gain[1 : size // 2] = 2.0
    arrow = np.fft.ifft(spectrum * gain, axis=-1)[..., : low.shape[-1]]
    amplitude = np.abs(arrow)
    phase = np.unwrap(np.angle(arrow), axis=-1)
    turn = np.gradient(phase, axis=-1) * rate / (2.0 * np.pi)
    power = _smooth(amplitude**2)
    pitch = _smooth(amplitude**2 * turn) / (power + 1e-12)
    loudness = np.sqrt(power)
    # a pure sine has RMS 0.707 of its peak; a squashed one has more. That ratio gives the drive.
    width = 21  # about one period of a 70 Hz note
    padded = np.pad(
        np.abs(low), [(0, 0)] * (low.ndim - 1) + [(width // 2, width // 2)], mode="edge"
    )
    peak = np.max(np.stack([padded[..., k : k + low.shape[-1]] for k in range(width)]), axis=0)
    ratio = np.sqrt(_smooth(low**2, width)) / (peak + 1e-9)
    table_rms, table_drive = _drive_table()
    drive = np.log(np.interp(ratio, table_rms, table_drive))
    flat = pitch.reshape(-1, pitch.shape[-1])
    strong = loudness.reshape(-1, loudness.shape[-1]) > 10 ** (-55.0 / 20.0)
    positions = np.arange(flat.shape[-1])
    for row in range(flat.shape[0]):
        if strong[row].any():
            flat[row] = np.interp(positions, positions[strong[row]], flat[row][strong[row]])
        else:
            flat[row] = 100.0
    pitch = np.clip(flat.reshape(pitch.shape), PITCH_MIN_HZ, PITCH_MAX_HZ)
    where = np.minimum(tone_times() * rate, low.shape[-1] - 1.0)
    lower = np.minimum(np.floor(where).astype(int), low.shape[-1] - 2)
    fraction = where - lower

    def at(track: FloatArray) -> FloatArray:
        return np.asarray(
            track[..., lower] * (1.0 - fraction) + track[..., lower + 1] * fraction,
            dtype=np.float64,
        )

    db = np.clip(20.0 * np.log10(at(loudness) + 1e-9), TONE_FLOOR_DB, None)
    held = np.where(
        at(loudness) > 10 ** (-45.0 / 20.0), at(drive), np.log(2.0)
    )  # no tone, no drive to speak of
    return (
        np.asarray(np.log(at(pitch)), dtype=np.float64),
        np.asarray(db, dtype=np.float64),
        np.asarray(held, dtype=np.float64),
    )


def scale_tone(
    log_pitch: FloatArray, db: FloatArray, log_drive: FloatArray, ring: FloatArray
) -> FloatArray:
    return np.concatenate(
        [
            (log_pitch - TONE_PITCH_CENTRE) / TONE_PITCH_SPREAD,
            (db - TONE_DB_CENTRE) / TONE_DB_SPREAD,
            (log_drive - TONE_DRIVE_CENTRE) / TONE_DRIVE_SPREAD,
            ((ring - RING_CENTRE) / RING_SPREAD)[..., None],
        ],
        axis=-1,
    )


def unscale_tone(values: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Pitch (ln Hz), loudness (dB), drive (ln d) curves and the ring amount (0 to 1)."""

    n = TONE_STEPS
    pitch = values[..., :n] * TONE_PITCH_SPREAD + TONE_PITCH_CENTRE
    db = values[..., n : 2 * n] * TONE_DB_SPREAD + TONE_DB_CENTRE
    drive = values[..., 2 * n : 3 * n] * TONE_DRIVE_SPREAD + TONE_DRIVE_CENTRE
    ring = np.clip(values[..., 3 * n] * RING_SPREAD + RING_CENTRE, 0.0, 1.0)
    return (
        np.asarray(pitch, dtype=np.float64),
        np.asarray(db, dtype=np.float64),
        np.asarray(drive, dtype=np.float64),
        np.asarray(ring, dtype=np.float64),
    )


def ring_amount(sounds: FloatArray) -> FloatArray:
    """How metallic the sound is: 0 for hiss, towards 1 for sharp spectral lines.

    Looks at 2 to 14 kHz in the first 150 ms. Noise has a spectrum with a flatness of about
    0.56; a few sharp partials push it far lower. Quiet sounds in that range count as 0.
    """

    size = 8192
    count = int(0.15 * SAMPLE_RATE)
    taper = np.hanning(count)
    power = np.abs(np.fft.rfft(sounds[..., :count] * taper, size, axis=-1)) ** 2
    hertz = np.fft.rfftfreq(size, 1.0 / SAMPLE_RATE)
    band = power[..., (hertz >= 2000.0) & (hertz <= 14000.0)]
    mean = band.mean(axis=-1) + 1e-18
    flatness = np.exp(np.mean(np.log(band + 1e-18), axis=-1)) / mean
    ring = np.clip((-10.0 * np.log10(flatness) - 2.5) / 12.0, 0.0, 1.0)
    quiet = 10.0 * np.log10(mean / size) < -75.0
    return np.asarray(np.where(quiet, 0.0, ring), dtype=np.float64)


def analyse(sounds: FloatArray) -> FloatArray:
    """Features for one sound (22,016) or a batch (n, 22,016): tone curves then air map."""

    low, air = split(sounds)
    tone = scale_tone(*tone_curves(low), ring_amount(sounds))
    high = scale_map(air_map_db(air))
    lead = low.shape[:-1]
    return np.concatenate([tone, high.reshape(*lead, N_HIGH)], axis=-1)


def loss_weights(features: FloatArray) -> FloatArray:
    """Per-number weights for training: pitch only counts where there is a tone to have a pitch."""

    weights = np.ones_like(features)
    _, db, _, _ = unscale_tone(features[..., :N_TONE])
    mask = np.clip((db + 55.0) / 25.0, 0.0, 1.0)
    weights[..., :TONE_STEPS] = mask
    weights[..., 2 * TONE_STEPS : 3 * TONE_STEPS] = mask
    return weights


def render_tone(log_pitch: FloatArray, db: FloatArray, log_drive: FloatArray) -> FloatArray:
    """Draw a sine whose pitch, loudness and drive follow three curves (32 points each).

    Drive squashes the sine with ``tanh(d sin) / tanh(d)``, which adds the odd harmonics that
    give a kick its weight and grit; ``d`` near 0.1 leaves a pure sine.
    """

    seconds = np.arange(LENGTH) / SAMPLE_RATE
    knots = tone_times()
    hertz = np.exp(np.interp(seconds, knots, log_pitch))
    phase = 2.0 * np.pi * np.cumsum(hertz) / SAMPLE_RATE + TONE_START_PHASE
    level = np.interp(seconds, knots, db)
    gate = np.clip((level - TONE_GATE_DB - 4.0) / 4.0 + 1.0, 0.0, 1.0)
    attack = np.minimum(seconds / TONE_ATTACK, 1.0)
    drive = np.exp(np.interp(seconds, knots, log_drive))
    wave = np.tanh(drive * np.sin(phase)) / np.tanh(drive)
    return np.asarray(10.0 ** (level / 20.0) * gate * attack * wave, dtype=np.float64)


def render_air(db: FloatArray, rng: np.random.Generator) -> FloatArray:
    """Make noise whose loudness follows ``db`` (44 steps by 28 bands)."""

    return shape_noise(db, rng.standard_normal(LENGTH))


def shape_noise(db: FloatArray, noise: FloatArray) -> FloatArray:
    """Filter ``noise`` (LENGTH numbers, unit variance) so its loudness follows ``db``.

    Overlapping windows of the noise are moved to the frequency domain, each bin is scaled by
    the loudness the map asks for at that moment, and the windows are laid back down and added.
    """

    clean = np.clip(db, FLOOR_DB, 20.0)
    frame_times = np.arange(_frame_count()) * HOP / SAMPLE_RATE
    centres = step_times()
    per_frame = np.stack(
        [np.interp(frame_times, centres, clean[:, band]) for band in range(N_BANDS)], axis=1
    )  # (frames, bands)
    gain = 10.0 ** (per_frame @ band_spreading().T / 20.0) * air_response()
    gain[per_frame.max(axis=1) <= FLOOR_DB + 0.01] = 0.0
    frames = _frames(noise)
    shaped = np.fft.irfft(np.fft.rfft(frames, axis=-1) * gain, N_FFT, axis=-1) * _window()
    out = np.zeros(LENGTH + N_FFT)
    for index in range(shaped.shape[0]):
        out[index * HOP : index * HOP + N_FFT] += shaped[index]
    overlap = np.sum(_window() ** 2) / HOP
    return np.asarray(out[N_FFT // 2 : N_FFT // 2 + LENGTH] / overlap, dtype=np.float64)


def highpass_biquad(values: FloatArray, cutoff: float = 25.0) -> FloatArray:
    """A 2nd order high-pass (Butterworth) that removes rumble and any offset."""

    omega = 2.0 * np.pi * cutoff / SAMPLE_RATE
    alpha = np.sin(omega) / np.sqrt(2.0)
    cosine = np.cos(omega)
    a0 = 1.0 + alpha
    b0, b1, b2 = (1.0 + cosine) / 2.0 / a0, -(1.0 + cosine) / a0, (1.0 + cosine) / 2.0 / a0
    a1, a2 = -2.0 * cosine / a0, (1.0 - alpha) / a0
    out = np.zeros_like(values)
    x1 = x2 = y1 = y2 = 0.0
    for index, sample in enumerate(values.tolist()):
        y0 = b0 * sample + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        out[index] = y0
        x2, x1, y2, y1 = x1, sample, y1, y0
    return out


def finish(values: FloatArray) -> FloatArray:
    """Rumble out, a gentle 40 ms fade at the very end, peak at -1 dBFS."""

    out = highpass_biquad(values)
    tail = int(0.04 * SAMPLE_RATE)
    out[-tail:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, tail))
    peak = float(np.max(np.abs(out)))
    return np.asarray(out * (OUTPUT_PEAK / peak) if peak > 1e-9 else out, dtype=np.float64)


def render(features: FloatArray, rng: np.random.Generator) -> FloatArray:
    """The reverse of ``analyse`` for one sound's features: back to 22,016 samples."""

    return render_with_noise(features, rng.standard_normal(LENGTH), rng.uniform(0.8, 1.45))


def metal(stretch: float) -> FloatArray:
    """Six square waves at the ratios of a classic analogue hi-hat, scaled to unit variance."""

    seconds = np.arange(LENGTH) / SAMPLE_RATE
    total = np.zeros(LENGTH)
    for index, ratio in enumerate(METAL_RATIOS):
        total += np.sign(np.sin(2.0 * np.pi * ratio * stretch * seconds + 1.7 * index))
    return np.asarray(total / np.sqrt(len(METAL_RATIOS)), dtype=np.float64)


def render_with_noise(features: FloatArray, noise: FloatArray, stretch: float = 1.0) -> FloatArray:
    """``render`` with the noise supplied, so another program can be checked against it.

    ``stretch`` moves the metal partials (0.8 to 1.45 is the range a hi-hat uses); how much of
    the air is metal rather than noise is the sound's own ring number.
    """

    pitch, level, drive, ring = unscale_tone(features[:N_TONE])
    tone = render_tone(pitch, level, drive)
    db = unscale_map(features[N_TONE:].reshape(N_STEPS, N_BANDS))
    ring = np.minimum(ring * RING_GAIN, 1.0)
    excitation = noise
    if ring > 0.05:
        excitation = np.sqrt(1.0 - ring) * noise + np.sqrt(ring) * metal(stretch)
    return finish(tone + shape_noise(db, excitation))


# --- measuring a sound -------------------------------------------------------------------

DESCRIPTORS = ("pitch", "length", "brightness", "body", "snap", "ring")


@dataclass(frozen=True)
class Measure:
    """What a sound is like, in units a musician would recognise."""

    pitch_hz: float
    length_s: float
    centroid_hz: float
    body_db: float
    snap_db: float
    ring: float = 0.0

    def vector(self) -> FloatArray:
        """The five numbers on the scale used for the sliders (logs where ears are logarithmic)."""

        return np.array(
            [
                np.log(self.pitch_hz),
                np.log(self.length_s),
                np.log(self.centroid_hz),
                self.body_db,
                self.snap_db,
                self.ring,
            ]
        )


def measure(sound: FloatArray) -> Measure:
    """Pitch of the lowest strong partial, length (95% of the energy), brightness, body, snap."""

    energy = sound**2
    total = float(energy.sum()) + 1e-12
    cumulative = np.cumsum(energy) / total
    length = float((np.searchsorted(cumulative, 0.95) + 1) / SAMPLE_RATE)
    spectrum = np.abs(np.fft.rfft(sound)) ** 2
    hertz = np.fft.rfftfreq(sound.size, 1.0 / SAMPLE_RATE)
    centroid = float((hertz * spectrum).sum() / (spectrum.sum() + 1e-12))
    early = np.abs(np.fft.rfft(sound[: int(0.12 * SAMPLE_RATE)], 16_384)) ** 2
    early_hz = np.fft.rfftfreq(16_384, 1.0 / SAMPLE_RATE)
    window = (early_hz >= 25.0) & (early_hz <= 400.0)
    pitch = float(early_hz[window][np.argmax(early[window])])
    low_share = float(spectrum[hertz < 200.0].sum() / (spectrum.sum() + 1e-12))
    snap_share = float(energy[: int(0.008 * SAMPLE_RATE)].sum() / total)
    return Measure(
        pitch_hz=pitch,
        length_s=max(length, 1e-3),
        centroid_hz=max(centroid, 20.0),
        body_db=10.0 * np.log10(low_share + 1e-4),
        snap_db=10.0 * np.log10(snap_share + 1e-4),
        ring=float(ring_amount(sound)),
    )
