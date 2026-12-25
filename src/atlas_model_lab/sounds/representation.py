"""Turn a drum hit into numbers a small network can learn, and numbers back into a drum hit.

A drum hit is 22,016 air-pressure numbers (half a second at 44.1 kHz). That is far too much
for a small network, and most of it is noise that is different every time. So the hit is
split in two, because the two halves behave differently:

* **The weight** (everything below about 330 Hz: a kick's thump, a snare's shell). It is a
  smooth waveform that always starts the same way, so it can be learned directly. It is
  kept at 1,378 samples per second: 688 numbers for the whole hit.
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

from atlas_model_lab.sounds.drums import DECIMATION, LENGTH, LOW_SAMPLES, SAMPLE_RATE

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
LOW_SCALE = 2.0
SPLIT_START_HZ = 260.0  # below this the weight is all "low"; above SPLIT_END_HZ all "air"
SPLIT_END_HZ = 400.0
INTERPOLATOR_TAPS = 8  # low-rate samples either side
OUTPUT_PEAK = 0.89  # -1 dBFS

N_LOW = LOW_SAMPLES
N_HIGH = N_BANDS * N_STEPS
N_FEATURES = N_LOW + N_HIGH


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


def interpolation_kernel() -> FloatArray:
    """The filter that turns 1,378 samples per second back into 44,100 (a Kaiser sinc)."""

    half = INTERPOLATOR_TAPS * DECIMATION
    offsets = np.arange(-half, half + 1)
    cutoff = 620.0 / SAMPLE_RATE * 2.0
    kernel = np.sinc(cutoff * offsets) * cutoff * np.kaiser(2 * half + 1, 8.0)
    return np.asarray(kernel * DECIMATION / np.sum(kernel), dtype=np.float64)


def _frames(values: FloatArray) -> FloatArray:
    """Overlapping windows of a signal (or a batch of signals), centred on every HOP."""

    padded = np.pad(values, [(0, 0)] * (values.ndim - 1) + [(N_FFT // 2, N_FFT // 2)])
    starts = np.arange(_frame_count()) * HOP
    index = starts[:, None] + np.arange(N_FFT)[None, :]
    return np.asarray(padded[..., index] * _window(), dtype=np.float64)


def split(sounds: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return (weight at 1,378 Hz, air at full rate) for one sound or a batch."""

    response = low_response()
    low_full = np.fft.irfft(np.fft.rfft(sounds, axis=-1) * response, LENGTH, axis=-1)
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


def analyse(sounds: FloatArray) -> FloatArray:
    """Features for one sound (22,016) or a batch (n, 22,016): weight then air map."""

    low, air = split(sounds)
    high = scale_map(air_map_db(air))
    lead = low.shape[:-1]
    return np.concatenate([low * LOW_SCALE, high.reshape(*lead, N_HIGH)], axis=-1)


def upsample_low(low: FloatArray) -> FloatArray:
    """Band-limited interpolation of the 688 weight numbers up to the full rate."""

    kernel = interpolation_kernel()
    stuffed = np.zeros(LENGTH + 2 * len(kernel))
    stuffed[len(kernel) : len(kernel) + LENGTH : DECIMATION] = low
    out = np.convolve(stuffed, kernel, mode="same")
    return np.asarray(out[len(kernel) : len(kernel) + LENGTH], dtype=np.float64)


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

    return render_with_noise(features, rng.standard_normal(LENGTH))


def render_with_noise(features: FloatArray, noise: FloatArray) -> FloatArray:
    """``render`` with the noise supplied, so another program can be checked against it."""

    low = upsample_low(features[:N_LOW] / LOW_SCALE)
    db = unscale_map(features[N_LOW:].reshape(N_STEPS, N_BANDS))
    return finish(low + shape_noise(db, noise))


# --- measuring a sound -------------------------------------------------------------------

DESCRIPTORS = ("pitch", "length", "brightness", "body", "snap")


@dataclass(frozen=True)
class Measure:
    """What a sound is like, in units a musician would recognise."""

    pitch_hz: float
    length_s: float
    centroid_hz: float
    body_db: float
    snap_db: float

    def vector(self) -> FloatArray:
        """The five numbers on the scale used for the sliders (logs where ears are logarithmic)."""

        return np.array(
            [
                np.log(self.pitch_hz),
                np.log(self.length_s),
                np.log(self.centroid_hz),
                self.body_db,
                self.snap_db,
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
    )
