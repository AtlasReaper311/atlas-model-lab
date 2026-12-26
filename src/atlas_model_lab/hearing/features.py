"""Turn sound into a picture: a log-mel spectrogram, built step by step.

A sound is a list of air-pressure numbers, 22,050 of them per second. The network
cannot read that directly, because a kick drum is not one number but a shape that
unfolds over time and pitch. So we draw the sound as a picture:

1. Cut the sound into short overlapping windows (512 samples, about 23 ms).
2. Fade each window in and out (a Hann window) so its edges do not ring.
3. Run an FFT on each window. It says how much energy sits at each frequency.
4. Square the result to get power, and squash 257 frequency bins into 32 mel bands.
   Mel bands are narrow at the bottom and wide at the top, which matches how ears
   work, so a kick gets many bands and a hat gets a few.
5. Take the logarithm, because loudness is felt on a log scale (decibels).

The result is a grid: time goes across, pitch goes up, brightness is loudness. A kick
is a blob at the bottom, a hat is a thin streak at the top. Everything below is plain
NumPy so that each step can be read and changed.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

SAMPLE_RATE = 22_050
N_FFT = 512
HOP = 128
N_MEL = 32
F_MIN = 40.0
F_MAX = 10_000.0
PATCH_FRAMES = 28  # about 163 ms of sound
PRE_FRAMES = 2  # the patch starts this many frames before the detected onset
FLOOR_DB = -10.0  # quieter than this counts as silence, so hiss is not stretched
RANGE_DB = 60.0  # the picture spans this many decibels below its loudest point
POWER_EPSILON = 1e-10


def hz_to_mel(frequency: npt.ArrayLike) -> FloatArray:
    return np.asarray(2595.0 * np.log10(1.0 + np.asarray(frequency) / 700.0), dtype=np.float64)


def mel_to_hz(mel: npt.ArrayLike) -> FloatArray:
    return np.asarray(700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0), dtype=np.float64)


def mel_filterbank(
    *,
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    n_mel: int = N_MEL,
    f_min: float = F_MIN,
    f_max: float = F_MAX,
) -> FloatArray:
    """Return an ``(n_mel, n_fft // 2 + 1)`` matrix of triangular filters."""

    edges_hz = mel_to_hz(np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mel + 2))
    bin_hz = np.arange(n_fft // 2 + 1) * sample_rate / n_fft
    bank = np.zeros((n_mel, bin_hz.size), dtype=np.float64)
    for band in range(n_mel):
        low, centre, high = edges_hz[band], edges_hz[band + 1], edges_hz[band + 2]
        rising = (bin_hz - low) / (centre - low)
        falling = (high - bin_hz) / (high - centre)
        bank[band] = np.clip(np.minimum(rising, falling), 0.0, None)
    return bank


_BANK = mel_filterbank()
_WINDOW = np.hanning(N_FFT + 1)[:-1]  # periodic Hann, the usual choice for analysis


def log_mel(samples: FloatArray) -> FloatArray:
    """Return the sound as a ``(frames, N_MEL)`` grid of decibels.

    Frame ``t`` is centred on sample ``t * HOP``. Samples are floats in -1 to 1.
    """

    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim != 1:
        raise ValueError("samples must be a one-dimensional mono signal")
    padded = np.pad(audio, (N_FFT // 2, N_FFT // 2), mode="reflect")
    if padded.size < N_FFT:
        padded = np.pad(padded, (0, N_FFT - padded.size))
    windows = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]
    spectrum = np.fft.rfft(windows * _WINDOW, axis=1)
    power = spectrum.real**2 + spectrum.imag**2
    mel_power = power @ _BANK.T
    return np.asarray(10.0 * np.log10(mel_power + POWER_EPSILON), dtype=np.float64)


FLUX_RANGE_DB = 30.0  # a rise of this many decibels in a band is shown as full brightness
PATCH_SIZE = 2 * N_MEL * PATCH_FRAMES  # two pictures, level then change, 32 x 28 each


def change_grid(grid: FloatArray) -> FloatArray:
    """Where the sound just got louder: each band's rise over the louder of the two frames before.

    A held chord or bass note rises once and then stays flat, so it fades out of this picture.
    A new hit lights up every band it touches, however quiet it is next to the rest of the mix.
    """

    clipped = np.maximum(grid, FLOOR_DB)
    one = np.vstack([clipped[:1], clipped[:-1]])
    two = np.vstack([clipped[:1], clipped[:1], clipped[:-2]])[: clipped.shape[0]]
    return np.asarray(np.maximum(clipped - np.maximum(one, two), 0.0), dtype=np.float64)


def patch_at(grid: FloatArray, onset_frame: int, change: FloatArray | None = None) -> FloatArray:
    """Cut one network input out of a log-mel grid: two 32 x 28 pictures, values 0 to 1.

    The first picture is the sound itself, scaled against its own loudest point (but never
    against anything below ``FLOOR_DB``), so a quiet kick and a loud kick look alike. The
    second is how much each band just rose, in fixed decibels, so a quiet hat that starts
    over a loud pad is still bright there. The patch starts ``PRE_FRAMES`` before the onset.
    """

    rises = change_grid(grid) if change is None else change
    start = onset_frame - PRE_FRAMES
    raw = np.full((PATCH_FRAMES, grid.shape[1]), FLOOR_DB - RANGE_DB, dtype=np.float64)
    rise = np.zeros((PATCH_FRAMES, grid.shape[1]), dtype=np.float64)
    lo, hi = max(start, 0), min(start + PATCH_FRAMES, grid.shape[0])
    if hi > lo:
        raw[lo - start : hi - start] = grid[lo:hi]
        rise[lo - start : hi - start] = rises[lo:hi]
    peak = max(float(raw.max()), FLOOR_DB)
    level = np.clip((raw - peak) / RANGE_DB + 1.0, 0.0, 1.0)
    change = np.clip(rise / FLUX_RANGE_DB, 0.0, 1.0)
    return np.concatenate([level.T.reshape(-1), change.T.reshape(-1)])
