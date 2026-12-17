"""Chunked offline binaural orbit rendering."""

from __future__ import annotations

from collections.abc import Callable
from math import gcd

import numpy as np
from scipy.signal import fftconvolve, resample_poly


def _validate_hrirs(azimuths: np.ndarray, irs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    angles = np.asarray(azimuths, dtype=np.float64)
    impulse_responses = np.asarray(irs, dtype=np.float64)
    if angles.ndim != 1 or angles.size < 2 or not np.all(np.isfinite(angles)):
        raise ValueError("azimuths must contain at least two finite values.")
    if impulse_responses.ndim != 3 or impulse_responses.shape[:2] != (angles.size, 2):
        raise ValueError(
            f"irs must have shape (len(azimuths), 2, samples); got {impulse_responses.shape}."
        )
    if impulse_responses.shape[-1] < 1 or not np.all(np.isfinite(impulse_responses)):
        raise ValueError("irs must contain finite, non-empty impulse responses.")
    order = np.argsort(np.mod(angles, 360.0), kind="stable")
    angles = np.mod(angles[order], 360.0)
    impulse_responses = impulse_responses[order]
    if np.any(np.diff(angles) <= 1e-10):
        raise ValueError("azimuths must be distinct after wrapping to [0, 360).")
    return angles, impulse_responses


def interpolate_hrir(azimuth: float, azimuths: np.ndarray, irs: np.ndarray) -> np.ndarray:
    """Linearly interpolate the two-ear HRIR at a circular azimuth.

    Parameters
    ----------
    azimuth:
        Target azimuth in degrees.
    azimuths:
        Measured azimuths in degrees.
    irs:
        HRIR array with shape ``(M, 2, N)``.

    Returns
    -------
    numpy.ndarray
        Interpolated left/right HRIR pair with shape ``(2, N)``.
    """
    if not np.isfinite(azimuth):
        raise ValueError("azimuth must be finite.")
    angles, responses = _validate_hrirs(azimuths, irs)
    target = float(azimuth) % 360.0
    extended_angles = np.concatenate((angles - 360.0, angles, angles + 360.0))
    extended_irs = np.concatenate((responses, responses, responses), axis=0)
    upper = int(np.searchsorted(extended_angles, target, side="right"))
    lower = upper - 1
    left_angle, right_angle = extended_angles[lower], extended_angles[upper]
    fraction = (target - left_angle) / (right_angle - left_angle)
    return (extended_irs[lower] * (1.0 - fraction) + extended_irs[upper] * fraction)


def _crossfade_weights(starts: list[int], ends: list[int], signal_length: int) -> list[np.ndarray]:
    """Build normalized raised-cosine chunk windows with complete coverage."""
    windows = [np.hanning(end - start + 2)[1:-1] for start, end in zip(starts, ends)]

    total = np.zeros(signal_length, dtype=np.float64)
    for start, window in zip(starts, windows):
        total[start : start + window.size] += window
    if np.any(total <= 0):
        raise ValueError("Chunk windows failed to cover the input signal.")
    return [window / total[start : start + window.size] for start, window in zip(starts, windows)]


def render_orbit(
    mono_signal: np.ndarray,
    sample_rate: int,
    azimuths: np.ndarray,
    irs: np.ndarray,
    hrir_rate: int,
    period: float = 8.0,
    azimuth_offset: float = 0.0,
    elevation: float = 0.0,
    start_time: float = 0.0,
    end_time: float | None = None,
    chunk_seconds: float = 0.05,
    crossfade_seconds: float = 0.025,
    gain_db: float = 0.0,
    normalize: bool = True,
    progress_callback: Callable[[float], None] | None = None,
) -> np.ndarray:
    """Render a mono signal moving around the listener using measured HRIRs.

    The input is split into overlapping chunks. Each chunk is convolved with
    the linearly interpolated HRIR at its midpoint, and raised-cosine windows
    blend adjacent chunks using overlap-add.

    Parameters
    ----------
    mono_signal:
        One-dimensional mono floating-point audio.
    sample_rate:
        Input/output sample rate in Hz.
    azimuths, irs, hrir_rate:
        Measured HRIR azimuths, ``(M, 2, N)`` impulses, and their sample rate.
    period:
        Seconds per complete orbit.
    azimuth_offset:
        Starting azimuth in degrees; 0° is front and 90° is right.
    elevation:
        Requested source elevation in degrees. Select the corresponding nearest
        elevation plane when calling :func:`8d_audio.sofa_loader.load_sofa`.
    start_time, end_time:
        Optional segment boundaries in seconds. ``end_time`` is exclusive.
    chunk_seconds, crossfade_seconds:
        Chunk duration and overlap duration.
    gain_db:
        Gain applied before optional peak normalization.
    normalize:
        If true, scale a non-silent result to a 0.99 peak.
    progress_callback:
        Optional callback receiving render progress as a fraction in
        ``[0.0, 1.0]``, throttled to roughly one update per second. The final
        callback is always exactly ``1.0``.

    Returns
    -------
    numpy.ndarray
        Float32 stereo audio with length equal to the selected input segment
        plus the resampled HRIR length minus one.
    """
    signal = np.asarray(mono_signal, dtype=np.float64)
    angles, responses = _validate_hrirs(azimuths, irs)
    if signal.ndim != 1:
        raise ValueError("mono_signal must be a one-dimensional array.")
    if signal.size == 0 or not np.all(np.isfinite(signal)):
        raise ValueError("mono_signal must contain finite, non-empty audio.")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer.")
    if isinstance(hrir_rate, bool) or not isinstance(hrir_rate, (int, np.integer)) or hrir_rate <= 0:
        raise ValueError("hrir_rate must be a positive integer.")
    if not np.all(np.isfinite([period, azimuth_offset, elevation, start_time, chunk_seconds, crossfade_seconds, gain_db])):
        raise ValueError("render parameters must be finite.")
    if period <= 0 or start_time < 0 or chunk_seconds <= 0 or crossfade_seconds < 0:
        raise ValueError("period and chunk_seconds must be positive; start_time and crossfade_seconds cannot be negative.")
    if crossfade_seconds >= chunk_seconds:
        raise ValueError("crossfade_seconds must be shorter than chunk_seconds.")
    if end_time is not None and (not np.isfinite(end_time) or end_time <= start_time):
        raise ValueError("end_time must be finite and greater than start_time.")

    input_duration = signal.size / sample_rate
    if start_time >= input_duration:
        raise ValueError(f"start_time ({start_time}s) must be before the input ends ({input_duration:.6g}s).")
    start_sample = int(round(start_time * sample_rate))
    end_sample = signal.size if end_time is None else min(signal.size, int(round(end_time * sample_rate)))
    if end_sample <= start_sample:
        raise ValueError("The selected time range contains no audio samples.")
    signal = signal[start_sample:end_sample]

    common_divisor = gcd(int(sample_rate), int(hrir_rate))
    resampled = resample_poly(
        responses,
        up=int(sample_rate) // common_divisor,
        down=int(hrir_rate) // common_divisor,
        axis=-1,
    )
    hrir_length = resampled.shape[-1]
    chunk_length = max(1, int(round(chunk_seconds * sample_rate)))
    fade_length = int(round(crossfade_seconds * sample_rate))
    hop = max(1, chunk_length - fade_length)
    starts = list(range(0, signal.size, hop))
    ends = [min(start + chunk_length, signal.size) for start in starts]
    weights = _crossfade_weights(starts, ends, signal.size)

    output = np.zeros((signal.size + hrir_length - 1, 2), dtype=np.float64)
    covered = 0
    last_progress_time = 0.0
    for chunk_start, chunk_end, window in zip(starts, ends, weights):
        chunk = signal[chunk_start:chunk_end] * window
        midpoint = start_time + (chunk_start + chunk_end) / (2.0 * sample_rate)
        target_azimuth = (azimuth_offset + 360.0 * (midpoint - start_time) / period) % 360.0
        hrir = interpolate_hrir(target_azimuth, angles, resampled)
        for ear in range(2):
            convolved = fftconvolve(chunk, hrir[ear], mode="full")
            output[chunk_start : chunk_start + convolved.size, ear] += convolved
        newly_covered = max(0, chunk_end - covered)
        covered = max(covered, chunk_end)
        if progress_callback is not None and covered > 0:
            processed_time = covered / sample_rate
            if processed_time - last_progress_time >= 1.0 and covered < signal.size:
                progress_callback(min(covered / signal.size, 1.0))
                last_progress_time = processed_time

    if progress_callback is not None:
        progress_callback(1.0)

    output *= 10.0 ** (gain_db / 20.0)
    peak = float(np.max(np.abs(output)))
    if normalize and peak > 0.0:
        output *= 0.99 / peak
    return output.astype(np.float32)
