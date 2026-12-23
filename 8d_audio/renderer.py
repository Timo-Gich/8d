"""Chunked offline binaural orbit rendering with optional multi-band bass preservation."""

from __future__ import annotations

from collections.abc import Callable
from math import gcd

import numpy as np
from scipy.signal import (
    fftconvolve,
    resample_poly,
    butter,
    sosfiltfilt,
    tf2sos,
    sosfilt,
)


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


def _downmix_mid(audio: np.ndarray) -> np.ndarray:
    """Energy-preserving mono mid of mono or stereo audio.

    For stereo input returns ``(L + R) / sqrt(2)`` (avoids the +6 dB gain of a
    plain sum). For mono input returns the input unchanged.
    """
    signal = np.asarray(audio, dtype=np.float64)
    if signal.ndim == 1:
        return signal
    if signal.shape[1] == 1:
        return signal[:, 0]
    return (signal[:, 0] + signal[:, 1]) / np.sqrt(2.0)


def _low_shelf_coefficients(sample_rate: int, freq_hz: float, gain_db: float, slope: float = 1.0):
    """RBJ cookbook low-shelf biquad coefficients (b, a)."""
    a0 = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * min(float(freq_hz), sample_rate * 0.49) / float(sample_rate)
    alpha = (
        np.sin(w0)
        / 2.0
        * np.sqrt((a0 + 1.0 / a0) * (1.0 / slope - 1.0) + 2.0)
    )
    cos_w0 = np.cos(w0)
    sqrt_a0 = np.sqrt(a0)
    b0 = a0 * ((a0 + 1.0) - (a0 - 1.0) * cos_w0 + 2.0 * sqrt_a0 * alpha)
    b1 = 2.0 * a0 * ((a0 - 1.0) - (a0 + 1.0) * cos_w0)
    b2 = a0 * ((a0 + 1.0) - (a0 - 1.0) * cos_w0 - 2.0 * sqrt_a0 * alpha)
    aa0 = (a0 + 1.0) + (a0 - 1.0) * cos_w0 + 2.0 * sqrt_a0 * alpha
    aa1 = -2.0 * ((a0 - 1.0) + (a0 + 1.0) * cos_w0)
    aa2 = (a0 + 1.0) + (a0 - 1.0) * cos_w0 - 2.0 * sqrt_a0 * alpha
    b = np.array([b0, b1, b2], dtype=np.float64) / aa0
    a = np.array([1.0, aa1 / aa0, aa2 / aa0], dtype=np.float64)
    return b, a


def _low_shelf_sos(sample_rate: int, freq_hz: float, gain_db: float) -> np.ndarray:
    """RBJ low-shelf filter as second-order sections."""
    b, a = _low_shelf_coefficients(sample_rate, freq_hz, gain_db)
    return tf2sos(b, a)


def _split_bass(mid: np.ndarray, sample_rate: int, crossover_hz: float):
    """Zero-phase low/high split of a mono signal.

    Returns ``(low, high)`` with ``low + high == mid`` exactly (high is derived
    as ``mid - low`` so the split reconstructs the input cleanly).
    """
    nyquist = sample_rate / 2.0
    crossover_hz = float(np.clip(crossover_hz, 1.0, nyquist - 1.0))
    if crossover_hz >= nyquist:
        return mid.copy(), np.zeros_like(mid)
    sos_low = butter(4, crossover_hz, btype="low", output="sos", fs=sample_rate)
    low = sosfiltfilt(sos_low, mid)
    high = mid - low
    return low, high


def _apply_peak_limiter(signal: np.ndarray, ceiling: float = 0.95) -> np.ndarray:
    """Simple peak limiter: scale down only when the peak exceeds ``ceiling``."""
    peak = float(np.max(np.abs(signal))) if signal.size else 0.0
    if peak > ceiling and peak > 0.0:
        signal = signal * (ceiling / peak)
    return signal


def _crossfade_weights(starts: list[int], ends: list[int], signal_length: int) -> list[np.ndarray]:
    """Build normalized raised-cosine chunk windows with complete coverage."""
    windows = [np.hanning(end - start + 2)[1:-1] for start, end in zip(starts, ends)]

    total = np.zeros(signal_length, dtype=np.float64)
    for start, window in zip(starts, windows):
        total[start : start + window.size] += window
    if np.any(total <= 0):
        raise ValueError("Chunk windows failed to cover the input signal.")
    return [window / total[start : start + window.size] for start, window in zip(starts, windows)]


def _render_mono_orbit_core(
    signal: np.ndarray,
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
    """Render a *mono* signal moving around the listener using measured HRIRs.

    This is the original full-band mono HRTF orbit. It does not touch bass
    handling, dry mixing, or EQ; callers apply those around this core.
    """
    angles, responses = _validate_hrirs(azimuths, irs)
    if signal.ndim != 1:
        raise ValueError("signal must be a one-dimensional array.")
    if signal.size == 0 or not np.all(np.isfinite(signal)):
        raise ValueError("signal must contain finite, non-empty audio.")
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
    return output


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
    *,
    preserve_bass: bool = True,
    crossover_hz: float = 150.0,
    preserve_stereo_lows: bool = False,
    dry_mix: float = 0.0,
    bass_boost_db: float = 0.0,
    bass_freq_hz: float = 90.0,
) -> np.ndarray:
    """Render a signal moving around the listener using measured HRIRs.

    By default the signal is split into a low band (kept centered and solid)
    and a high band (run through the HRTF orbit) so bass stays punchy and does
    not wobble. Set ``preserve_bass=False`` to restore the original full-band
    mono HRTF behaviour.

    Parameters
    ----------
    mono_signal:
        One-dimensional mono audio, or stereo audio with shape ``(N, 2)``.
    sample_rate:
        Input/output sample rate in Hz.
    azimuths, irs, hrir_rate:
        Measured HRIR azimuths, ``(M, 2, N)`` impulses, and their sample rate.
    period:
        Seconds per complete orbit.
    azimuth_offset:
        Starting azimuth in degrees; 0° is front and 90° is right.
    elevation:
        Requested source elevation in degrees.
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
        ``[0.0, 1.0]``.
    preserve_bass:
        If true, split at ``crossover_hz`` and only orbit the high band; the
        low band is kept centered. If false, the full band is orbited as mono.
    crossover_hz:
        Low/high crossover frequency in Hz.
    preserve_stereo_lows:
        If true and input is stereo, keep the original stereo low band instead
        of collapsing it to center.
    dry_mix:
        Amount of the original (un-HRTF'd) signal blended back in, clamped to
        ``[0, 0.5]``. Added equally to L and R.
    bass_boost_db:
        Low-shelf boost/cut in dB, allowed ``[-12, 12]``.
    bass_freq_hz:
        Low-shelf corner frequency in Hz.

    Returns
    -------
    numpy.ndarray
        Float32 stereo audio with length equal to the selected input segment
        plus the resampled HRIR length minus one.
    """
    audio = np.asarray(mono_signal, dtype=np.float64)
    if audio.ndim == 1:
        audio = audio[:, np.newaxis]
    if audio.ndim != 2 or audio.shape[1] < 1 or audio.shape[1] > 2:
        raise ValueError("mono_signal must be one-dimensional or have shape (N, 1)/(N, 2).")
    if audio.size == 0 or not np.all(np.isfinite(audio)):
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

    # Clamp new parameters to documented ranges.
    dry_mix = float(np.clip(dry_mix, 0.0, 0.5))
    bass_boost_db = float(np.clip(bass_boost_db, -12.0, 12.0))
    bass_freq_hz = float(np.clip(bass_freq_hz, 20.0, sample_rate / 2.0))

    is_stereo = audio.shape[1] == 2
    input_duration = audio.shape[0] / sample_rate
    if start_time >= input_duration:
        raise ValueError(f"start_time ({start_time}s) must be before the input ends ({input_duration:.6g}s).")
    start_sample = int(round(start_time * sample_rate))
    end_sample = audio.shape[0] if end_time is None else min(audio.shape[0], int(round(end_time * sample_rate)))
    if end_sample <= start_sample:
        raise ValueError("The selected time range contains no audio samples.")
    segment = audio[start_sample:end_sample]

    # Energy-preserving mono mid used for the HRTF high band.
    mid = _downmix_mid(segment)

    if preserve_bass:
        low_mid, high_mid = _split_bass(mid, sample_rate, crossover_hz)
        # Orbit only the high band (no internal normalization; we normalize once
        # at the end on the full mix).
        spatial_high = _render_mono_orbit_core(
            high_mid,
            sample_rate,
            azimuths,
            irs,
            hrir_rate,
            period=period,
            azimuth_offset=azimuth_offset,
            elevation=elevation,
            chunk_seconds=chunk_seconds,
            crossfade_seconds=crossfade_seconds,
            gain_db=0.0,
            normalize=False,
            progress_callback=progress_callback,
        )
        output = np.zeros_like(spatial_high)
        output[:, 0] += spatial_high[:, 0]
        output[:, 1] += spatial_high[:, 1]

        # Low band: centered mono low by default; stereo lows when requested.
        c = 1.0 / np.sqrt(2.0)
        if preserve_stereo_lows and is_stereo:
            low_l, _ = _split_bass(segment[:, 0], sample_rate, crossover_hz)
            low_r, _ = _split_bass(segment[:, 1], sample_rate, crossover_hz)
            output[: low_l.size, 0] += low_l
            output[: low_r.size, 1] += low_r
        else:
            output[: low_mid.size, 0] += low_mid * c
            output[: low_mid.size, 1] += low_mid * c
    else:
        # Original full-band mono HRTF behaviour.
        output = _render_mono_orbit_core(
            mid,
            sample_rate,
            azimuths,
            irs,
            hrir_rate,
            period=period,
            azimuth_offset=azimuth_offset,
            elevation=elevation,
            chunk_seconds=chunk_seconds,
            crossfade_seconds=crossfade_seconds,
            gain_db=0.0,
            normalize=False,
        )

    # Dry blend: original signal (energy-preserving mid) added centered.
    if dry_mix > 0.0:
        dry = dry_mix * mid
        output[: dry.size, 0] += dry
        output[: dry.size, 1] += dry

    # Bass boost EQ applied to the full mix after summing, before normalization.
    if bass_boost_db != 0.0:
        shelf = _low_shelf_sos(sample_rate, bass_freq_hz, bass_boost_db)
        output[:, 0] = sosfilt(shelf, output[:, 0])
        output[:, 1] = sosfilt(shelf, output[:, 1])

    # Headroom control then optional peak normalization.
    output = _apply_peak_limiter(output, ceiling=0.95)
    output *= 10.0 ** (gain_db / 20.0)
    peak = float(np.max(np.abs(output))) if output.size else 0.0
    if normalize and peak > 0.0:
        output *= 0.99 / peak
    return output.astype(np.float32)
