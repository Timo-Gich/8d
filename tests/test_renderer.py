"""Tests for HRIR interpolation and offline orbit rendering."""

import numpy as np

from eight_d_audio.renderer import interpolate_hrir, render_orbit


def _directional_hrirs(length: int = 16) -> tuple[np.ndarray, np.ndarray]:
    azimuths = np.array([0.0, 90.0, 180.0, 270.0])
    irs = np.zeros((4, 2, length), dtype=np.float64)
    irs[0, :, 0] = [1.0, 1.0]
    irs[1, :, 0] = [0.2, 1.0]
    irs[1, 0, 3] = 0.2
    irs[2, :, 0] = [0.8, 0.8]
    irs[2, 0, 4] = 0.2
    irs[2, 1, 6] = 0.2
    irs[3, :, 0] = [1.0, 0.2]
    irs[3, 1, 5] = 0.2
    return azimuths, irs


def test_interpolation_wraps_across_zero_degrees() -> None:
    azimuths = np.array([10.0, 350.0])
    irs = np.array([[[1.0], [1.0]], [[0.0], [0.0]]])

    np.testing.assert_allclose(interpolate_hrir(0.0, azimuths, irs), [[0.5], [0.5]])


def test_right_and_left_azimuths_have_expected_channel_energy() -> None:
    azimuths, irs = _directional_hrirs()
    impulse = np.zeros(32)
    impulse[0] = 1.0
    right = render_orbit(
        impulse, 48000, azimuths, irs, 48000, period=1e9, azimuth_offset=90, preserve_bass=False
    )
    left = render_orbit(
        impulse, 48000, azimuths, irs, 48000, period=1e9, azimuth_offset=270, preserve_bass=False
    )

    assert np.sum(right[:, 1] ** 2) > np.sum(right[:, 0] ** 2)
    assert np.sum(left[:, 0] ** 2) > np.sum(left[:, 1] ** 2)


def test_back_azimuth_uses_both_ear_hrir_cues() -> None:
    azimuths, irs = _directional_hrirs()
    impulse = np.zeros(32)
    impulse[0] = 1.0

    rendered = render_orbit(
        impulse, 48000, azimuths, irs, 48000, period=1e9, azimuth_offset=180, preserve_bass=False
    )

    assert abs(np.sum(rendered[:, 0] ** 2) - np.sum(rendered[:, 1] ** 2)) < 0.02
    assert not np.array_equal(rendered[:, 0], rendered[:, 1])


def test_output_length_and_peak_normalization() -> None:
    azimuths, irs = _directional_hrirs(length=33)
    source = np.ones(1000)

    rendered = render_orbit(source, 48000, azimuths, irs, 48000, normalize=True)

    assert rendered.shape == (source.size + irs.shape[-1] - 1, 2)
    assert rendered.dtype == np.float32
    assert np.max(np.abs(rendered)) <= 0.990001


def test_resamples_hrirs_and_trims_requested_segment() -> None:
    azimuths, irs = _directional_hrirs()
    source = np.ones(48000)
    progress: list[float] = []

    rendered = render_orbit(
        source,
        48000,
        azimuths,
        irs,
        24000,
        start_time=0.2,
        end_time=0.7,
        progress_callback=progress.append,
    )

    assert rendered.shape == (24000 + 2 * irs.shape[-1] - 1, 2)
    assert progress[-1] == 1.0
    assert all(0.0 <= value <= 1.0 for value in progress)
    assert all(left <= right for left, right in zip(progress, progress[1:]))


def test_progress_callback_is_throttled_and_finishes_at_one() -> None:
    azimuths, irs = _directional_hrirs()
    progress: list[float] = []

    render_orbit(
        np.ones(2 * 48000),
        48000,
        azimuths,
        irs,
        48000,
        progress_callback=progress.append,
    )

    assert len(progress) <= 4
    assert progress[-1] == 1.0
    assert all(left <= right for left, right in zip(progress, progress[1:]))


def test_one_second_completes_an_orbit() -> None:
    azimuths, irs = _directional_hrirs()
    # A 1 kHz tone sits above the 150 Hz bass crossover so it still orbits
    # through the HRTF high band with preserve_bass=True (the default).
    t = np.arange(48000) / 48000.0
    source = np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32)

    rendered = render_orbit(
        source,
        48000,
        azimuths,
        irs,
        48000,
        period=1.0,
        chunk_seconds=0.02,
        crossfade_seconds=0.01,
    )
    quarter_left = np.sum(rendered[11000:13000, 0] ** 2)
    quarter_right = np.sum(rendered[11000:13000, 1] ** 2)
    three_quarter_left = np.sum(rendered[35000:37000, 0] ** 2)
    three_quarter_right = np.sum(rendered[35000:37000, 1] ** 2)

    assert quarter_right / quarter_left > 2.0
    assert three_quarter_left / three_quarter_right > 2.0


def _band_energy(x: np.ndarray, sample_rate: int, f0: float, width: float = 15.0) -> float:
    from scipy.signal import butter, sosfiltfilt

    nyq = sample_rate / 2.0
    lo = max(f0 - width, 1.0) / nyq
    hi = min(f0 + width, nyq - 1.0) / nyq
    if hi <= lo:
        return 0.0
    sos = butter(4, [lo, hi], btype="band", output="sos")
    y = sosfiltfilt(sos, x)
    return float(np.sum(y ** 2))


def test_preserve_bass_keeps_low_centered_and_high_orbits() -> None:
    """60 Hz energy stays centered while 1 kHz energy swings L/R over the orbit."""
    azimuths, irs = _directional_hrirs()
    sample_rate = 48000
    duration = 1.0
    n = int(sample_rate * duration)
    t = np.arange(n) / sample_rate
    signal = 0.25 * np.sin(2.0 * np.pi * 60.0 * t) + 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)

    rendered = render_orbit(
        signal, sample_rate, azimuths, irs, sample_rate, period=1.0, normalize=True
    )

    # Bass (60 Hz) must stay balanced/centered between L and R.
    e60_l = _band_energy(rendered[:, 0], sample_rate, 60.0)
    e60_r = _band_energy(rendered[:, 1], sample_rate, 60.0)
    low_ratio = min(e60_l, e60_r) / max(e60_l, e60_r)
    assert low_ratio > 0.9, f"60 Hz bass not centered: L={e60_l:.4f} R={e60_r:.4f}"

    # Treble (1 kHz) must swing from right-dominant to left-dominant over the orbit.
    seg = n // 4
    q_r = _band_energy(rendered[seg : 2 * seg, 1], sample_rate, 1000.0)
    q_l = _band_energy(rendered[seg : 2 * seg, 0], sample_rate, 1000.0)
    tq_l = _band_energy(rendered[3 * seg : 4 * seg, 0], sample_rate, 1000.0)
    tq_r = _band_energy(rendered[3 * seg : 4 * seg, 1], sample_rate, 1000.0)
    assert q_r / q_l > 2.0, f"1 kHz did not favour right at quarter: L={q_l:.4f} R={q_r:.4f}"
    assert tq_l / tq_r > 2.0, f"1 kHz did not favour left at three-quarter: L={tq_l:.4f} R={tq_r:.4f}"


def test_bass_boost_increases_low_band_rms() -> None:
    """A +6 dB low shelf raises low-band RMS relative to 0 dB (normalization off)."""
    azimuths, irs = _directional_hrirs()
    sample_rate = 48000
    n = sample_rate
    t = np.arange(n) / sample_rate
    signal = 0.1 * np.sin(2.0 * np.pi * 60.0 * t)  # below the shelf corner
    base_kwargs = dict(
        mono_signal=signal,
        sample_rate=sample_rate,
        azimuths=azimuths,
        irs=irs,
        hrir_rate=sample_rate,
        normalize=False,
        preserve_bass=True,
    )

    from scipy.signal import butter, sosfiltfilt

    sos = butter(4, 120.0 / (sample_rate / 2.0), btype="low", output="sos")

    def low_rms(boost_db: float) -> float:
        rendered = render_orbit(**base_kwargs, bass_boost_db=boost_db)
        y = sosfiltfilt(sos, rendered[:, 0]) ** 2 + sosfiltfilt(sos, rendered[:, 1]) ** 2
        return float(np.sqrt(np.mean(y)))

    rms_0 = low_rms(0.0)
    rms_6 = low_rms(6.0)
    assert rms_0 > 0.0
    assert rms_6 > rms_0 * 1.5, f"bass boost did not raise low RMS: 0 dB={rms_0:.4f} 6 dB={rms_6:.4f}"


def test_dry_mix_length_noclip_and_orbit() -> None:
    """Dry mix keeps output length, avoids clipping, and does not break the orbit."""
    azimuths, irs = _directional_hrirs()
    sample_rate = 48000
    n = sample_rate
    t = np.arange(n) / sample_rate
    signal = np.sin(2.0 * np.pi * 1000.0 * t)  # above crossover, orbits

    rendered = render_orbit(
        signal,
        sample_rate,
        azimuths,
        irs,
        sample_rate,
        period=1.0,
        dry_mix=0.2,
        normalize=True,
    )

    # Length = input + resampled HRIR length - 1 (same rate -> HRIR length 16).
    assert rendered.shape == (n + irs.shape[-1] - 1, 2)
    assert rendered.dtype == np.float32
    assert np.max(np.abs(rendered)) <= 0.990001, "output clips with dry mix"

    # Orbit still present: 1 kHz swings L/R despite the dry blend.
    seg = n // 4
    q_r = _band_energy(rendered[seg : 2 * seg, 1], sample_rate, 1000.0)
    q_l = _band_energy(rendered[seg : 2 * seg, 0], sample_rate, 1000.0)
    assert q_r / q_l > 1.5, f"dry mix broke the orbit: L={q_l:.4f} R={q_r:.4f}"


def test_filter_split_reconstructs_original() -> None:
    """low + high from the zero-phase split matches the original signal exactly."""
    from importlib import import_module

    renderer = import_module("8d_audio.renderer")
    split_bass = renderer._split_bass
    sample_rate = 48000
    n = sample_rate
    t = np.arange(n) / sample_rate
    signal = (
        0.3 * np.sin(2.0 * np.pi * 60.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 1000.0 * t)
        + 0.1 * np.sin(2.0 * np.pi * 3000.0 * t)
    )
    low, high = split_bass(signal, sample_rate, 150.0)
    assert low.shape == signal.shape and high.shape == signal.shape
    assert np.max(np.abs((low + high) - signal)) < 1e-6
