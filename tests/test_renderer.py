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
    right = render_orbit(impulse, 48000, azimuths, irs, 48000, period=1e9, azimuth_offset=90)
    left = render_orbit(impulse, 48000, azimuths, irs, 48000, period=1e9, azimuth_offset=270)

    assert np.sum(right[:, 1] ** 2) > np.sum(right[:, 0] ** 2)
    assert np.sum(left[:, 0] ** 2) > np.sum(left[:, 1] ** 2)


def test_back_azimuth_uses_both_ear_hrir_cues() -> None:
    azimuths, irs = _directional_hrirs()
    impulse = np.zeros(32)
    impulse[0] = 1.0

    rendered = render_orbit(impulse, 48000, azimuths, irs, 48000, period=1e9, azimuth_offset=180)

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
    source = np.ones(48000, dtype=np.float32)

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
