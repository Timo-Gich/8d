"""Tests for SOFA loading and coordinate conversion."""

from pathlib import Path

import numpy as np
import pytest
import sofar

from eight_d_audio.sofa_loader import load_sofa


def _write_sofa(path: Path, positions: np.ndarray, coordinate_type: str) -> None:
    sofa = sofar.Sofa("SimpleFreeFieldHRIR")
    sofa.Data_IR = np.zeros((len(positions), 2, 8), dtype=np.float64)
    sofa.Data_IR[:, :, 0] = np.arange(len(positions))[:, np.newaxis]
    sofa.Data_SamplingRate = np.array([48000.0])
    sofa.SourcePosition = positions
    sofa.SourcePosition_Type = coordinate_type
    sofa.SourcePosition_Units = (
        "degree, degree, metre" if coordinate_type == "spherical" else "metre"
    )
    sofar.write_sofa(str(path), sofa)


def test_spherical_positions_are_wrapped_and_sorted(tmp_path: Path) -> None:
    path = tmp_path / "spherical.sofa"
    _write_sofa(
        path,
        np.array([[180.0, 0.0, 1.0], [-10.0, 0.0, 1.0], [20.0, 0.0, 1.0]]),
        "spherical",
    )

    azimuths, irs, rate = load_sofa(path)

    np.testing.assert_allclose(azimuths, [20.0, 180.0, 350.0])
    assert irs.shape == (3, 2, 8)
    assert rate == 48000
    np.testing.assert_allclose(irs[:, 0, 0], [2.0, 0.0, 1.0])


def test_cartesian_positions_convert_using_sofa_axes(tmp_path: Path) -> None:
    path = tmp_path / "cartesian.sofa"
    positions = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ]
    )
    _write_sofa(path, positions, "cartesian")

    azimuths, _, _ = load_sofa(path)

    np.testing.assert_allclose(azimuths, [0.0, 90.0, 180.0, 270.0])


def test_selects_nearest_elevation_plane(tmp_path: Path) -> None:
    path = tmp_path / "elevation.sofa"
    positions = np.array(
        [
            [0.0, 0.0, 1.0],
            [90.0, 0.0, 1.0],
            [0.0, 20.0, 1.0],
            [90.0, 20.0, 1.0],
        ]
    )
    _write_sofa(path, positions, "spherical")

    azimuths, irs, _ = load_sofa(path, elevation=16.0)

    np.testing.assert_allclose(azimuths, [0.0, 90.0])
    assert irs.shape[0] == 2
    np.testing.assert_allclose(irs[:, 0, 0], [2.0, 3.0])
