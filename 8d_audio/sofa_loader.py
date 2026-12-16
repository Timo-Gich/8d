"""SOFA HRTF loading and source-position conversion."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _position_type(sofa: Any) -> str:
    """Return the SOFA SourcePosition coordinate type."""
    for name in ("SourcePosition_Type", "SourcePositionType"):
        value = getattr(sofa, name, None)
        if value is not None:
            return str(value).strip().lower()

    getter = getattr(sofa, "get_variable_attribute", None)
    if callable(getter):
        try:
            value = getter("SourcePosition", "Type")
        except (AttributeError, KeyError, TypeError, ValueError):
            value = None
        if value is not None:
            return str(value).strip().lower()

    attributes = getattr(sofa, "_attributes", {})
    if isinstance(attributes, dict):
        for key in ("SourcePosition_Type", "SourcePosition.Type"):
            if key in attributes:
                return str(attributes[key]).strip().lower()
    raise ValueError("SOFA file is missing the SourcePosition coordinate type.")


def _source_angles(positions: np.ndarray, coordinate_type: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert source positions to azimuth, elevation, and distance arrays."""
    if positions.ndim != 2 or positions.shape[1] < 3:
        raise ValueError("SOFA SourcePosition must contain three coordinates per measurement.")

    if coordinate_type.startswith("spher"):
        azimuths = np.mod(positions[:, 0], 360.0)
        elevations = positions[:, 1]
        distances = positions[:, 2]
    elif coordinate_type.startswith("cart"):
        x, y, z = positions[:, 0], positions[:, 1], positions[:, 2]
        azimuths = np.mod(np.degrees(np.arctan2(x, y)), 360.0)
        elevations = np.degrees(np.arctan2(z, np.hypot(x, y)))
        distances = np.sqrt(x * x + y * y + z * z)
    else:
        raise ValueError(
            f"Unsupported SOFA SourcePosition coordinate type: {coordinate_type!r}; "
            "expected spherical or cartesian."
        )
    return azimuths, elevations, distances


def load_sofa(path: str | Path, elevation: float = 0.0) -> tuple[np.ndarray, np.ndarray, int]:
    """Load a SOFA file and select the measurement plane nearest to elevation.

    Parameters
    ----------
    path:
        Path to a SOFA file containing ``Data.IR`` and ``SourcePosition``.
    elevation:
        Requested elevation in degrees. Measurements at the nearest available
        elevation are retained; azimuth interpolation is performed by the
        renderer.

    Returns
    -------
    azimuths, irs, sample_rate:
        Azimuths in ascending degrees, HRIRs with shape ``(M, 2, N)``, and the
        HRIR sample rate in Hz.

    Raises
    ------
    ValueError
        If the SOFA data is missing, malformed, or has fewer than two distinct
        azimuths at the selected elevation.
    FileNotFoundError
        If ``path`` does not exist.
    """
    sofa_path = Path(path).expanduser()
    if not sofa_path.is_file():
        raise FileNotFoundError(
            f"SOFA file not found at {sofa_path}. Download an HRTF SOFA file "
            "from https://sofacoustics.org/."
        )

    try:
        import sofar
    except ImportError as exc:
        raise RuntimeError("The 'sofar' package is required to load SOFA files; install project dependencies.") from exc

    try:
        sofa = sofar.read_sofa(str(sofa_path))
        raw_irs = np.asarray(sofa.Data_IR, dtype=np.float64)
        positions = np.asarray(sofa.SourcePosition, dtype=np.float64)
        raw_rate = np.asarray(sofa.Data_SamplingRate, dtype=np.float64).reshape(-1)
        coordinate_type = _position_type(sofa)
    except (AttributeError, OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Unable to read valid Data.IR and SourcePosition data from SOFA file {sofa_path}: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Unable to read SOFA file {sofa_path}: {exc}") from exc

    if raw_irs.ndim != 3 or raw_irs.shape[1] != 2:
        raise ValueError(
            f"SOFA Data.IR must have shape (measurements, 2 ears, samples); got {raw_irs.shape}."
        )
    if raw_irs.shape[0] < 2:
        raise ValueError("SOFA file must contain at least two HRIR measurements.")
    positions = np.squeeze(positions)
    if positions.ndim == 1:
        positions = positions[np.newaxis, :]
    if positions.ndim != 2 or positions.shape[0] != raw_irs.shape[0]:
        raise ValueError(
            "SOFA SourcePosition measurement count must match Data.IR; "
            f"got {positions.shape} positions and {raw_irs.shape[0]} HRIRs."
        )
    if raw_rate.size == 0 or not np.all(np.isfinite(raw_rate)) or raw_rate[0] <= 0:
        raise ValueError("SOFA Data.SamplingRate must contain a positive finite sample rate.")
    if not np.all(np.isfinite(raw_irs)) or not np.all(np.isfinite(positions)):
        raise ValueError("SOFA Data.IR and SourcePosition must not contain NaN or infinite values.")
    if not np.isfinite(elevation):
        raise ValueError("elevation must be a finite number of degrees.")

    azimuths, elevations, distances = _source_angles(positions, coordinate_type)
    elevation_levels = np.unique(elevations)
    nearest_elevation = elevation_levels[np.argmin(np.abs(elevation_levels - elevation))]
    selected = np.isclose(elevations, nearest_elevation, rtol=0.0, atol=1e-8)
    selected_azimuths = azimuths[selected]
    selected_irs = raw_irs[selected]

    order = np.argsort(selected_azimuths, kind="stable")
    selected_azimuths = selected_azimuths[order]
    selected_irs = selected_irs[order]
    selected_distances = distances[selected][order]

    unique_azimuths, inverse = np.unique(selected_azimuths, return_inverse=True)
    if unique_azimuths.size < 2:
        raise ValueError(
            "SOFA file must contain at least two distinct azimuths at the selected elevation."
        )
    if unique_azimuths.size != selected_azimuths.size:
        averaged_irs = np.zeros((unique_azimuths.size, 2, selected_irs.shape[-1]), dtype=np.float64)
        counts = np.bincount(inverse)
        np.add.at(averaged_irs, inverse, selected_irs)
        selected_irs = averaged_irs / counts[:, np.newaxis, np.newaxis]
        selected_distances = np.array(
            [np.mean(selected_distances[inverse == idx]) for idx in range(unique_azimuths.size)]
        )
        selected_azimuths = unique_azimuths

    sample_rate = int(round(float(raw_rate[0])))
    if not np.isclose(raw_rate[0], sample_rate):
        raise ValueError(f"SOFA sample rate must be an integer number of Hz; got {raw_rate[0]}.")

    distance_text = (
        f"{selected_distances.min():.3g}–{selected_distances.max():.3g} m"
        if selected_distances.size
        else "unavailable"
    )
    logger.info(
        "Loaded %d HRIRs; azimuth %.1f°–%.1f°; sample rate %d Hz; source distance %s.",
        selected_azimuths.size,
        selected_azimuths.min(),
        selected_azimuths.max(),
        sample_rate,
        distance_text,
    )
    return selected_azimuths.astype(np.float64), selected_irs.astype(np.float64), sample_rate
