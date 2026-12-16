"""Named orbit renderer configurations."""

from __future__ import annotations

PRESETS: dict[str, dict[str, float]] = {
    "classic_8d": {"period": 8.0, "azimuth_offset": 0.0, "elevation": 0.0},
    "slow_orbit": {"period": 16.0, "azimuth_offset": 0.0, "elevation": 0.0},
    "fast_orbit": {"period": 4.0, "azimuth_offset": 0.0, "elevation": 0.0},
}
