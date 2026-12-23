"""Named orbit renderer configurations."""

from __future__ import annotations

PRESETS: dict[str, dict[str, float]] = {
    "classic_8d": {"period": 8.0, "azimuth_offset": 0.0, "elevation": 0.0},
    "slow_orbit": {"period": 16.0, "azimuth_offset": 0.0, "elevation": 0.0},
    "fast_orbit": {"period": 4.0, "azimuth_offset": 0.0, "elevation": 0.0},
    "bass_8d": {
        "period": 8.0,
        "azimuth_offset": 0.0,
        "elevation": 0.0,
        "bass_boost_db": 5.0,
        "bass_freq_hz": 90.0,
        "dry_mix": 0.15,
        "preserve_bass": 1.0,
    },
    "club_8d": {
        "period": 8.0,
        "azimuth_offset": 0.0,
        "elevation": 0.0,
        "bass_boost_db": 6.0,
        "bass_freq_hz": 80.0,
        "dry_mix": 0.20,
        "preserve_bass": 1.0,
    },
}
