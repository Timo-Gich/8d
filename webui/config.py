"""Configuration and local SOFA dataset discovery for the web application."""

from __future__ import annotations

import os
from pathlib import Path

MAX_UPLOAD_MB = 100
MAX_DURATION_SECONDS = 900
MAX_SOFA_BYTES = 20 * 1024 * 1024
SOFA_CONFIG_DIR = Path.home() / ".config" / "8d"

PRESETS: tuple[dict[str, float | str], ...] = (
    {"name": "classic_8d", "period": 8.0, "azimuth_offset": 0.0, "elevation": 0.0},
    {"name": "slow_orbit", "period": 16.0, "azimuth_offset": 0.0, "elevation": 0.0},
    {"name": "fast_orbit", "period": 4.0, "azimuth_offset": 0.0, "elevation": 0.0},
)


def discover_sofa_files() -> list[dict[str, str]]:
    """Find readable candidate SOFA paths from local configuration locations."""
    roots = [Path.cwd(), SOFA_CONFIG_DIR]
    sofa_dir = os.environ.get("SOFA_DIR")
    if sofa_dir:
        roots.append(Path(sofa_dir).expanduser())

    discovered: dict[str, dict[str, str]] = {}
    for root in roots:
        if not root.is_dir():
            continue
        try:
            paths = sorted(root.glob("*.sofa"), key=lambda item: item.name.casefold())
        except OSError:
            continue
        for path in paths:
            try:
                resolved = str(path.resolve(strict=True))
            except OSError:
                continue
            discovered.setdefault(resolved.casefold(), {"name": path.name, "path": resolved})
    return sorted(discovered.values(), key=lambda item: (item["name"].casefold(), item["path"].casefold()))
