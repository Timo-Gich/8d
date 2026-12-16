"""Public import bridge to named orbit presets."""

from importlib import import_module

PRESETS = import_module("8d_audio.presets").PRESETS

__all__ = ["PRESETS"]
