"""Public import bridge to the renderer implementation."""

from importlib import import_module

_implementation = import_module("8d_audio.renderer")
interpolate_hrir = _implementation.interpolate_hrir
render_orbit = _implementation.render_orbit

__all__ = ["interpolate_hrir", "render_orbit"]
