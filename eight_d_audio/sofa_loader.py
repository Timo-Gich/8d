"""Public import bridge to the SOFA loader implementation."""

from importlib import import_module

_implementation = import_module("8d_audio.sofa_loader")
load_sofa = _implementation.load_sofa

__all__ = ["load_sofa"]
