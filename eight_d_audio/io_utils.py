"""Public import bridge to audio I/O helpers."""

from importlib import import_module

_implementation = import_module("8d_audio.io_utils")
decode = _implementation.decode
encode = _implementation.encode

__all__ = ["decode", "encode"]
