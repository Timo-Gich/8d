"""Public import bridge for the installed console command."""

from importlib import import_module

main = import_module("8d_audio.cli").main

__all__ = ["main"]
