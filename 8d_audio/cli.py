"""Command-line interface for offline SOFA-based binaural rendering."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

import numpy as np
from tqdm import tqdm

from .io_utils import decode, encode
from .presets import PRESETS
from .renderer import render_orbit
from .sofa_loader import load_sofa


def _find_sofa(path: str) -> Path:
    """Resolve an explicit SOFA path or search standard locations."""
    requested = Path(path).expanduser()
    candidates = [requested] if requested.is_absolute() else [Path.cwd() / requested, Path.home() / ".config" / "8d" / requested]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"SOFA file not found (searched: {searched}). Download a SOFA HRTF from "
        "https://sofacoustics.org/ and use --sofa PATH."
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="8d",
        description="Render an audio file as an offline, SOFA-HRTF binaural orbit.",
    )
    parser.add_argument("input", help="Input WAV, FLAC, OGG, MP3, or M4A audio file.")
    parser.add_argument("output", help="Output WAV, FLAC, OGG, MP3, or M4A file.")
    parser.add_argument("--sofa", default="ClubFritz6.sofa", help="SOFA HRTF file (default: ClubFritz6.sofa).")
    parser.add_argument("--period", type=float, default=None, help="Seconds per full orbit (default: 8).")
    parser.add_argument("--azimuth-offset", type=float, default=None, help="Starting azimuth in degrees.")
    parser.add_argument("--elevation", type=float, default=None, help="Nearest SOFA elevation plane to use.")
    parser.add_argument("--start-time", type=float, default=0.0, help="Trim input from this time in seconds.")
    parser.add_argument("--end-time", type=float, default=None, help="Trim input at this time in seconds.")
    parser.add_argument("--gain-db", type=float, default=0.0, help="Gain applied before normalization.")
    parser.add_argument("--no-normalize", action="store_true", help="Disable peak normalization.")
    parser.add_argument("--chunk-ms", type=int, default=50, help="HRIR update chunk duration (default: 50 ms).")
    parser.add_argument("--crossfade-ms", type=int, default=25, help="Chunk overlap duration (default: 25 ms).")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="classic_8d", help="Orbit preset.")
    parser.add_argument(
        "--preserve-stereo",
        action="store_true",
        help="Center-sum stereo input before orbiting (stereo positioning is not retained).",
    )
    parser.add_argument("--bitrate", default="192k", help="Bitrate for lossy outputs (default: 192k).")
    parser.add_argument("--quiet", action="store_true", help="Disable the progress bar and info logging.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the 8D audio renderer command-line application."""
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO, format="%(levelname)s: %(message)s")

    preset = PRESETS[args.preset]
    period = preset["period"] if args.period is None else args.period
    offset = preset["azimuth_offset"] if args.azimuth_offset is None else args.azimuth_offset
    elevation = preset["elevation"] if args.elevation is None else args.elevation

    try:
        sofa_path = _find_sofa(args.sofa)
        audio, sample_rate = decode(args.input)
        if audio.ndim == 2:
            if args.preserve_stereo:
                mono = np.sum(audio.astype(np.float64), axis=1) / np.sqrt(audio.shape[1])
            else:
                mono = np.mean(audio.astype(np.float64), axis=1)
            logging.info("Downmixed %d input channels to mono before HRTF rendering.", audio.shape[1])
        else:
            mono = audio

        azimuths, irs, hrir_rate = load_sofa(sofa_path, elevation=elevation)
        duration = mono.shape[0] / sample_rate
        if args.start_time < 0 or args.start_time >= duration:
            raise ValueError(f"--start-time must be in [0, {duration:.6g}) seconds.")
        if args.end_time is not None and (args.end_time <= args.start_time or args.end_time > duration):
            raise ValueError(f"--end-time must be greater than --start-time and no more than {duration:.6g} seconds.")

        progress = None
        if not args.quiet:
            selected_duration = (args.end_time if args.end_time is not None else duration) - args.start_time
            bar = tqdm(total=int(round(selected_duration * sample_rate)), unit="samples", desc="Rendering")
            progress = bar.update
        try:
            rendered = render_orbit(
                mono,
                sample_rate,
                azimuths,
                irs,
                hrir_rate,
                period=period,
                azimuth_offset=offset,
                elevation=elevation,
                start_time=args.start_time,
                end_time=args.end_time,
                chunk_seconds=args.chunk_ms / 1000.0,
                crossfade_seconds=args.crossfade_ms / 1000.0,
                gain_db=args.gain_db,
                normalize=not args.no_normalize,
                progress_callback=progress,
            )
        finally:
            if not args.quiet:
                bar.close()
        encode(rendered, sample_rate, args.output, bitrate=args.bitrate)
        logging.info("Wrote %s (%d samples, %d Hz).", args.output, rendered.shape[0], sample_rate)
        return 0
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"8d: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
