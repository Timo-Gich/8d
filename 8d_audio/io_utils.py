"""Audio file decoding and encoding helpers."""

from __future__ import annotations

import io
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


def _ffmpeg_available() -> bool:
    """Return whether ffmpeg can be started."""
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except FileNotFoundError:
        return False
    return result.returncode == 0


def decode(path: str | Path) -> tuple[np.ndarray, int]:
    """Decode an audio file to float32 mono-or-stereo samples and sample rate.

    Parameters
    ----------
    path:
        Input WAV, FLAC, OGG, MP3, or M4A path.

    Returns
    -------
    audio, sample_rate:
        Float32 audio with shape ``(samples,)`` or ``(samples, channels)``.
    """
    input_path = Path(path).expanduser()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input audio file not found: {input_path}")
    try:
        audio, sample_rate = sf.read(str(input_path), dtype="float32", always_2d=False)
        return np.asarray(audio, dtype=np.float32), int(sample_rate)
    except (sf.SoundFileError, RuntimeError, OSError) as soundfile_error:
        if not _ffmpeg_available():
            raise RuntimeError(
                f"Could not decode {input_path} with soundfile, and ffmpeg is unavailable. "
                "Install ffmpeg and ensure it is on PATH."
            ) from soundfile_error

    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(input_path),
                "-f",
                "wav",
                "-acodec",
                "pcm_f32le",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"Unable to start ffmpeg while decoding {input_path}: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg could not decode {input_path}: {detail or 'unknown ffmpeg error'}")
    try:
        audio, sample_rate = sf.read(io.BytesIO(result.stdout), dtype="float32", always_2d=False)
    except (sf.SoundFileError, RuntimeError, OSError) as exc:
        raise RuntimeError(f"ffmpeg produced audio that soundfile could not read for {input_path}: {exc}") from exc
    return np.asarray(audio, dtype=np.float32), int(sample_rate)


def encode(
    array: np.ndarray,
    sample_rate: int,
    path: str | Path,
    bitrate: str = "192k",
) -> None:
    """Encode mono or stereo audio to WAV/FLAC or a ffmpeg-supported format.

    Parameters
    ----------
    array:
        Finite audio with shape ``(samples,)`` or ``(samples, channels)``.
    sample_rate:
        Audio sample rate in Hz.
    path:
        Destination file path. Its suffix selects the output format.
    bitrate:
        Target bitrate for lossy output formats.
    """
    audio = np.asarray(array)
    output_path = Path(path).expanduser()
    suffix = output_path.suffix.lower()
    if audio.ndim not in (1, 2) or audio.size == 0 or not np.all(np.isfinite(audio)):
        raise ValueError("array must contain finite, non-empty mono or multichannel audio.")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer.")
    if suffix not in {".wav", ".flac", ".mp3", ".m4a", ".ogg"}:
        raise ValueError(f"Unsupported output format {suffix or '(no extension)'}; use WAV, FLAC, MP3, M4A, or OGG.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if suffix in {".wav", ".flac"}:
        try:
            sf.write(str(output_path), audio, int(sample_rate), format=suffix[1:].upper())
        except (sf.SoundFileError, RuntimeError, OSError) as exc:
            raise RuntimeError(f"Could not write audio file {output_path}: {exc}") from exc
        return

    if not _ffmpeg_available():
        raise RuntimeError(f"ffmpeg is required to encode {suffix} output; install ffmpeg and ensure it is on PATH.")
    codec_by_suffix = {".mp3": "libmp3lame", ".m4a": "aac", ".ogg": "libvorbis"}
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        sf.write(str(temporary_path), audio, int(sample_rate), format="WAV", subtype="PCM_16")
        result = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(temporary_path),
                "-c:a",
                codec_by_suffix[suffix],
                "-b:a",
                bitrate,
                str(output_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg could not encode {output_path}: {detail or 'unknown ffmpeg error'}")
    except (sf.SoundFileError, RuntimeError, OSError) as exc:
        if isinstance(exc, RuntimeError) and str(exc).startswith("ffmpeg could not encode"):
            raise
        raise RuntimeError(f"Could not encode audio file {output_path}: {exc}") from exc
    finally:
        temporary_path.unlink(missing_ok=True)
