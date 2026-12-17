# 8D Audio Renderer

8D audio is a stereo production effect that moves a sound around the listener. A simple stereo panner only changes left/right balance, so it cannot make a convincing sound pass behind the head. This renderer convolves mono audio with measured Head-Related Transfer Functions (HRTFs) stored in SOFA files; their ear-specific timing and spectral cues create the perception of front, back, and full-circle motion.

## Installation

Requires Python 3.10 or newer and `ffmpeg` on `PATH` for MP3/M4A decoding or lossy encoding. WAV and FLAC use `soundfile` directly; OGG is attempted with `soundfile` first.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
```

On Windows, the `sofar` package used here reads SOFA files through `netCDF4` and does not require the native `libmysofa` DLL. `libmysofa` is a separate native library used by other SOFA bindings; if you substitute one of those, install a compatible build and make its DLL directory available on `PATH` (for example, via a conda-forge environment).

## SOFA HRTF data

Download a compatible SOFA HRIR dataset such as `ClubFritz6.sofa` from the [SOFA conventions site](https://sofacoustics.org/). Place it in the current directory or `~/.config/8d/`, or pass its location with `--sofa PATH`.

## Usage

```powershell
8d input.wav output.wav --preset classic_8d
8d music.mp3 slow.flac --preset slow_orbit --period 16
8d voice.m4a fast.mp3 --preset fast_orbit --gain-db -3 --bitrate 256k
```

Stereo input is downmixed to mono before rendering because the orbit effect itself generates a new binaural stereo field; retaining the original stereo positions would compete with the HRTF cues. `--preserve-stereo` explicitly center-sums the channels with energy-preserving scaling before orbiting—it does not retain their original stereo positioning.

The Python API is available under the valid Python package name `eight_d_audio`:

```python
from eight_d_audio import load_sofa, render_orbit

azimuths, irs, hrir_rate = load_sofa("ClubFritz6.sofa", elevation=0)
```

`load_sofa(path, elevation=0)` chooses the nearest measured elevation plane. `render_orbit(...)` returns float32 stereo samples and accepts the period, starting azimuth, chunk/crossfade durations, and segment boundaries.

The implementation files remain in `8d_audio/` as laid out in the project specification. The `eight_d_audio` package provides a standard import name because Python package identifiers cannot start with a digit.

## “Behind-the-head sounds wrong”

- **Front/back confusion:** HRTF perception varies by listener and dataset. Try `--azimuth-offset 90`, `--azimuth-offset -90`, or `--azimuth-offset 180`.
- **Elevation mismatch:** Try `--elevation 10` or `--elevation 15` if a sound seems too high, low, or in front.
- **HRIR gain compensation:** Different SOFA datasets have different response levels. Use `--gain-db` to compensate, and remember that default peak normalization targets 0.99 after the gain is applied. Use `--no-normalize` when preserving absolute level is more important.

## Web UI

A local browser-based interface is included for interactive rendering.

### Install

```powershell
pip install -e ".[webui]"
```

This pulls in FastAPI, Uvicorn, and multipart support.

### Run

```powershell
8d-web
```

The server starts on `http://127.0.0.1:8000`. For development with auto-reload:

```powershell
8d-web --reload
```

### Usage flow

1. **Pick SOFA** – The dropdown shows `.sofa` files found in the working directory, `~/.config/8d/`, or `SOFA_DIR`. If none are present, use the upload control.
2. **Drop file** – Drag an audio file (WAV, MP3, FLAC, OGG, M4A) onto the input area. Its duration is displayed.
3. **Tune sliders** – Choose a preset (Classic 8D, Slow, Fast) or adjust Period, Azimuth offset, Elevation, Gain, and trim Start/End times.
4. **Render** – Click **Render audio**. By default **Preview 15 s** is checked, so only the first 15 seconds are processed for fast iteration.
5. **Play inline** – When rendering finishes, the audio player appears with the rendered result. The canvas below shows left/right channel energy over time; a scanline tracks playback position so you can see the orbit.
6. **Download** – Click **Download render** to save the full-quality file (WAV/MP3/FLAC).

### Notes

- **Preview 15 s** is enabled by default because the first render also warms the HRIR resample cache; subsequent full renders are faster.
- Maximum upload size: 100 MB. Maximum duration: 900 seconds (15 minutes). Adjust in `webui/config.py` if needed.
- Only two renders run concurrently; additional jobs are queued.

### Troubleshooting

- **No SOFA in dropdown:** Drop a `.sofa` file into `~/.config/8d/` or use the upload control that appears when the list is empty.
- **Audio element won't play:** The browser may not support the chosen format (e.g., MP3 without a licensed codec). Switch to **WAV** in the format selector and re-render.
- **Server unreachable:** Ensure `8d-web` is running and the console shows `Uvicorn running on http://127.0.0.1:8000`.

## Development

Run the test suite with:

```powershell
pytest -v
```

Tests generate their own small SOFA files and do not require a downloaded HRTF dataset or `ffmpeg`.
