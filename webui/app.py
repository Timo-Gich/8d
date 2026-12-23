"""FastAPI application for locally rendering SOFA-based 8D audio."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import re
import tempfile
from typing import Literal
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import soundfile as sf

from eight_d_audio import render_orbit
from eight_d_audio.io_utils import decode, encode
from eight_d_audio.sofa_loader import load_sofa

from . import config
from .jobs import Job, JobCancelled, JobManager

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
OUTPUT_EXTENSIONS: dict[str, str] = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac"}


def _error_response(status_code: int, message: str) -> JSONResponse:
    """Create the documented JSON error shape."""
    return JSONResponse(status_code=status_code, content={"error": message})


def _safe_stem(filename: str | None) -> str:
    """Build a filesystem-safe output basename from an uploaded filename."""
    stem = Path(filename or "audio").stem
    cleaned = re.sub(r"[^\w.-]+", "-", stem, flags=re.UNICODE).strip("-.")
    return cleaned[:80] or "audio"


async def _read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded file up to a size limit plus one sentinel byte."""
    chunks: list[bytes] = []
    total = 0
    while total <= max_bytes:
        chunk = await upload.read(min(1024 * 1024, max_bytes + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    if total > max_bytes:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the configured size limit.")
    return b"".join(chunks)


def _job_status(job: Job) -> dict[str, object]:
    """Serialize a job's public status without exposing local filesystem paths."""
    return {
        "job_id": job.id,
        "state": job.state,
        "progress": job.progress,
        "message": job.message,
        "error": job.error,
        "duration_seconds": job.duration_seconds,
        "output_format": job.output_format,
        "output_filename": job.output_filename,
    }


def _make_file_response(
    request: Request,
    path: Path,
    media_type: str,
    filename: str,
    disposition: Literal["attachment", "inline"],
) -> Response:
    """Return a file response supporting a single byte range for browser seeking."""
    if not path.is_file():
        raise HTTPException(status_code=410, detail="The rendered file has been cleaned up.")
    file_size = path.stat().st_size
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Disposition": f"{disposition}; filename*=UTF-8''{quote(filename)}",
    }
    range_header = request.headers.get("range")
    if not range_header:
        return FileResponse(path, media_type=media_type, filename=filename, headers={"Accept-Ranges": "bytes"})
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip())
    if match is None or (not match.group(1) and not match.group(2)):
        return Response(status_code=416, headers={"Content-Range": f"bytes */{file_size}"})
    first, last = match.groups()
    if first:
        start = int(first)
        end = min(int(last), file_size - 1) if last else file_size - 1
    else:
        suffix_length = int(last)
        start = max(0, file_size - suffix_length)
        end = file_size - 1
    if start >= file_size or start > end:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{file_size}"})
    length = end - start + 1
    headers.update(
        {
            "Content-Length": str(length),
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Type": media_type,
        }
    )

    async def stream_range():
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = length
            while remaining:
                data = await asyncio.to_thread(stream.read, min(64 * 1024, remaining))
                if not data:
                    break
                remaining -= len(data)
                yield data

    return StreamingResponse(stream_range(), status_code=206, headers=headers)


def create_app() -> FastAPI:
    """Create an isolated FastAPI app and its background job manager."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager: JobManager = app.state.job_manager
        try:
            yield
        finally:
            await asyncio.to_thread(manager.shutdown)

    app = FastAPI(title="8D Audio Studio", lifespan=lifespan)
    app.state.job_manager = JobManager()

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        response = await call_next(request)
        logger.info("%s %s %d", request.method, request.url.path, response.status_code)
        return response

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, str):
            message = exc.detail
        else:
            message = json.dumps(exc.detail, ensure_ascii=False)
        return _error_response(exc.status_code, message)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_response(422, "Invalid request parameters.")

    @app.exception_handler(Exception)
    async def internal_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled request error for %s %s", request.method, request.url.path)
        return _error_response(500, "Internal server error.")

    @app.get("/", response_class=FileResponse)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/config")
    async def get_config() -> dict[str, object]:
        return {
            "sofa_files": config.discover_sofa_files(),
            "presets": list(config.PRESETS),
            "limits": {
                "max_upload_mb": config.MAX_UPLOAD_MB,
                "max_duration_seconds": config.MAX_DURATION_SECONDS,
            },
        }

    @app.post("/api/sofa")
    async def upload_sofa(file: UploadFile = File(...)) -> dict[str, str]:
        uploaded_name = Path(file.filename or "").name
        if Path(uploaded_name).suffix.lower() != ".sofa":
            raise HTTPException(status_code=415, detail="SOFA uploads must use the .sofa extension.")
        filename = f"{Path(uploaded_name).stem}.sofa"
        contents = await _read_limited(file, config.MAX_SOFA_BYTES)
        directory = config.SOFA_CONFIG_DIR.expanduser()
        temporary_path: Path | None = None
        try:
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / filename
            with tempfile.NamedTemporaryFile(prefix=".8d-upload-", suffix=".sofa", dir=directory, delete=False) as temp:
                temporary_path = Path(temp.name)
                temp.write(contents)
            load_sofa(temporary_path)
            temporary_path.replace(destination)
        except (OSError, RuntimeError, ValueError) as exc:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=f"Invalid SOFA file: {exc}") from exc
        return {"name": filename, "path": str(destination.resolve())}

    @app.post("/api/render", status_code=202)
    async def create_render(
        file: UploadFile = File(...),
        sofa: str = Form(...),
        period: float = Form(8.0),
        azimuth_offset: float = Form(0.0),
        elevation: float = Form(0.0),
        gain_db: float = Form(0.0),
        start_time: float = Form(0.0),
        end_time: str = Form(""),
        normalize: bool = Form(True),
        output_format: str = Form("wav"),
        bitrate: str = Form("192k"),
        preview_seconds: str = Form(""),
        crossover_hz: float = Form(150.0),
        preserve_bass: str = Form("true"),
        preserve_stereo_lows: str = Form("false"),
        dry_mix: float = Form(0.0),
        bass_boost_db: float = Form(0.0),
        bass_freq_hz: float = Form(90.0),
    ) -> dict[str, str]:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in AUDIO_EXTENSIONS:
            raise HTTPException(status_code=415, detail="Audio file must be MP3, WAV, FLAC, OGG, or M4A.")
        if output_format not in OUTPUT_EXTENSIONS:
            raise HTTPException(status_code=422, detail="output_format must be wav, mp3, or flac.")
        if bitrate not in {"128k", "192k", "256k", "320k"}:
            raise HTTPException(status_code=422, detail="bitrate must be 128k, 192k, 256k, or 320k.")
        if not np.all(np.isfinite([period, azimuth_offset, elevation, gain_db, start_time])) or period <= 0:
            raise HTTPException(status_code=422, detail="Render parameters must be finite and period must be positive.")
        if not np.isfinite(crossover_hz) or crossover_hz <= 0:
            raise HTTPException(status_code=422, detail="crossover_hz must be a positive finite number.")
        if not np.isfinite(dry_mix) or not 0.0 <= dry_mix <= 0.5:
            raise HTTPException(status_code=422, detail="dry_mix must be between 0 and 0.5.")
        if not np.isfinite(bass_boost_db) or not -12.0 <= bass_boost_db <= 12.0:
            raise HTTPException(status_code=422, detail="bass_boost_db must be between -12 and 12.")
        if not np.isfinite(bass_freq_hz) or bass_freq_hz <= 0:
            raise HTTPException(status_code=422, detail="bass_freq_hz must be a positive finite number.")
        preserve_bass_bool = str(preserve_bass).strip().lower() == "true"
        preserve_stereo_lows_bool = str(preserve_stereo_lows).strip().lower() == "true"
        try:
            parsed_end = None if not end_time.strip() else float(end_time)
            parsed_preview = None if not preview_seconds.strip() else float(preview_seconds)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="end_time and preview_seconds must be numbers or blank.") from exc
        if parsed_end is not None and not np.isfinite(parsed_end):
            raise HTTPException(status_code=422, detail="end_time must be finite.")
        if parsed_preview is not None and (not np.isfinite(parsed_preview) or parsed_preview <= 0):
            raise HTTPException(status_code=422, detail="preview_seconds must be a positive number or blank.")

        candidates = config.discover_sofa_files()
        selected_sofa = next((entry for entry in candidates if entry["name"] == sofa), None)
        if selected_sofa is None:
            raise HTTPException(status_code=400, detail="Select a SOFA file from the available local files.")

        contents = await _read_limited(file, config.MAX_UPLOAD_MB * 1024 * 1024)
        manager: JobManager = app.state.job_manager
        temp_dir = manager.make_temp_dir()
        input_path = temp_dir / f"input{suffix}"
        try:
            input_path.write_bytes(contents)
            audio, sample_rate = await asyncio.to_thread(decode, input_path)
        except (OSError, RuntimeError, ValueError) as exc:
            manager.cleanup_temp_dir(temp_dir)
            raise HTTPException(status_code=400, detail=f"Could not decode uploaded audio: {exc}") from exc

        # Keep the original stereo signal when the bass/dry-mix features can use it;
        # otherwise downmix to mono for the HRTF orbit.
        is_stereo = audio.ndim == 2 and audio.shape[1] == 2
        pass_stereo = preserve_bass_bool and is_stereo and (preserve_stereo_lows_bool or dry_mix > 0.0)
        if pass_stereo:
            render_audio = audio.astype(np.float64)
        elif audio.ndim == 2:
            render_audio = np.mean(audio.astype(np.float64), axis=1)
        elif audio.ndim == 1:
            render_audio = audio
        else:
            manager.cleanup_temp_dir(temp_dir)
            raise HTTPException(status_code=400, detail="Decoded audio must be mono or multichannel.")
        duration = render_audio.shape[0] / sample_rate
        if duration > config.MAX_DURATION_SECONDS:
            manager.cleanup_temp_dir(temp_dir)
            raise HTTPException(
                status_code=413,
                detail=f"Audio duration exceeds the {config.MAX_DURATION_SECONDS}-second limit.",
            )
        if start_time < 0 or start_time >= duration:
            manager.cleanup_temp_dir(temp_dir)
            raise HTTPException(status_code=422, detail="start_time must be within the uploaded audio.")
        # Treat end_time <= start_time as "use full duration" (blank) for robustness
        if parsed_end is not None and (parsed_end <= start_time or parsed_end > duration):
            parsed_end = None
        render_end = duration if parsed_end is None else parsed_end
        if parsed_preview is not None:
            render_end = min(render_end, start_time + parsed_preview)
        render_duration = render_end - start_time
        output_filename = f"{_safe_stem(file.filename)}-8d.{output_format}"
        output_path = temp_dir / output_filename
        preview_path = temp_dir / "preview.wav"
        sofa_path = Path(selected_sofa["path"])

        def worker(job: Job) -> bytes:
            hrir_azimuths, hrir_responses = manager.load_resampled_hrirs(
                sofa_path, sample_rate, elevation
            )

            def progress_callback(progress: float) -> None:
                manager.update_progress(job, progress)

            rendered = render_orbit(
                render_audio,
                sample_rate,
                hrir_azimuths,
                hrir_responses,
                sample_rate,
                period=period,
                azimuth_offset=azimuth_offset,
                elevation=elevation,
                start_time=start_time,
                end_time=render_end,
                chunk_seconds=0.05,
                crossfade_seconds=0.025,
                gain_db=gain_db,
                normalize=normalize,
                progress_callback=progress_callback,
                preserve_bass=preserve_bass_bool,
                crossover_hz=crossover_hz,
                preserve_stereo_lows=preserve_stereo_lows_bool,
                dry_mix=dry_mix,
                bass_boost_db=bass_boost_db,
                bass_freq_hz=bass_freq_hz,
            )
            if job.cancel_event.is_set():
                raise JobCancelled("Render cancelled by user.")
            encode(rendered, sample_rate, output_path, bitrate=bitrate)
            sf.write(str(preview_path), rendered, sample_rate, format="WAV", subtype="PCM_16")
            return manager.build_analysis(rendered, sample_rate)

        try:
            job = manager.submit(
                input_path=input_path,
                output_path=output_path,
                preview_path=preview_path,
                temp_dir=temp_dir,
                duration_seconds=render_duration,
                output_format=output_format,
                output_filename=output_filename,
                worker=worker,
            )
        except RuntimeError as exc:
            manager.cleanup_temp_dir(temp_dir)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "job_id": job.id,
            "status_url": f"/api/jobs/{job.id}",
            "result_url": f"/api/jobs/{job.id}/result",
        }

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, object]:
        job = app.state.job_manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Render job was not found or has expired.")
        return _job_status(job)

    @app.get("/api/jobs/{job_id}/result")
    async def get_result(job_id: str, request: Request) -> Response:
        job = app.state.job_manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Render job was not found or has expired.")
        if job.state != "done":
            raise HTTPException(status_code=404, detail="Render result is not ready.")
        if job.deleted:
            raise HTTPException(status_code=410, detail="The rendered file has been cleaned up.")
        return _make_file_response(
            request,
            job.output_path,
            OUTPUT_EXTENSIONS[job.output_format],
            job.output_filename,
            "attachment",
        )

    @app.get("/api/jobs/{job_id}/preview")
    async def get_preview(job_id: str, request: Request) -> Response:
        job = app.state.job_manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Render job was not found or has expired.")
        if job.state != "done":
            raise HTTPException(status_code=404, detail="Render preview is not ready.")
        if job.deleted:
            raise HTTPException(status_code=410, detail="The rendered file has been cleaned up.")
        return _make_file_response(request, job.preview_path, "audio/wav", "preview.wav", "inline")

    @app.get("/api/jobs/{job_id}/analysis")
    async def get_analysis(job_id: str) -> Response:
        job = app.state.job_manager.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Render job was not found or has expired.")
        if job.state != "done" or job.result_bytes is None:
            raise HTTPException(status_code=404, detail="Render analysis is not ready.")
        if job.deleted:
            raise HTTPException(status_code=410, detail="Render analysis has been cleaned up.")
        return Response(content=job.result_bytes, media_type="application/json")

    @app.delete("/api/jobs/{job_id}", status_code=204)
    async def delete_job(job_id: str) -> Response:
        if not app.state.job_manager.delete(job_id):
            raise HTTPException(status_code=404, detail="Render job was not found or has expired.")
        return Response(status_code=204)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()


def main() -> None:
    """Run the local web app on 127.0.0.1:8000."""
    parser = argparse.ArgumentParser(prog="8d-web", description="Run the local 8D Audio Studio web UI.")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload for development.")
    args = parser.parse_args()
    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError("The web UI dependencies are missing; install with pip install -e '.[webui]'.") from exc
    uvicorn.run(
        "webui.app:app" if args.reload else app,
        host="127.0.0.1",
        port=8000,
        reload=args.reload,
        log_level="info",
    )
