"""Thread-safe in-memory render job registry and per-job lifecycle handling."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import logging
from math import gcd
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from eight_d_audio import load_sofa

logger = logging.getLogger(__name__)
JOB_EXPIRY_SECONDS = 60 * 60
MAX_CONCURRENT_JOBS = 2
ANALYSIS_BUCKET_MS = 50
MAX_ANALYSIS_BUCKETS = 2000


class JobCancelled(Exception):
    """Raised by a render worker after a user requests cancellation."""


@dataclass
class Job:
    """Mutable state and file locations for a single render."""

    id: str
    state: str
    progress: float
    message: str
    error: str | None
    created_at: float
    input_path: Path
    output_path: Path
    preview_path: Path
    temp_dir: Path
    duration_seconds: float
    output_format: str
    output_filename: str
    cancel_event: threading.Event = field(default_factory=threading.Event)
    result_bytes: bytes | None = None
    finished_at: float | None = None
    deleted: bool = False


class JobManager:
    """Manage background renders, short-lived analysis data, and SOFA cache."""

    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_JOBS, thread_name_prefix="8d-render")
        self._hrir_cache: dict[tuple[str, int, int, int, float], tuple[np.ndarray, np.ndarray]] = {}
        self._cache_lock = threading.Lock()
        self._closed = False

    def make_temp_dir(self) -> Path:
        """Create a private temporary directory for a new job."""
        return Path(tempfile.mkdtemp(prefix="8dweb-"))

    @staticmethod
    def cleanup_temp_dir(path: Path) -> None:
        """Remove a job's temporary directory and all contained files."""
        shutil.rmtree(path, ignore_errors=True)

    def load_resampled_hrirs(
        self, sofa_path: Path, sample_rate: int, elevation: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Load and cache SOFA HRIRs resampled for a given output sample rate."""
        stat = sofa_path.stat()
        key = (str(sofa_path.resolve()), stat.st_size, stat.st_mtime_ns, sample_rate, elevation)
        with self._cache_lock:
            cached = self._hrir_cache.get(key)
            if cached is not None:
                return cached

        azimuths, irs, hrir_rate = load_sofa(sofa_path, elevation=elevation)
        common_divisor = gcd(sample_rate, hrir_rate)
        resampled = resample_poly(
            irs,
            up=sample_rate // common_divisor,
            down=hrir_rate // common_divisor,
            axis=-1,
        )
        result = (azimuths, resampled)
        with self._cache_lock:
            self._hrir_cache[key] = result
            while len(self._hrir_cache) > 8:
                del self._hrir_cache[next(iter(self._hrir_cache))]
        return result

    def submit(
        self,
        *,
        input_path: Path,
        output_path: Path,
        preview_path: Path,
        temp_dir: Path,
        duration_seconds: float,
        output_format: str,
        output_filename: str,
        worker: Callable[[Job], bytes],
    ) -> Job:
        """Register a queued render and schedule it on the bounded executor."""
        from secrets import token_urlsafe

        job = Job(
            id=token_urlsafe(8),
            state="queued",
            progress=0.0,
            message="Queued for rendering",
            error=None,
            created_at=time.time(),
            input_path=input_path,
            output_path=output_path,
            preview_path=preview_path,
            temp_dir=temp_dir,
            duration_seconds=duration_seconds,
            output_format=output_format,
            output_filename=output_filename,
        )
        with self.lock:
            if self._closed:
                raise RuntimeError("The render service is shutting down.")
            expired = self._expire_jobs_locked()
            self.jobs[job.id] = job
            self.executor.submit(self._execute, job, worker)
        for item in expired:
            self._remove_files(item)
        logger.info("Started render job %s for %.2f seconds of audio.", job.id, duration_seconds)
        return job

    def _execute(self, job: Job, worker: Callable[[Job], bytes]) -> None:
        with self.lock:
            if job.cancel_event.is_set():
                self._mark_cancelled(job)
                cancelled_before_start = True
            else:
                cancelled_before_start = False
                job.state = "running"
                job.message = f"Rendering 0.0s of {job.duration_seconds:.1f}s"
        if cancelled_before_start:
            self._remove_files(job)
            return
        started = time.monotonic()
        try:
            job.result_bytes = worker(job)
            if job.cancel_event.is_set():
                raise JobCancelled("Render cancelled by user.")
            with self.lock:
                job.state = "done"
                job.progress = 1.0
                job.message = "Rendering complete"
                job.finished_at = time.time()
            logger.info("Render job %s finished in %.2fs.", job.id, time.monotonic() - started)
        except JobCancelled as exc:
            with self.lock:
                job.state = "error"
                job.error = str(exc) or "Render cancelled by user."
                job.message = job.error
                job.finished_at = time.time()
            self._remove_files(job)
            logger.info("Render job %s cancelled after %.2fs.", job.id, time.monotonic() - started)
        except Exception as exc:
            logger.exception("Render job %s failed after %.2fs.", job.id, time.monotonic() - started)
            with self.lock:
                job.state = "error"
                job.error = str(exc) or "Render failed."
                job.message = job.error
                job.finished_at = time.time()
            self._remove_files(job)

    def update_progress(self, job: Job, progress: float) -> None:
        """Update progress unless a cancellation request should abort rendering."""
        if job.cancel_event.is_set():
            raise JobCancelled("Render cancelled by user.")
        bounded = min(max(float(progress), 0.0), 1.0)
        with self.lock:
            job.progress = max(job.progress, bounded)
            processed = min(job.duration_seconds, bounded * job.duration_seconds)
            job.message = f"Rendering {processed:.1f}s of {job.duration_seconds:.1f}s"

    def get(self, job_id: str) -> Job | None:
        """Return a live job, expiring completed jobs older than one hour."""
        expired: list[Job]
        with self.lock:
            expired = self._expire_jobs_locked()
            job = self.jobs.get(job_id)
        for item in expired:
            self._remove_files(item)
        return job

    def delete(self, job_id: str) -> bool:
        """Cancel an active job or remove a finished job's files (keep job record)."""
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                return False
            if job.state in {"queued", "running"}:
                job.cancel_event.set()
                job.message = "Cancellation requested"
                return True
            # For done/error jobs: mark as deleted and remove files, but keep job in registry
            job.deleted = True
            job.message = "Deleted"
        self._remove_files(job)
        return True

    def _expire_jobs_locked(self) -> list[Job]:
        now = time.time()
        expired: list[Job] = []
        for job_id, job in list(self.jobs.items()):
            if (
                job.state == "done"
                and job.finished_at is not None
                and now - job.finished_at >= JOB_EXPIRY_SECONDS
            ):
                expired.append(self.jobs.pop(job_id))
        return expired

    @staticmethod
    def _mark_cancelled(job: Job) -> None:
        job.state = "error"
        job.error = "Render cancelled by user."
        job.message = job.error
        job.finished_at = time.time()

    @staticmethod
    def _remove_files(job: Job) -> None:
        JobManager.cleanup_temp_dir(job.temp_dir)

    @staticmethod
    def build_analysis(audio: np.ndarray, sample_rate: int) -> bytes:
        """Build a bounded, JSON-encoded per-channel RMS analysis series."""
        stereo = np.asarray(audio, dtype=np.float32)
        if stereo.ndim != 2 or stereo.shape[1] != 2 or stereo.shape[0] == 0:
            raise ValueError("Rendered audio must be a non-empty stereo array.")
        bucket_ms = ANALYSIS_BUCKET_MS
        bucket_size = max(1, int(round(bucket_ms * sample_rate / 1000.0)))
        bucket_count = (stereo.shape[0] + bucket_size - 1) // bucket_size
        if bucket_count > MAX_ANALYSIS_BUCKETS:
            bucket_ms = int(np.ceil(stereo.shape[0] * 1000.0 / (sample_rate * MAX_ANALYSIS_BUCKETS)))
            bucket_size = max(1, int(round(bucket_ms * sample_rate / 1000.0)))

        left_rms: list[float] = []
        right_rms: list[float] = []
        for start in range(0, stereo.shape[0], bucket_size):
            bucket = stereo[start : start + bucket_size]
            left_rms.append(float(np.sqrt(np.mean(np.square(bucket[:, 0], dtype=np.float64)))))
            right_rms.append(float(np.sqrt(np.mean(np.square(bucket[:, 1], dtype=np.float64)))))
        peak = float(np.max(np.abs(stereo)))
        rms_peak = max(max(left_rms, default=0.0), max(right_rms, default=0.0))
        if rms_peak > 0.0:
            left_rms = [value / rms_peak for value in left_rms]
            right_rms = [value / rms_peak for value in right_rms]
        data: dict[str, Any] = {
            "bucket_ms": bucket_ms,
            "left": left_rms,
            "right": right_rms,
            "peak": peak,
        }
        return json.dumps(data, separators=(",", ":")).encode("utf-8")

    def shutdown(self) -> None:
        """Stop background workers and remove all job temporary directories."""
        with self.lock:
            self._closed = True
            jobs = list(self.jobs.values())
            for job in jobs:
                job.cancel_event.set()
        self.executor.shutdown(wait=True, cancel_futures=True)
        for job in jobs:
            self._remove_files(job)
        with self.lock:
            self.jobs.clear()
            self._hrir_cache.clear()
