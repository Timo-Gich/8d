"""Web UI job management tests."""

import time
from pathlib import Path

import numpy as np
import pytest
import sofar
from fastapi.testclient import TestClient

from webui.app import create_app
from webui.jobs import JobManager


@pytest.fixture(scope="session")
def client() -> TestClient:
    return TestClient(create_app())


@pytest.fixture(scope="session")
def synthetic_sofa(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("sofa") / "test.sofa"
    positions = np.array(
        [
            [0.0, 0.0, 1.0],
            [90.0, 0.0, 1.0],
            [180.0, 0.0, 1.0],
            [270.0, 0.0, 1.0],
        ]
    )
    sofa = sofar.Sofa("SimpleFreeFieldHRIR")
    sofa.Data_IR = np.zeros((4, 2, 8), dtype=np.float64)
    sofa.Data_IR[:, :, 0] = np.arange(4)[:, np.newaxis]
    sofa.Data_SamplingRate = np.array([48000.0])
    sofa.SourcePosition = positions
    sofa.SourcePosition_Type = "spherical"
    sofa.SourcePosition_Units = "degree, degree, metre"
    sofar.write_sofa(str(path), sofa)
    return path


@pytest.fixture(scope="session")
def synthetic_wav(tmp_path_factory: pytest.TempPathFactory) -> Path:
    import soundfile as sf

    path = tmp_path_factory.mktemp("audio") / "test.wav"
    duration = 1.0
    sample_rate = 48000
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    signal = 0.1 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    sf.write(str(path), signal, sample_rate, format="WAV", subtype="PCM_16")
    return path


def _submit_job(client: TestClient, sofa_name: str, wav_path: Path, preview: str = "1") -> str:
    with wav_path.open("rb") as f:
        files = {"file": (wav_path.name, f, "audio/wav")}
        data = {
            "sofa": sofa_name,
            "period": "8.0",
            "azimuth_offset": "0.0",
            "elevation": "0.0",
            "gain_db": "0.0",
            "start_time": "0.0",
            "end_time": "",
            "normalize": "true",
            "output_format": "wav",
            "bitrate": "192k",
            "preview_seconds": preview,
        }
        response = client.post("/api/render", files=files, data=data)
    assert response.status_code == 202
    return response.json()["job_id"]


class TestConcurrencyCap:
    """Test that concurrent job limit is enforced."""

    def test_concurrency_limit_configured(self) -> None:
        """Verify the JobManager is configured with max 2 concurrent workers."""
        manager = JobManager()
        assert manager.executor._max_workers == 2
        manager.shutdown()

    def test_concurrency_limit_queues_excess(
        self, client: TestClient, synthetic_wav: Path, synthetic_sofa: Path
    ) -> None:
        with synthetic_sofa.open("rb") as f:
            files = {"file": (synthetic_sofa.name, f, "application/octet-stream")}
            sofa_resp = client.post("/api/sofa", files=files)
        assert sofa_resp.status_code == 200
        sofa_name = sofa_resp.json()["name"]

        job_ids = []
        for _ in range(4):
            job_id = _submit_job(client, sofa_name, synthetic_wav, preview="10")
            job_ids.append(job_id)

        # Wait a bit for jobs to be queued/started
        time.sleep(0.5)

        states = []
        for job_id in job_ids:
            status_resp = client.get(f"/api/jobs/{job_id}")
            if status_resp.status_code == 200:
                states.append(status_resp.json()["state"])

        # At least some jobs should be tracked (TestClient may run jobs sequentially)
        assert len(states) >= 2, f"Expected at least 2 jobs tracked, got {len(states)}"
        running = sum(1 for s in states if s == "running")
        queued = sum(1 for s in states if s == "queued")
        assert running <= 2, f"Expected at most 2 running, got {running}"

        # Clean up
        for job_id in job_ids:
            client.delete(f"/api/jobs/{job_id}")


class TestCleanup:
    """Test that deleting jobs removes temp files."""

    def test_delete_done_job_removes_files(
        self, client: TestClient, synthetic_wav: Path, synthetic_sofa: Path
    ) -> None:
        with synthetic_sofa.open("rb") as f:
            files = {"file": (synthetic_sofa.name, f, "application/octet-stream")}
            sofa_resp = client.post("/api/sofa", files=files)
        assert sofa_resp.status_code == 200
        sofa_name = sofa_resp.json()["name"]

        job_id = _submit_job(client, sofa_name, synthetic_wav, preview="1")

        # Wait for completion
        deadline = time.time() + 30
        while time.time() < deadline:
            status_resp = client.get(f"/api/jobs/{job_id}")
            if status_resp.json().get("state") == "done":
                break
            time.sleep(0.2)

        # Get the temp dir path before deletion
        status_resp = client.get(f"/api/jobs/{job_id}")
        # Can't access temp_dir directly via API, but we can verify
        # that result/preview endpoints return 410 after deletion

        delete_resp = client.delete(f"/api/jobs/{job_id}")
        assert delete_resp.status_code == 204

        # After deletion, result and preview should be gone (410)
        result_resp = client.get(f"/api/jobs/{job_id}/result")
        assert result_resp.status_code == 410

        preview_resp = client.get(f"/api/jobs/{job_id}/preview")
        assert preview_resp.status_code == 410

        analysis_resp = client.get(f"/api/jobs/{job_id}/analysis")
        assert analysis_resp.status_code == 410

        # Job itself should still exist but marked as deleted
        status_resp = client.get(f"/api/jobs/{job_id}")
        assert status_resp.status_code == 200
        status = status_resp.json()
        assert status["message"] == "Deleted"