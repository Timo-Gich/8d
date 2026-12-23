"""Web UI API integration tests."""

import json
import time
from pathlib import Path

import numpy as np
import pytest
import sofar
from fastapi.testclient import TestClient

from webui.app import create_app


@pytest.fixture(scope="session")
def client() -> TestClient:
    """Create a test client for the web UI app."""
    return TestClient(create_app())


@pytest.fixture(scope="session")
def synthetic_sofa(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Generate a minimal valid SOFA file for testing."""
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
    """Generate a tiny WAV file for testing."""
    import soundfile as sf

    path = tmp_path_factory.mktemp("audio") / "test.wav"
    duration = 1.0
    sample_rate = 48000
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    signal = 0.1 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    sf.write(str(path), signal, sample_rate, format="WAV", subtype="PCM_16")
    return path


class TestConfigEndpoint:
    """Tests for GET /api/config."""

    def test_config_shape(self, client: TestClient) -> None:
        response = client.get("/api/config")
        assert response.status_code == 200
        data = response.json()
        assert "sofa_files" in data
        assert "presets" in data
        assert "limits" in data
        assert isinstance(data["sofa_files"], list)
        assert isinstance(data["presets"], list)
        assert len(data["presets"]) == 5
        names = {preset["name"] for preset in data["presets"]}
        assert {"classic_8d", "bass_8d", "club_8d"} <= names
        for preset in data["presets"]:
            assert "name" in preset
            assert "period" in preset
            assert "azimuth_offset" in preset
            assert "elevation" in preset
        assert "max_upload_mb" in data["limits"]
        assert "max_duration_seconds" in data["limits"]


class TestSofaUpload:
    """Tests for POST /api/sofa."""

    def test_rejects_non_sofa_extension(self, client: TestClient) -> None:
        files = {"file": ("test.txt", b"not a sofa", "text/plain")}
        response = client.post("/api/sofa", files=files)
        assert response.status_code == 415

    def test_rejects_oversized_file(self, client: TestClient) -> None:
        large_content = b"x" * (21 * 1024 * 1024)
        files = {"file": ("large.sofa", large_content, "application/octet-stream")}
        response = client.post("/api/sofa", files=files)
        assert response.status_code == 413

    def test_accepts_valid_sofa(self, client: TestClient, synthetic_sofa: Path) -> None:
        with synthetic_sofa.open("rb") as f:
            files = {"file": (synthetic_sofa.name, f, "application/octet-stream")}
            response = client.post("/api/sofa", files=files)
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "path" in data
        assert data["name"].endswith(".sofa")