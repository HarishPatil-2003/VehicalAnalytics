"""Phase 1 environment and dependency verification tests."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


REQUIRED_MODULES = [
    "openvino",
    "cv2",
    "ultralytics",
    "onnxruntime",
    "fastapi",
    "uvicorn",
    "pydantic",
    "sqlalchemy",
    "psycopg",
    "dotenv",
    "python_multipart",
    "websockets",
    "httpx",
]


def test_python_version_supported() -> None:
    """Verify Python runtime is 64-bit Python 3.11+."""
    assert sys.version_info >= (3, 11), f"Python 3.11+ required, found {sys.version}"
    assert sys.maxsize > 2**32, "64-bit Python runtime is required"


def test_required_packages_import() -> None:
    """Verify all approved Phase 1 Python packages import without error."""
    for module_name in REQUIRED_MODULES:
        module = importlib.import_module(module_name)
        assert module is not None, f"Failed to import {module_name}"


def test_onnxruntime_cpu_provider_available() -> None:
    """Verify ONNX Runtime exposes CPUExecutionProvider and no NVIDIA CUDA provider."""
    import onnxruntime as ort

    providers = ort.get_available_providers()
    assert "CPUExecutionProvider" in providers
    assert "CUDAExecutionProvider" not in providers
    assert "TensorrtExecutionProvider" not in providers


def test_fastapi_bootstrap_endpoints() -> None:
    """Verify the FastAPI application starts and serves Phase 1 status endpoints."""
    from backend.main import app

    client = TestClient(app)
    root_response = client.get("/")
    assert root_response.status_code == 200
    root_payload = root_response.json()
    assert root_payload["status"] == "initialized"

    health_response = client.get("/health")
    assert health_response.status_code == 200
    health_payload = health_response.json()
    assert health_payload["status"] == "ok"
    assert "openvino_device" in health_payload
